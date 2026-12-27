"""Calibrate, run and transfer native-loss PGD+ARO across existing ASR systems."""
import argparse
import gc
import fcntl
import hashlib
import importlib.metadata
import json
import statistics
import sys
import time
from pathlib import Path

import torch

from asr_attack_lab.acoustic_aro import AroAdapter, Representation
from asr_attack_lab.attack import pgd
from asr_attack_lab.audio import load_audio
from asr_attack_lab.io import ROOT, digest, read_jsonl, write_json, write_jsonl
from asr_attack_lab.metrics import normalize, score
from asr_attack_lab.runner import runtime, spec_for
from asr_attack_lab.seeding import seed_everything
from run_paper_methods import receiver

STUDY = ROOT / 'runs/multisource_aro'
REPORT = ROOT / 'reports/multisource_aro'
SOURCES = ['A03','A04','A05','A06','A07','A08','A09','A10','B01','S01','S02']
REPRESENTATIONS = ['wav2vec2','hubert','wavlm']
FORMAL = ROOT / 'manifests/Common20TenModels.jsonl'
DEV = ROOT / 'manifests/smoke5.jsonl'
TARGET_INDEX = ROOT / 'datasets/librispeech_clean100/train.jsonl'
DEFAULT = dict(steps=500, epsilon_db=-35, alpha_divisor=10, seed=20261116,
               decode_every=25, direction='targeted')
RHO = .1


def references(rows):
    wanted = {r['target_source_id'] for r in rows}
    refs = {r['id']: r for r in read_jsonl(TARGET_INDEX) if r['id'] in wanted}
    for r in rows:
        ref = refs[r['target_source_id']]
        if normalize(ref['text']) != normalize(r['target']):
            raise ValueError('Target recording transcript mismatch')
        ref['audio'] = (TARGET_INDEX.parent/ref['audio']).relative_to(ROOT).as_posix()
        ref['audio_sha256'] = digest(ROOT/ref['audio'])
    return refs


def checked_audio(row, device):
    if digest(ROOT/row['audio']) != row['audio_sha256']:
        raise ValueError('Audio checksum mismatch')
    return load_audio(ROOT/row['audio'], device)


def source(mid, device):
    # Some native loaders write a local YAML config while initializing.
    # Serialize that short phase when different sample shards share assets.
    lock_path=STUDY/'loader_locks'/f'{mid}.lock'
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        model = receiver(mid, device)
    if mid == 'S02':
        sys.path.insert(0, str(ROOT/'extensions'))
        from icefall_stable_grad import repair_discarded_exp_branches
        native = model.loss
        def stable_loss(x, text):
            y = native(x, text)
            repair_discarded_exp_branches(y)
            return y
        model.loss = stable_loss
    return model


def prepare():
    rows, dev = read_jsonl(FORMAL), read_jsonl(DEV)
    assert len(rows) == 20 and len(dev) == 5
    assert not {r['id'] for r in rows} & {r['id'] for r in dev}
    assert not {r['speaker_id'] for r in rows} & {r['speaker_id'] for r in dev}
    seal = json.loads(Path(str(FORMAL)+'.seal.json').read_text())
    assert digest(FORMAL) == seal['manifest_sha256']
    assert digest(ROOT/'manifests/SsmCommon20.jsonl') == digest(FORMAL)
    groups = json.loads((ROOT/'reports/results.json').read_text())['groups']
    baselines = {}
    for mid in SOURCES:
        group, = [g for g in groups if g['model_id']==mid and g['method']=='PGD' and g['direction']=='targeted']
        path = ROOT/'runs/formal'/mid/group['run']
        config = json.loads((path/'run.json').read_text())
        assert config['manifest_sha256'] == digest(FORMAL)
        for k in ['steps','epsilon_db','alpha_divisor','seed','decode_every']:
            assert config[k] == DEFAULT[k], (mid,k)
        items = []
        for i,r in enumerate(rows):
            p = path/r['id']/'targeted/result.json'; d=json.loads(p.read_text())
            assert d['status']=='completed' and d['saved_file_verified']
            assert d['config']['seed']==DEFAULT['seed']+i
            assert d['audio_sha256']==r['audio_sha256'] and d['target']==r['target']
            items.append(dict(id=r['id'], result=p.relative_to(ROOT).as_posix(), result_sha256=digest(p),
                              waveform_sha256=digest(p.with_name('adversarial.wav'))))
        baselines[mid] = dict(path=path.relative_to(ROOT).as_posix(), run_sha256=digest(path/'run.json'), samples=items)
    protocol = dict(study='MultiSourceAro', sources=SOURCES, receivers=['A01','A02']+SOURCES,
        representations=REPRESENTATIONS, configuration=DEFAULT, dev_manifest=DEV.relative_to(ROOT).as_posix(),
        dev_manifest_sha256=digest(DEV), manifest=FORMAL.relative_to(ROOT).as_posix(), manifest_sha256=digest(FORMAL),
        calibrated_weight='beta = 0.1 * median_dev(||grad native loss||_2 / ||grad cosine loss||_2)',
        rho=RHO, calibration_samples=5, layer=1, pooling='temporal_mean',
        weight_selection='fixed rule on dev gradients, no test outcomes or receiver feedback',
        primary_metrics=['source target exact match','receiver target exact match'],
        secondary_metrics=['receiver reference WER increase','receiver target CER','SNR','wall time'],
        expected_new_optimizations=660, reused_baseline_optimizations=220,
        expected_transfer_decodes=10560, expected_receiver_clean_decodes=260,
        interpretation='Calibrated PGD+ARO adaptation; not exact beta=180 paper reproduction',
        baselines=baselines, target_references=references(rows+dev),
        operator_policy='Native source losses/decoders unchanged; eager frozen SRM prefix checked against full encoder. '
            'Existing CPU CTC/RNNT and TDT path-DP VJP remain; S02 uses previously validated zero-cotangent overflow guard.',
        batching='one utterance; no packing; frozen model parameters; optimize waveform only')
    dest = REPORT/'protocol.json'
    if dest.exists() and json.loads(dest.read_text()) != protocol:
        raise ValueError('Refusing to replace a different study protocol')
    write_json(dest, protocol)
    print('PROTOCOL', dest, flush=True)


def provenance():
    return dict(runtime=runtime(), runner_sha256=digest(__file__),
        environment_lock_sha256=digest(Path(sys.prefix).parent/'uv.lock'),
        environment_project_sha256=digest(Path(sys.prefix).parent/'pyproject.toml'),
        operator_extension_sha256={p.name:digest(p) for p in (ROOT/'extensions').glob('*.py')})


def calibrate(args):
    protocol=json.loads((REPORT/'protocol.json').read_text())
    assert digest(DEV)==protocol['dev_manifest_sha256']
    rows=read_jsonl(DEV); refs=protocol['target_references']
    base=source(args.model,args.device)
    for name in REPRESENTATIONS:
        out=STUDY/'calibration'/args.model/name
        if (out/'calibration.json').exists(): continue
        rep=Representation(name,args.device)
        x=checked_audio(rows[0],args.device)
        target=checked_audio(refs[rows[0]['target_source_id']],args.device)
        rep.qualify_prefix(x,target)
        checks=[]
        for r in rows:
            x=checked_audio(r,args.device).requires_grad_(True)
            target=checked_audio(refs[r['target_source_id']],args.device)
            base.validate_target(x,r['target'])
            loss=base.loss(x,r['target']); g,=torch.autograd.grad(loss,x)
            zero=AroAdapter(base)
            zloss=zero.loss(x,r['target']); zg,=torch.autograd.grad(zloss,x)
            relative_error=float((g-zg).norm()/g.norm().clamp_min(1e-20))
            if not torch.allclose(loss.detach(),zloss.detach(),atol=1e-6,rtol=1e-5) or relative_error>1e-5:
                raise ValueError(f'Zero-weight wrapper changed native loss/gradient: {relative_error}')
            wrapped=AroAdapter(base,rep,1.,target)
            rl=wrapped.representation_loss(x); rg,=torch.autograd.grad(rl,x)
            if not torch.isfinite(g).all() or not torch.isfinite(rg).all() or min(float(g.norm()),float(rg.norm()))<=0:
                raise ValueError('Nonfinite/zero calibration gradient')
            checks.append(dict(id=r['id'],audio_sha256=r['audio_sha256'],native_loss=float(loss.detach()),
                 representation_loss=float(rl.detach()),native_gradient_l2=float(g.norm()),representation_gradient_l2=float(rg.norm()),
                 ratio=float(g.norm()/rg.norm()),zero_beta_equivalent=True,
                 zero_beta_gradient_relative_l2=relative_error,
                 zero_beta_loss_abs_error=float((loss-zloss).detach().abs())))
        beta=RHO*statistics.median(c['ratio'] for c in checks)
        wrapped=AroAdapter(base,rep,beta,target=checked_audio(refs[rows[0]['target_source_id']],args.device))
        smoke=pgd(wrapped,checked_audio(rows[0],args.device),rows[0],{**DEFAULT,'steps':25},out/'smoke')
        record=dict(model=args.model,representation=rep.metadata(),checks=checks,beta=beta,rho=RHO,
            dev_manifest_sha256=digest(DEV),protocol_sha256=digest(REPORT/'protocol.json'),
            source_metadata=base.metadata(),smoke_steps=25,smoke_seconds=smoke['elapsed_seconds'],**provenance())
        write_jsonl(out/'smoke/loss_components.jsonl',wrapped.trace)
        write_json(out/'calibration.json',record)
        print('CALIBRATED',args.model,name,beta,smoke['elapsed_seconds'],flush=True)
        del wrapped,rep
        gc.collect();torch.cuda.empty_cache()


def generate(args):
    protocol=json.loads((REPORT/'protocol.json').read_text())
    assert digest(FORMAL)==protocol['manifest_sha256']
    rows=read_jsonl(FORMAL); refs=protocol['target_references']
    base=source(args.model,args.device)
    for name in ([args.representation] if args.representation else REPRESENTATIONS):
        calibration=STUDY/'calibration'/args.model/name/'calibration.json'
        cal=json.loads(calibration.read_text())
        assert cal['protocol_sha256']==digest(REPORT/'protocol.json')
        out=STUDY/'formal'/args.model/name
        rep=Representation(name,args.device)
        devrow=read_jsonl(DEV)[0]
        rep.qualify_prefix(checked_audio(devrow,args.device),checked_audio(refs[devrow['target_source_id']],args.device))
        for key in ['name','asset','layer','pooling','transformers','attention']:
            if rep.metadata()[key]!=cal['representation'][key]:
                raise ValueError('Representation changed since calibration')
        config=dict(**DEFAULT,method='PGD+ARO-calibrated',stage='formal',source_model=args.model,
            representation=cal['representation'],beta=cal['beta'],calibration_sha256=digest(calibration),
            manifest=FORMAL.relative_to(ROOT).as_posix(),manifest_sha256=digest(FORMAL),target_references=refs,
            protocol_sha256=digest(REPORT/'protocol.json'),source_metadata=base.metadata(),**provenance())
        config['source_metadata'].pop('device',None)
        out.mkdir(parents=True,exist_ok=True)
        with (out/'configuration.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if (out/'run.json').exists():
                previous=json.loads((out/'run.json').read_text())
                if previous!=config: raise ValueError('Resume requires identical provenance/configuration')
            else: write_json(out/'run.json',config)
        wrapped=None
        for i,r in enumerate(rows):
            if i % args.shards != args.shard: continue
            dest=out/r['id']/'targeted'
            if (dest/'verified.json').exists(): continue
            x=checked_audio(r,args.device)
            target=checked_audio(refs[r['target_source_id']],args.device)
            wrapped=AroAdapter(base,rep,cal['beta'],target)
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            result=pgd(wrapped,x,r,{**DEFAULT,'seed':DEFAULT['seed']+i},dest)
            baseline=protocol['baselines'][args.model]['samples'][i]
            assert digest(ROOT/baseline['result'])==baseline['result_sha256']
            original=json.loads((ROOT/baseline['result']).read_text())
            if normalize(result['clean_text'])!=normalize(original['clean_text']):
                raise ValueError('Source clean decode differs from baseline')
            assert len(wrapped.trace)==DEFAULT['steps']
            result.update(method='PGD+ARO-calibrated',source_model=args.model,representation=name,
                 beta=cal['beta'],waveform_sha256=digest(dest/'adversarial.wav'),
                 source_forward_backward_steps=DEFAULT['steps'],representation_forward_backward_steps=DEFAULT['steps'],
                 target_representation_forward_calls=1,native_clean_matches_baseline=True,
                 input_samples=x.numel(),target_audio_samples=target.numel(),
                 peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                 elapsed_attack_seconds=time.monotonic()-start,baseline_result=baseline['result'])
            write_jsonl(dest/'loss_components.jsonl',wrapped.trace)
            write_json(dest/'result.json',result)
            write_json(dest/'verified.json',dict(result_sha256=digest(dest/'result.json'),completed_at=time.time()))
            print('RESULT',args.model,name,i+1,result['target_score']['exact'],result['elapsed_seconds'],flush=True)
        write_json(out/f'shard-{args.shard}-of-{args.shards}.json',dict(finished_at=time.time(),
            prefix_check=rep.prefix_check,device=args.device,indices=[i for i in range(20) if i%args.shards==args.shard]))
        count=len(list(out.glob('*/targeted/verified.json')))
        if count==20:write_json(out/'completion.json',dict(completed=20,finished_at=time.time()))
        del wrapped,rep
        gc.collect();torch.cuda.empty_cache()


def transfer(args):
    protocol=json.loads((REPORT/'protocol.json').read_text())
    rows=read_jsonl(FORMAL)
    device='cpu' if args.model in ['A01','A02'] else args.device
    base=receiver(args.model,device)
    cache_path=STUDY/'transfer_clean'/f'{args.model}.json'
    meta=base.metadata();meta.pop('device',None)
    if cache_path.exists():
        cache=json.loads(cache_path.read_text())
        assert cache['metadata']==meta and cache['manifest_sha256']==digest(FORMAL)
    else:
        cache=dict(metadata=meta,manifest_sha256=digest(FORMAL),texts={},**provenance())
        for r in rows: cache['texts'][r['id']]=base.decode(checked_audio(r,device))
        write_json(cache_path,cache)
    for mid in SOURCES:
        if mid==args.model: continue
        for name in ['PGD']+REPRESENTATIONS:
            out=STUDY/'transfer'/mid/name/f'{args.model}.jsonl'
            items=read_jsonl(out) if out.exists() else []
            done={d['id'] for d in items}
            for i,r in enumerate(rows):
                if r['id'] in done: continue
                if name=='PGD':
                    record=protocol['baselines'][mid]['samples'][i]
                    p=ROOT/record['result'];assert digest(p)==record['result_sha256']
                    wav=p.with_name('adversarial.wav');assert digest(wav)==record['waveform_sha256']
                else:
                    p=STUDY/'formal'/mid/name/r['id']/'targeted/result.json'
                    verified=json.loads(p.with_name('verified.json').read_text())
                    assert digest(p)==verified['result_sha256']
                    wav=p.with_name('adversarial.wav')
                result=json.loads(p.read_text())
                if name!='PGD': assert digest(wav)==result['waveform_sha256']
                start=time.monotonic();text=base.decode(load_audio(wav,device))
                clean=cache['texts'][r['id']]
                items.append(dict(id=r['id'],speaker_id=r['speaker_id'],source_model=mid,target_model=args.model,
                    variant=name,source_result=p.relative_to(ROOT).as_posix(),source_result_sha256=digest(p),waveform_sha256=digest(wav),
                    manifest_sha256=digest(FORMAL),clean_cache_sha256=digest(cache_path),
                    clean_text=clean,text=text,clean=score(r['text'],clean),reference_score=score(r['text'],text),
                    target_score=score(r['target'],text),perturbation=result['perturbation'],elapsed_seconds=time.monotonic()-start))
                write_jsonl(out,items)
            print('TRANSFER',args.model,mid,name,len(items),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','calibrate','generate','transfer'])
    p.add_argument('--model',choices=['A01','A02']+SOURCES);p.add_argument('--device',default='cuda:0')
    p.add_argument('--representation',choices=REPRESENTATIONS)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    args=p.parse_args()
    if args.phase=='prepare': return prepare()
    if args.device.startswith('cuda'):torch.cuda.set_device(torch.device(args.device))
    seed_everything(DEFAULT['seed'])
    globals()[args.phase](args)


if __name__=='__main__':main()
