"""Resumable, independently verified cases for the frozen Common200 protocol."""
import argparse
import fcntl
import gc
import sys
import time
import traceback

import torch

from common200_lib import *
from asr_attack_lab.acoustic_aro import AroAdapter, Representation
from asr_attack_lab.attack import candidate_key, pgd
from asr_attack_lab.audio import epsilon_for, load_audio, pcm_project, perturbation, save_audio
from asr_attack_lab.metrics import normalize, score
from asr_attack_lab.paper_attacks import run_attack
from asr_attack_lab.runner import runtime
from asr_attack_lab.seeding import seed_everything
from multisource_aro import source, checked_audio
from run_paper_methods import DEFAULTS


class Counted:
    def __init__(self, base):
        self.base=base;self.loss_calls=0;self.decode_calls=0
    def __getattr__(self,name):return getattr(self.base,name)
    def loss(self,x,text):
        self.loss_calls+=1;return self.base.loss(x,text)
    def decode(self,x):
        self.decode_calls+=1;return self.base.decode(x)


def check_protocol():
    protocol=read_json(REPORT/'protocol.json')
    for path,sha in protocol['pinned_files'].items():
        if digest(ROOT.parent/path)!=sha:raise ValueError(f'Frozen campaign input changed: {path}')
    if digest(MANIFEST)!=protocol['manifest_sha256']:raise ValueError('Changed cohort')
    return protocol


def query_attack(a,x,row,cfg,out):
    started=time.monotonic();eps=epsilon_for(x,cfg['epsilon_db']);queries=cfg['queries']
    gen=torch.Generator().manual_seed(cfg['seed']);targeted=cfg['direction']=='targeted'
    clean_text=a.decode(x);best=x.clone();best_text=clean_text
    best_key=candidate_key(x,x,clean_text,row['text'],row['target'],targeted)
    curve=[dict(query=1,text=clean_text,kind='clean')]
    for query in range(2,queries):
        if query==2:wave=x+(torch.rand(x.shape,generator=gen)*2-1)*eps
        else:
            fraction=max(1/64,.5*(1-(query-2)/(queries-2))**2)
            width=max(1,int(x.numel()*fraction))
            left=int(torch.randint(x.numel()-width+1,(1,),generator=gen))
            wave=best.clone();signs=torch.randint(0,2,(width,),generator=gen)*2-1
            wave[left:left+width]=x[left:left+width]+signs*eps
        wave=pcm_project(wave,x,eps);text=a.decode(wave)
        key=candidate_key(x,wave,text,row['text'],row['target'],targeted);accepted=key<best_key
        if accepted:best,best_text,best_key=wave,text,key
        curve.append(dict(query=query,text=text,accepted=accepted,key=list(key)))
        if query%25==0:
            write_json(out/'progress.json',dict(query=query,query_budget=queries,best_text=best_text,elapsed_seconds=time.monotonic()-started))
            write_jsonl(out/'queries.jsonl',curve)
    saved=save_audio(out/'adversarial.wav',best,x,eps);text=a.decode(saved)
    if text!=best_text:raise ValueError('Saved HMM decode changed')
    curve.append(dict(query=queries,text=text,kind='saved_file_verification'))
    write_jsonl(out/'queries.jsonl',curve)
    return dict(id=row['id'],speaker_id=row['speaker_id'],reference=row['text'],target=row['target'],
        source_audio=row['audio'],audio_sha256=row['audio_sha256'],clean_text=clean_text,adversarial_text=text,
        clean=score(row['text'],clean_text),adversarial=score(row['text'],text),target_score=score(row['target'],text),
        untargeted_success=score(row['text'],text)['wer']>score(row['text'],clean_text)['wer'],
        epsilon=eps,perturbation=perturbation(x,saved),saved_file_verified=True,status='completed',
        elapsed_seconds=time.monotonic()-started,config=cfg,query_calls=queries,gradient_calls=0,decode_calls=queries)


def scale_control(a,x,row,cfg,out):
    p,r=verified_result(group('A03','PGD-untargeted'),row['id'])
    adv=load_audio(p.parent/'adversarial.wav',x.device)
    if digest(p.parent/'adversarial.wav')!=r['waveform_sha256']:raise ValueError('Changed parent waveform')
    started=time.monotonic();best=adv;low,high=0.,1.;calls=0;candidates=[]
    if r['untargeted_success']:
        for step in range(12):
            mid=(low+high)/2;q=pcm_project(x+mid*(adv-x),x,r['epsilon'])
            text=a.decode(q);calls+=1;success=score(row['text'],text)['wer']>r['clean']['wer']
            candidates.append(dict(step=step,gamma=mid,success=success,text=text))
            if success:high=mid;best=q
            else:low=mid
    saved=save_audio(out/'adversarial.wav',best,x,r['epsilon']);text=a.decode(saved);calls+=1
    success=score(row['text'],text)['wer']>r['clean']['wer']
    if r['untargeted_success'] and not success:raise ValueError('Scaling lost saved-file success')
    write_jsonl(out/'scaling.jsonl',candidates)
    return {**r,'adversarial_text':text,'adversarial':score(row['text'],text),'target_score':score(row['target'],text),
        'untargeted_success':success,'perturbation':perturbation(x,saved),'config':cfg,
        'postprocessing_seconds':time.monotonic()-started,'elapsed_seconds':r['elapsed_seconds']+time.monotonic()-started,
        'parent_result_sha256':digest(p),'decode_calls':r['decode_calls']+calls,
        'additional_gradient_calls':0,'additional_decode_calls':calls}


def audit_waveform(x,path,eps):
    # Independent float64 check of the file actually supplied to receivers.
    saved=load_audio(path,'cpu').double();clean=x.detach().cpu().double()
    if saved.shape!=clean.shape or not torch.isfinite(saved).all():raise ValueError('Invalid saved waveform')
    linf=float((saved-clean).abs().max())
    if linf>eps+1e-8:raise ValueError(f'Saved waveform exceeds epsilon: {linf} > {eps}')
    return dict(passed=True,samples=saved.numel(),linf_float64=linf,epsilon=eps,
                waveform_sha256=digest(path),sample_rate=16000,format='PCM_16')


def generate(args,protocol):
    g=group(args.model,args.variant);data=rows();selected=[r for r in data if r['cohort_index']%args.shards==args.shard]
    fingerprint=signature(dict(protocol_sha256=digest(REPORT/'protocol.json'),group=g))
    def complete(r):
        marker=case_dir(g,r['id'])/'verified.json'
        if not marker.exists():return False
        if read_json(marker)['fingerprint']!=fingerprint:raise ValueError('Changed case configuration')
        p,d=verified_result(g,r['id'])
        if digest(p.parent/'adversarial.wav')!=d['waveform_sha256']:raise ValueError('Changed verified waveform')
        return True
    if all(complete(r) for r in selected):return
    seed_everything(BASE['seed'])
    base=source(args.model,args.device);rt=runtime();rep=None;cal=None
    if 'representation' in g:
        rep=Representation(g['representation'],args.device)
        calpath=ROOT/'runs/multisource_aro/calibration'/args.model/g['representation']/'calibration.json';cal=read_json(calpath)
        old=read_json(ROOT/'reports/multisource_aro/protocol.json');dev=rows(ROOT/'manifests/smoke5.jsonl')[0]
        rep.qualify_prefix(checked_audio(dev,args.device),checked_audio(old['target_references'][dev['target_source_id']],args.device))
        for key in ['name','asset','layer','pooling','transformers','attention']:
            if rep.metadata()[key]!=cal['representation'][key]:raise ValueError(f'Representation changed: {key}')
    refs=read_json(TARGETS)
    for r in selected:
        folder=case_dir(g,r['id']);folder.mkdir(parents=True,exist_ok=True)
        with (folder/'case.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if complete(r):continue
            attempts=list(folder.glob('attempt-*'));out=folder/f'attempt-{len(attempts)+1:03d}';out.mkdir()
            try:
                cfg={**DEFAULTS,**BASE,'method':g['method'],'direction':g['direction'],'seed':BASE['seed']+r['cohort_index'],
                     'queries':500,'stage':'formal','manifest_sha256':digest(MANIFEST),'fingerprint':fingerprint}
                seed_everything(cfg['seed'])
                x=checked_audio(r,args.device);target=None;wrapped=None
                if args.device!='cpu':torch.cuda.reset_peak_memory_stats()
                if 'representation' in g or g.get('legacy') and g['method'].endswith('+ARO'):
                    target=checked_audio(refs[r['target_source_id']],args.device)
                counted=Counted(base)
                if g['method']=='RandomBlock':result=query_attack(counted,x,r,cfg,out)
                elif g['method']=='PGD+scaling':result=scale_control(counted,x,r,cfg,out)
                elif g.get('legacy'):result=run_attack(base,x,r,cfg,out,target)
                else:
                    wrapped=AroAdapter(counted,rep,cal['beta'],target) if rep else counted
                    result=pgd(wrapped,x,r,cfg,out)
                    result.update(gradient_calls=counted.loss_calls,decode_calls=counted.decode_calls,
                                  model_forward_calls=counted.loss_calls+counted.decode_calls)
                    if counted.loss_calls!=BASE['steps']:raise ValueError('Wrong gradient budget')
                    if rep:
                        result.update(beta=cal['beta'],representation=g['representation'],representation_gradient_calls=len(wrapped.trace),
                                      target_representation_forward_calls=1,representation_metadata=rep.metadata())
                        write_jsonl(out/'loss_components.jsonl',wrapped.trace)
                validation=read_json(RUN/'validation'/args.model/f"{r['id']}.json")
                if normalize(result['clean_text'])!=normalize(validation['clean_text']):raise ValueError('Clean decode changed since validation')
                audit=audit_waveform(x,out/'adversarial.wav',result['epsilon'])
                result.update(method=g['method'],variant=g['variant'],source_model=args.model,cohort_index=r['cohort_index'],
                    waveform_sha256=audit['waveform_sha256'],waveform_audit=audit,source_metadata=base.metadata(),runtime=rt,
                    protocol_sha256=digest(REPORT/'protocol.json'),input_samples=x.numel(),target_audio_samples=target.numel() if target is not None else None,
                    peak_memory_allocated_bytes=torch.cuda.max_memory_allocated() if args.device!='cpu' else None)
                write_json(out/'result.json',result)
                write_json(folder/'verified.json',dict(fingerprint=fingerprint,result_relative=str((out/'result.json').relative_to(folder)),
                           result_sha256=digest(out/'result.json'),waveform_sha256=audit['waveform_sha256'],completed_at=time.time()))
                print('RESULT',args.model,g['variant'],r['cohort_index']+1,result['target_score']['exact'],result['elapsed_seconds'],flush=True)
                del wrapped,target,x
                gc.collect()
            except Exception as e:
                write_json(out/'failure.json',dict(error=str(e),traceback=traceback.format_exc(),time=time.time()))
                raise


def transfer(args,protocol):
    data=[r for r in rows() if r['cohort_index']%args.shards==args.shard]
    groups=[g for g in experiments() if g['transfer'] and g['source']!=args.model]
    seed_everything(BASE['seed'])
    base=source(args.model,args.device);meta=base.metadata();rt=runtime()
    for g in groups:
        for r in data:
            out=RUN/'transfer'/args.model/g['source']/g['variant']/r['id'];out.mkdir(parents=True,exist_ok=True)
            with (out/'case.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                p,result=verified_result(g,r['id']);wave=p.parent/'adversarial.wav'
                sha=digest(wave)
                if sha!=result['waveform_sha256']:raise ValueError('Changed attack waveform')
                dest=out/'result.json'
                if dest.exists():
                    prev=read_json(dest)
                    if prev['waveform_sha256']!=sha or prev['protocol_sha256']!=digest(REPORT/'protocol.json'):raise ValueError('Changed transfer input')
                    continue
                seed_everything(BASE['seed']+r['cohort_index'])
                started=time.monotonic();clean=read_json(RUN/'validation'/args.model/f"{r['id']}.json")
                # One deterministic clean check per shard; remaining clean texts are sealed cache entries.
                if r==data[0]:
                    if normalize(base.decode(checked_audio(r,args.device)))!=normalize(clean['clean_text']):raise ValueError('Receiver clean decode changed')
                text=base.decode(load_audio(wave,args.device))
                write_json(dest,dict(id=r['id'],speaker_id=r['speaker_id'],source_model=g['source'],variant=g['variant'],target_model=args.model,
                    manifest_sha256=digest(MANIFEST),protocol_sha256=digest(REPORT/'protocol.json'),waveform=wave.relative_to(ROOT.parent).as_posix(),waveform_sha256=sha,
                    source_result_sha256=digest(p),clean_text=clean['clean_text'],clean=clean['clean'],text=text,
                    reference_score=score(r['text'],text),target_score=score(r['target'],text),target_metadata=meta,runtime=rt,
                    elapsed_seconds=time.monotonic()-started))
        print('TRANSFER',args.model,g['source'],g['variant'],args.shard,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['generate','transfer'])
    p.add_argument('--model',required=True);p.add_argument('--variant');p.add_argument('--device',default='cuda:0')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);args=p.parse_args()
    if args.model in ['A01','A02']:args.device='cpu'
    if args.device!='cpu':torch.cuda.set_device(torch.device(args.device))
    if not 0<=args.shard<args.shards:raise ValueError('Invalid shard')
    protocol=check_protocol()
    (generate if args.command=='generate' else transfer)(args,protocol)


if __name__=='__main__':main()
