"""Single-device Common200 replay using the archived pairings and calibration."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import wave


BASE = Path(__file__).resolve().parents[1]
LAB = BASE / 'code/AsrAttackLab'
OPS = LAB.parent / 'Common200DlcOps'
DATA = BASE / 'data'
sys.path[:0] = [str(LAB/'src'), str(LAB/'scripts'), str(OPS)]
from plan import GROUPS, NODES, SEEDS, STATE, c, check_inputs, prepare_repeats, schedule


def table(filename):
    with (DATA/filename).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


MODELS = {r['id']:r for r in table('models.csv')}
ASSETS = c.read_json(DATA/'assets.json')
PROTOCOL = c.read_json(DATA/'protocol.json')


def executable(mid):
    return LAB.parent/'uvs'/MODELS[mid]['environment']/'.venv/bin/python'


def pairs():
    for split, filename in [('dev-clean','development.csv'), ('test-clean','test_pairs.csv')]:
        for row in table(filename):
            target = row.pop('target_source_id')
            sha = (row.pop('target_audio_sha256') if split=='test-clean'
                   else ASSETS['development_targets'][target])
            row.update(speaker_id=int(row['speaker_id']), duration=float(row['duration']),
                       target_source_id=target, audio=f"datasets/{split}/{row['id']}.wav")
            if 'cohort_index' in row:
                row['cohort_index'] = int(row['cohort_index'])
            ref = dict(id=target, audio=f'datasets/train-clean-100/{target}.wav',
                       text=row['target'], audio_sha256=sha)
            yield row, ref


def preflight():
    errors = []
    def require(ok, label):
        if not ok:
            errors.append(str(label))

    require(list(MODELS)==PROTOCOL['receivers']==c.RECEIVERS, 'receiver list')
    require(PROTOCOL['sources']==c.SOURCES, 'sources')
    require(PROTOCOL['base_seeds']==[c.BASE['seed'], *SEEDS.values()], 'seed schedule')
    require(all(c.BASE[k]==v for k,v in PROTOCOL['common_settings'].items()), 'settings')
    for env in sorted({m['environment'] for m in MODELS.values()}):
        folder=LAB.parent/'uvs'/env
        for name in ('.venv/bin/python','uv.lock','pyproject.toml'):
            require((folder/name).is_file(),f'code/uvs/{env}/{name}')
    inputs=list(pairs())
    require(len(inputs)==205 and len({r['id'] for r,t in inputs})==205 and
            len({t['id'] for r,t in inputs})==205, 'input pair count')
    for row, ref in inputs:
        for entry in (row,ref):
            path=LAB/entry['audio']
            if not path.is_file() or c.digest(path)!=entry['audio_sha256']:
                errors.append(entry['audio']+' (missing or different SHA-256)')
                continue
            with wave.open(str(path),'rb') as f:
                require((f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000),entry['audio'])
    models=LAB/'assets/models'
    for mid, model in MODELS.items():
        if mid in ('A01','A02','S01'):
            continue
        folder=models/mid
        if mid=='A05':
            require(any(folder.glob('*.nemo')), 'assets/models/A05/*.nemo')
            continue
        marker=folder/'asset_revision.json'
        require(marker.is_file() and c.read_json(marker).get('revision')==model['model_revision'],
                f'assets/models/{mid}/asset_revision.json (check revision)')
        require(any(f.suffix in ('.pt','.pth','.bin','.safetensors','.nemo') for f in folder.rglob('*')),
                f'assets/models/{mid} (weights)')
    for name in ('A02Vosk/vosk-model-small-en-us-0.15/am/final.mdl',
                 'B01/teacher/model.safetensors','B01/pytorch/whisper_mamba_final.pt',
                 'S01/librispeech_u2pp_conformer_exp/final.pt','S02/exp/jit_script_chunk_16_left_128.pt'):
        require((models/name).is_file(), 'assets/models/'+name)
    teacher=models/'B01/teacher/asset_revision.json'
    require(teacher.is_file() and c.read_json(teacher).get('revision')==ASSETS['teacher']['revision'],
            'assets/models/B01/teacher/asset_revision.json')
    for name, mid in [('Wenet','S01'),('HedgeMamba','B01')]:
        repo=LAB/'assets/code'/name
        commit = None
        if (repo/'.git').exists():
            commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=repo, text=True).strip()
        require(commit==MODELS[mid]['code_commit'], 'assets/code/'+name+' (check Git commit)')
    for name,asset in ASSETS['representations'].items():
        for filename,sha in asset['files'].items():
            path=LAB/'assets/representations'/name/filename
            require(path.is_file() and c.digest(path)==sha, path.relative_to(LAB))
    if errors:
        print(f'{len(errors)} missing or inconsistent inputs. See REPRODUCE.md.')
        audio=[s for s in errors if s.startswith('datasets/')]
        if audio:
            print(f'  {len(audio)} WAV files. First issue: {audio[0]}')
        for issue in errors:
            if not issue.startswith('datasets/'):
                print(' ', issue)
        raise SystemExit(2)
    print('Checked backend paths, model revisions, representation files and 410 WAV inputs.')


def prepare():
    """Build portable local inputs without inventing old validation records."""
    from plan import freeze
    def jsonlines(path, data):
        if path.exists() and c.rows(path)!=data:
            raise ValueError('Conflicting manifest: '+path.name)
        if not path.exists():
            c.write_jsonl(path,data)
    items=list(pairs())
    dev=[r for r,t in items if r['split']=='dev']
    test=[r for r,t in items if r['split']=='test']
    if len(dev)!=5 or [r['cohort_index'] for r in test]!=list(range(200)):
        raise ValueError('Missing development data or changed test order')
    jsonlines(LAB/'manifests/smoke5.jsonl',dev)
    jsonlines(c.CANDIDATE,test)
    freeze(c.TARGETS,{t['id']:t for r,t in items if r['split']=='test'})
    freeze(c.REPORT/'selection.json',PROTOCOL['selection'])
    refs={t['id']:t for r,t in items if r['split']=='dev'}
    freeze(LAB/'reports/multisource_aro/protocol.json',
           dict(target_references=refs,dev_manifest_sha256=c.digest(LAB/'manifests/smoke5.jsonl')))
    for name, asset in ASSETS['representations'].items():
        path=LAB/'assets/representations'/name/'asset_revision.json'
        freeze(path,asset)
    weights=table('calibration.csv')
    if {(x['source'],x['representation']) for x in weights}!={(m,r) for m in c.SOURCES for r in c.REPS}:
        raise ValueError('Incomplete calibration grid')
    for r in weights:
        mid, name=r['source'],r['representation']
        asset=ASSETS['representations'][name]
        if (asset['revision'],asset['repo_id'])!=(r['revision'],r['model']):
            raise ValueError('Calibration asset mismatch')
        rep=dict(name=name,asset=asset,layer=int(r['layer']),pooling=r['pooling'],
                 transformers=r['transformers'],attention='eager')
        freeze(LAB/'runs/multisource_aro/calibration'/mid/name/'calibration.json',
               dict(model=mid,representation=rep,beta=float(r['beta']),rho=float(r['rho']),
                    source='data/calibration.csv'))


def invoke(mid, script, *args):
    threads='1' if mid=='A01' else '4' if mid=='A02' else '2'
    env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(LAB/'src'),str(LAB/'scripts')]),
             PYTHONHASHSEED='20261116', OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
             OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
             TRANSFORMERS_OFFLINE='1', HF_HUB_OFFLINE='1')
    subprocess.run([str(executable(mid)), '-B', str(script), *args], cwd=LAB, env=env, check=True)


def repeat(name, device):
    from audit import audit_generation, audit_transfer, combine, export, source_map
    root=STATE/name
    scratch=root/'local'
    scratch.mkdir(exist_ok=True)
    protocol=c.digest(root/'protocol.json')
    indices=','.join(map(str,range(c.N)))
    for group in GROUPS:
        mid=group['source']
        invoke(mid, OPS/'worker.py', name, 'generate', mid, device, indices, group['variant'])
    lanes=c.read_json(root/'lanes.json')
    for i in range(NODES):
        audit_generation(lanes[i*len(lanes)//NODES:(i+1)*len(lanes)//NODES],
                         scratch/f'source-{i}.csv',protocol,SEEDS[name])
    lookup=source_map(scratch)
    for mid in c.RECEIVERS:
        invoke(mid, OPS/'worker.py', name, 'transfer', mid, 'cpu' if mid in ('A01','A02') else device, indices)
    for i in range(NODES):
        audit_transfer(i,scratch/f'transfer-{i}.csv',lookup,protocol)
    files={}
    for stage in ('source','transfer'):
        dest=root/(stage+'_observations.csv')
        values=sorted(combine(scratch,stage),key=lambda r:(r['source'],r['variant'],r.get('receiver',''),r['id']))
        export(dest,values)
        files[dest.name]=dict(sha256=c.digest(dest),count=len(values))
    c.write_json(root/'complete.json',dict(protocol=protocol,seed=SEEDS[name],files=files))


def run(device):
    prepare()
    for mid in c.RECEIVERS:
        invoke(mid,LAB/'scripts/validate_common200.py','--model',mid,'--device',device)
    import seal_common200, freeze_common200
    seal_common200.main()
    freeze_common200.main()
    for group in c.experiments():
        mid=group['source']
        invoke(mid,LAB/'scripts/common200_worker.py','generate','--model',mid,
               '--device',device,'--variant',group['variant'])
    for mid in c.RECEIVERS:
        invoke(mid,LAB/'scripts/common200_worker.py','transfer','--model',mid,'--device',device)
    invoke('A03',LAB/'scripts/report_common200.py','--observations')
    prepare_repeats(check_inputs(), schedule())
    for name in SEEDS:
        repeat(name,device)
    from aggregate import aggregate
    from check_results import verify
    aggregate()
    verify()
    print('New results: code/Common200DlcOps/state/summary/method_summary.csv')


def main(argv):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check','prepare','run'])
    parser.add_argument('--device', default='cuda:0',help='one neural backend device, default cuda:0')
    args=parser.parse_args(argv)
    if not __debug__:
        parser.error('Checks require Python without -O')
    preflight()
    if args.action=='prepare':
        prepare()
        print('Wrote local manifests and frozen calibration inputs.')
    elif args.action=='run':
        run(args.device)
