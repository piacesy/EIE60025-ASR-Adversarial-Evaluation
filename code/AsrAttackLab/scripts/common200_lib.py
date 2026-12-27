"""Fixed cohort and experiment registry for the complete Common200 campaign."""
import errno
import hashlib
import json
from pathlib import Path
import time

from asr_attack_lab.io import ROOT, digest, write_json, write_jsonl

RUN = ROOT / 'runs/Common200'
REPORT = ROOT / 'reports/Common200'
MANIFEST = ROOT / 'manifests/Common200.jsonl'
CANDIDATE = ROOT / 'manifests/Common200.candidates.jsonl'
TARGETS = ROOT / 'manifests/Common200.targets.json'
SOURCES = ['A03','A04','A05','A06','A07','A08','A09','A10','B01','S01','S02']
RECEIVERS = ['A01','A02'] + SOURCES
REPS = ['wav2vec2','hubert','wavlm']
N = 200
BASE = dict(steps=500, epsilon_db=-35, alpha_divisor=10, seed=20261116, decode_every=25)


def read_text(path, attempts=6):
    for i in range(attempts):
        try:return Path(path).read_text()
        except OSError as e:
            if e.errno!=errno.ESTALE or i==attempts-1:raise
            time.sleep(.1*(i+1))


def read_json(path):return json.loads(read_text(path))


def rows(path=MANIFEST):return [json.loads(line) for line in read_text(path).splitlines() if line.strip()]


def signature(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def specifications():return {m['id']:m for m in read_json(ROOT/'configs/models.json')}


def experiments():
    out=[]
    for mid in SOURCES:
        out += [dict(source=mid,variant='PGD-'+d,method='PGD',direction=d,transfer=d=='targeted')
                for d in ['targeted','untargeted']]
        out += [dict(source=mid,variant='ARO-'+rep,method='PGD+ARO-calibrated',direction='targeted',
                     representation=rep,transfer=True) for rep in REPS]
    for variant,method,direction in [('CW','C&W','targeted'),('CW-ARO180','C&W+ARO','targeted'),
                                    ('PGD-ARO180','PGD+ARO','targeted'),('FLAMA','FLAMA','untargeted')]:
        out.append(dict(source='A03',variant=variant,method=method,direction=direction,
                        legacy=True,transfer=direction=='targeted'))
    out.append(dict(source='A03',variant='PGD-scaling',method='PGD+scaling',direction='untargeted',
                    dependency='PGD-untargeted',transfer=False))
    for mid in ['A01','A02']:
        out += [dict(source=mid,variant='RandomBlock-'+d,method='RandomBlock',direction=d,transfer=False)
                for d in ['targeted','untargeted']]
    return out


def group(mid,variant):return next(g for g in experiments() if g['source']==mid and g['variant']==variant)


def case_dir(g,sid):return RUN/'attacks'/g['source']/g['variant']/sid


def verified_result(g,sid):
    folder=case_dir(g,sid);v=read_json(folder/'verified.json');p=folder/v['result_relative']
    if digest(p)!=v['result_sha256']:raise ValueError('Changed verified result')
    return p,read_json(p)


def counts():
    groups=experiments();grad=[g for g in groups if g['method'] not in ['RandomBlock','PGD+scaling']]
    transfers=[g for g in groups if g['transfer']]
    return dict(groups=len(groups),source_results=len(groups)*N,gradient_optimizations=len(grad)*N,
        query_optimizations=4*N,postprocessing_results=N,transfer_decodes=len(transfers)*12*N,
        transfer_groups=len(transfers)*12,clean_receiver_decodes=len(RECEIVERS)*N)
