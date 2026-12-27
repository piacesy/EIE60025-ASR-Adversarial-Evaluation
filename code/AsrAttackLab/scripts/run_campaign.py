"""Run qualified backends on local devices, then seal a common test cohort.

Each subprocess has its own uv environment. Failed integration never counts as
attack resistance. Persistent artifacts allow interrupted jobs to be resumed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--devices',nargs='+',type=int,default=[0,1,2,3,4,5,6])
    p.add_argument('--name',default='Common20Pgd500')
    args=p.parse_args()
    specs={m['id']:m for m in json.loads((ROOT/'configs/models.json').read_text())}
    out=ROOT/'runs/campaigns'/args.name
    out.mkdir(parents=True,exist_ok=True)
    slots=queue.Queue()
    for device in args.devices:slots.put(device)
    lock=threading.Lock()
    state={'pid':os.getpid(),'started_at':time.time(),'requested_models':args.models,'devices':args.devices,'models':{}}

    def update(mid,stage,**kwargs):
        with lock:
            state['models'][mid]={'stage':stage,'updated_at':time.time(),**kwargs}
            tmp=out/'state.tmp'
            tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2))
            os.replace(tmp,out/'state.json')
        print(mid,stage,kwargs,flush=True)

    def execute(mid,device,command,extra):
        update(mid,command,device=device)
        log=out/f'{mid}.{command}.log'
        with log.open('a') as f:
            r=subprocess.run(['bash',str(ROOT/'scripts/run_backend.sh'),specs[mid]['environment'],
                              command,'--model',mid,'--device',f'cuda:{device}',*extra],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
        if r.returncode:
            update(mid,'failed',failed_stage=command,returncode=r.returncode,log=log.relative_to(ROOT).as_posix())
            return False
        return True

    def prepare(mid):
        device=slots.get()
        try:
            status=json.loads((ROOT/'runs/qualification'/mid/'status.json').read_text())
            if status['status']!='attack_ready' or len(status['checks'])<5:
                update(mid,'not_qualified',qualification_status=status['status'])
                return False
            if not execute(mid,device,'validate',['--manifest','manifests/test20.candidates.jsonl']):return False
            update(mid,'prepared',device=device)
            return True
        except Exception as e:
            update(mid,'failed',error=str(e));return False
        finally:slots.put(device)

    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        futures={pool.submit(prepare,m):m for m in args.models}
        passed=[futures[f] for f in as_completed(futures) if f.result()]
    passed=sorted(passed)
    if not passed:raise SystemExit('No model completed development and target validation')
    manifest=ROOT/'manifests'/f'{args.name}.jsonl'
    result=subprocess.run(['bash',str(ROOT/'scripts/run_backend.sh'),'HfAsr','seal',
                           '--manifest','manifests/test20.candidates.jsonl','--models',*passed,'--out',str(manifest)],cwd=ROOT)
    if result.returncode:raise SystemExit('Common target validation failed; no formal run started')
    state['participating_models']=passed

    def formal(mid):
        device=slots.get()
        try:
            if not execute(mid,device,'run',['--manifest','manifests/smoke5.jsonl','--stage','dev','--steps','200']):
                return False
            ok=execute(mid,device,'run',['--manifest',str(manifest),'--stage','formal','--steps','500'])
            if ok:update(mid,'formal_completed',device=device)
            return ok
        finally:slots.put(device)

    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        completed=[m for m,ok in zip(passed,pool.map(formal,passed)) if ok]
    state['formal_completed_models']=completed
    # Transfer uses targeted files only. Generation is never repeated for a new target model.
    def transfer(mid):
        device=slots.get()
        try:
            ok=execute(mid,device,'transfer',['--manifest',str(manifest),'--sources',*completed])
            if ok:update(mid,'transfer_completed',device=device)
        finally:slots.put(device)
    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        list(pool.map(transfer,completed))
    state['finished_at']=time.time()
    update('_campaign','finished',formal_completed_models=completed)


if __name__=='__main__':main()
