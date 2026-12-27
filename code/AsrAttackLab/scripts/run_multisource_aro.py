"""Persistent bounded queues; no worker shares an output directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
import queue
from pathlib import Path
import subprocess
import time

from asr_attack_lab.io import ROOT, write_json
from asr_attack_lab.runner import spec_for
from multisource_aro import SOURCES, STUDY, REPRESENTATIONS


def worker(phase, model, device, representation=None, shard=0, shards=1, source_models=None):
    root=ROOT/'logs/multisource_aro'/phase
    root.mkdir(parents=True,exist_ok=True)
    name=model if representation is None else f'{model}-{representation}-{shard}-of-{shards}'
    if source_models is not None:name+='-'+('-'.join(source_models) if source_models else 'clean-cache')
    state=root/f'{name}.json'
    with (root/f'{name}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=spec_for(model)['environment']
        command=[str(ROOT.parent/'uvs'/env/'.venv/bin/python'),str(ROOT/'scripts/multisource_aro.py'),
                 phase,'--model',model,'--device',device]
        if representation: command+=['--representation',representation,'--shard',str(shard),'--shards',str(shards)]
        if source_models is not None:
            command=[command[0],str(ROOT/'scripts/multisource_transfer_cpu.py'),'--model',model,'--sources',*source_models]
        start=time.time()
        with (root/f'{name}.log').open('a') as log:
            log.write(f'\nSTART {time.ctime()} {command}\n');log.flush()
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            write_json(state,dict(phase=phase,model=model,device=device,pid=child.pid,status='running',started_at=start))
            rc=child.wait()
        result=dict(phase=phase,model=model,device=device,job=name,pid=child.pid,returncode=rc,
                    status='completed' if rc==0 else 'failed',started_at=start,finished_at=time.time())
        write_json(state,result);print(json.dumps(result),flush=True)
        return result


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['calibrate','generate','transfer'])
    p.add_argument('--devices',nargs='+',default=['cuda:0','cuda:1','cuda:2','cuda:3','cuda:4','cuda:5','cuda:7'])
    p.add_argument('--models',nargs='+')
    args=p.parse_args()
    models=args.models or list(SOURCES)
    if args.phase=='transfer' and not args.models:models=['A01','A02']+models
    cpu_models=[m for m in models if m in ['A01','A02']] if args.phase=='transfer' else []
    if cpu_models:
        with ThreadPoolExecutor(len(cpu_models)) as pool:
            warm=list(pool.map(lambda m:worker('transfer',m,'cpu',source_models=[]),cpu_models))
        if any(r['returncode'] for r in warm):raise SystemExit(1)
        models=[m for m in models if m not in cpu_models]
    # Long native-source models start first. Slots run sequentially per device.
    priority=['S02','S01','A05','A06','A10','A08','A07','B01','A09','A04','A03']
    if args.phase!='transfer':models.sort(key=lambda m:priority.index(m))
    tasks=queue.Queue()
    for m in models:
        if args.phase=='generate':
            for rep in REPRESENTATIONS:
                for shard in range(4):tasks.put((m,rep,shard,4))
        else:tasks.put((m,None,0,1))
    def consume(device):
        completed=[]
        while True:
            try:m,rep,shard,shards=tasks.get_nowait()
            except queue.Empty:return completed
            completed.append(worker(args.phase,m,device,rep,shard,shards))
    results=[]
    with ThreadPoolExecutor(len(args.devices)+4*len(cpu_models)) as pool:
        futures=[pool.submit(consume,d) for d in args.devices]
        for m in cpu_models:
            futures.extend(pool.submit(worker,'transfer',m,'cpu',source_models=SOURCES[i::4]) for i in range(4))
        for f in as_completed(futures):
            value=f.result()
            # GPU queues return lists; individual CPU shards return one dict.
            results.extend(value if isinstance(value,list) else [value])
    write_json(STUDY/f'{args.phase}_completion.json',dict(results=results,finished_at=time.time(),
               completed=sum(r['returncode']==0 for r in results),failed=sum(r['returncode']!=0 for r in results)))
    if any(r['returncode'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
