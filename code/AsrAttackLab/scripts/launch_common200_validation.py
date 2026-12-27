"""Bounded local PPU/CPU validation queues, with persistent child records."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess
import time
from common200_lib import *


def run(mid,device,shard=0,shards=1):
    name=f'{mid}-{shard}-of-{shards}';folder=RUN/'validation_jobs';folder.mkdir(parents=True,exist_ok=True)
    env=specifications()[mid]['environment']
    args=[str(ROOT.parent/'uvs'/env/'.venv/bin/python'),str(ROOT/'scripts/validate_common200.py'),
          '--model',mid,'--device',device,'--shard',str(shard),'--shards',str(shards)]
    with (folder/f'{name}.log').open('a') as log:
        child=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        write_json(folder/f'{name}.json',dict(status='running',pid=child.pid,model=mid,device=device))
        code=child.wait()
    record=dict(status='completed' if code==0 else 'failed',returncode=code,model=mid,device=device,finished_at=time.time())
    write_json(folder/f'{name}.json',record);print(name,record,flush=True);return record


if __name__=='__main__':
    devices=['cuda:0','cuda:1','cuda:2','cuda:3','cuda:4','cuda:5','cuda:7']
    ordered=['S02','S01','A07','A09','A06','A05','A10','A08','B01','A04','A03']
    def queue(i):return [run(m,devices[i]) for m in ordered[i::len(devices)]]
    records=[]
    with ThreadPoolExecutor(15) as pool:
        jobs=[pool.submit(queue,i) for i in range(7)]
        jobs += [pool.submit(run,m,'cpu',i,4) for m in ['A01','A02'] for i in range(4)]
        for f in as_completed(jobs):
            value=f.result();records.extend(value if isinstance(value,list) else [value])
    write_json(RUN/'validation_jobs/completion.json',dict(records=records,completed=sum(d['returncode']==0 for d in records),failed=sum(d['returncode']!=0 for d in records)))
    if any(d['returncode'] for d in records):raise SystemExit(1)
