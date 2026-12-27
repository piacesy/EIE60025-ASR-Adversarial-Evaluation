"""Durable local campaign; bounded workers, explicit failures, strict phase barriers."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import os
import queue
import subprocess
import threading
import time
import traceback

from common200_lib import *

JOBS=RUN/'jobs'
STATE=RUN/'campaign.json'


def worker_environment(model,device,parent=None):
    environ=dict(os.environ if parent is None else parent)
    # Vosk clean validation used four threads. One thread changes a word on
    # Common200/7176-92135-0017, so all A02 source and receiver jobs use four.
    threads='4' if model=='A02' else ('1' if device=='cpu' else '2')
    environ.update(OMP_NUM_THREADS=threads,MKL_NUM_THREADS=threads)
    return environ


def verify_source_barrier(include_scaling=False,transfer_only=False):
    protocol_sha=digest(REPORT/'protocol.json');verified=0
    for g in experiments():
        if transfer_only and not g['transfer']:continue
        if g['method']=='PGD+scaling' and not include_scaling:continue
        expected_fingerprint=signature(dict(protocol_sha256=protocol_sha,group=g))
        for row in rows():
            marker=read_json(case_dir(g,row['id'])/'verified.json')
            if marker['fingerprint']!=expected_fingerprint:raise ValueError('Changed case fingerprint')
            p,r=verified_result(g,row['id'])
            if digest(p.parent/'adversarial.wav')!=r['waveform_sha256']:raise ValueError('Changed waveform at phase barrier')
            if r['target']!=row['target'] or r['config']['seed']!=BASE['seed']+row['cohort_index']:raise ValueError('Changed target/seed at phase barrier')
            verified+=1
    return dict(verified=verified,protocol_sha256=protocol_sha,include_scaling=include_scaling,transfer_only=transfer_only,checked_at=time.time())


def make_jobs(stage,cpu):
    if stage=='generate':
        groups=[g for g in experiments() if (g['source'] in ['A01','A02'])==cpu and g['method']!='PGD+scaling']
        # Start one shard of each group, then favor expensive streaming workloads.
        order=['S02','S01','A10','A05','A06','A08','A07','A04','B01','A09','A03','A01','A02']
        groups.sort(key=lambda g:(order.index(g['source']),g['variant']))
        return [dict(stage=stage,model=g['source'],variant=g['variant'],shard=i,shards=20)
                for i in range(20) for g in groups]
    if stage=='scaling':return [] if cpu else [dict(stage='generate',model='A03',variant='PGD-scaling',shard=i,shards=20) for i in range(20)]
    return [dict(stage='transfer',model=m,shard=i,shards=24 if cpu else 4)
            for m in RECEIVERS if (m in ['A01','A02'])==cpu for i in range(24 if cpu else 4)]


def job_name(job):return '-'.join(str(job.get(k,'all')) for k in ['stage','model','variant','shard','shards'])


def run_job(job,device):
    name=job_name(job);folder=JOBS/name;folder.mkdir(parents=True,exist_ok=True)
    env=specifications()[job['model']]['environment']
    args=[str(ROOT.parent/'uvs'/env/'.venv/bin/python'),str(ROOT/'scripts/common200_worker.py'),job['stage'],
          '--model',job['model'],'--device',device,'--shard',str(job['shard']),'--shards',str(job['shards'])]
    if 'variant' in job:args+=['--variant',job['variant']]
    records=[]
    for attempt in range(1,3):
        stamp=f'{time.time_ns()}';logpath=folder/f'{stamp}.log'
        started=time.time();environ=worker_environment(job['model'],device)
        with logpath.open('a') as log:
            child=subprocess.Popen(args,cwd=ROOT,env=environ,stdout=log,stderr=subprocess.STDOUT)
            write_json(folder/'state.json',dict(job=job,device=device,pid=child.pid,status='running',log=logpath.relative_to(ROOT).as_posix(),started_at=started,
                       execution_threads={k:environ[k] for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS']}))
            code=child.wait()
        record=dict(job=job,device=device,returncode=code,status='completed' if code==0 else 'failed',
                    log=logpath.relative_to(ROOT).as_posix(),started_at=started,finished_at=time.time(),attempt=attempt,
                    execution_threads={k:environ[k] for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS']})
        write_json(folder/f'{stamp}.json',record);write_json(folder/'state.json',record);records.append(record)
        print('JOB',name,device,code,flush=True)
        if code==0:break
    return records[-1]


def run_queue(jobs,devices):
    q=queue.Queue()
    for job in jobs:q.put(job)
    results=[];mutex=threading.Lock()
    def consume(device):
        while True:
            try:job=q.get_nowait()
            except queue.Empty:return
            try:r=run_job(job,device)
            except Exception:
                r=dict(job=job,status='failed',returncode=-1,traceback=traceback.format_exc())
                write_json(JOBS/job_name(job)/'state.json',r)
            with mutex:results.append(r)
            q.task_done()
    with ThreadPoolExecutor(len(devices)) as pool:
        futures=[pool.submit(consume,d) for d in devices]
        for f in as_completed(futures):f.result()
    return results


def report(final=False):
    args=[str(ROOT.parent/'uvs/ReportTools/.venv/bin/python'),str(ROOT/'scripts/report_common200.py')]
    if final:args.append('--final')
    with (RUN/'report.log').open('a') as log:
        result=subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if final and result.returncode:raise RuntimeError('Final report/audit failed; see report.log')


def run_campaign(args):
    devices=[f'cuda:{d}' for d in args.devices.split(',') for _ in range(args.workers_per_device)]
    stop=threading.Event()
    def monitor():
        while not stop.is_set():
            report();stop.wait(60)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        start_stage=getattr(args,'start_stage','generate')
        if start_stage!='generate':
            evidence=verify_source_barrier(include_scaling=start_stage=='transfer')
            write_json(RUN/'resume_source_barrier.json',evidence)
        stages=['generate','scaling','transfer']
        for stage in stages[stages.index(start_stage):]:
            write_json(STATE,dict(status='running',stage=stage,pid=os.getpid(),started_at=time.time(),devices=devices,cpu_workers=args.cpu_workers))
            with ThreadPoolExecutor(2) as pool:
                fs=[pool.submit(run_queue,make_jobs(stage,False),devices),
                    pool.submit(run_queue,make_jobs(stage,True),['cpu']*args.cpu_workers)]
                records=[r for f in as_completed(fs) for r in f.result()]
            write_json(RUN/f'{stage}_completion.json',dict(records=records,failed=sum(r['returncode']!=0 for r in records),finished_at=time.time()))
            if any(r['returncode']!=0 for r in records):raise RuntimeError(f'{stage} has failed jobs; subsequent phase not started')
        stop.set();thread.join();report(final=True)
        write_json(STATE,dict(status='completed',finished_at=time.time(),expected=counts()))
    except Exception:
        stop.set();thread.join();write_json(STATE,dict(status='failed',traceback=traceback.format_exc(),time=time.time()))
        report();raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--devices',default='0,1,2,3,4,5,7')
    p.add_argument('--workers-per-device',type=int,default=3);p.add_argument('--cpu-workers',type=int,default=24)
    p.add_argument('--start-stage',choices=['generate','scaling','transfer'],default='generate');args=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_campaign(args)


if __name__=='__main__':main()
