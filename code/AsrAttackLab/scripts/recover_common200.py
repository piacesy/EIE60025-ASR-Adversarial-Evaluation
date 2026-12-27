"""Complete an archived Vosk rerun, accelerate pending S02 cases, then resume."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import subprocess
import threading
import time
import traceback

from common200_lib import *
from launch_common200 import run_queue,make_jobs,verify_source_barrier,report,STATE

RECOVERY=RUN/'recovery/vosk-thread-alignment'


def tail_jobs():
    jobs=[]
    for g in experiments():
        if g['source']!='S02':continue
        for row in rows():
            folder=case_dir(g,row['id'])
            # Leave in-flight examples with the original worker. Locks still
            # protect races if it reaches a pending example while we start it.
            if (folder/'verified.json').exists() or list(folder.glob('attempt-*')):continue
            jobs.append(dict(stage='generate',model='S02',variant=g['variant'],shard=row['cohort_index'],shards=200))
    return jobs


def gpu_recovery(tail,devices):
    records=run_queue(tail,devices)
    if any(r['returncode'] for r in records):raise RuntimeError('S02 recovery shard failed')
    # Wait for the five original workers to finish their current utterances.
    with (RUN/'supervisor.lock').open('a') as old:
        fcntl.flock(old,fcntl.LOCK_EX)
        write_json(RECOVERY/'original_supervisor_final.json',read_json(STATE))
        barrier=verify_source_barrier(transfer_only=True)
        write_json(RECOVERY/'transfer_source_barrier.json',barrier)
        write_json(STATE,dict(status='recovering',stage='vosk_query_and_neural_transfer',pid=os.getpid(),updated_at=time.time()))
    slots=[f'cuda:{d}' for d in [0,1,2,3,4,5,7] for _ in range(3)]
    scaling=run_queue(make_jobs('scaling',False),slots);records+=scaling
    if any(r['returncode'] for r in scaling):raise RuntimeError('Scaling recovery failed')
    transfer=run_queue(make_jobs('transfer',False),slots);records+=transfer
    write_json(RECOVERY/'neural_transfer_completed.json',dict(records=transfer,failed=sum(r['returncode']!=0 for r in transfer)))
    return records


def main():
    RECOVERY.mkdir(parents=True,exist_ok=True)
    with (RECOVERY/'recovery.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (RECOVERY/'archive.json').exists():raise ValueError('Original A02 results must first be archived')
        check=read_json(RECOVERY/'check-4-threads-all.json')
        if check['mismatches'] or not check['all_stable'] or len(check['records'])!=N:raise ValueError('Four-thread clean validation failed')
        jobs=[j for j in make_jobs('generate',True) if j['model']=='A02']
        tail=tail_jobs();devices=[f'cuda:{d}' for d in [0,1,2,3,4,5,7] for _ in range(2)]
        write_json(RECOVERY/'state.json',dict(status='running',pid=os.getpid(),started_at=time.time(),hmm_jobs=len(jobs),tail_jobs=len(tail)))
        stop=threading.Event()
        def monitor():
            while not stop.is_set():
                report();stop.wait(60)
        monitor_thread=threading.Thread(target=monitor,daemon=True);monitor_thread.start()
        try:
            with ThreadPoolExecutor(2) as pool:
                futures=[pool.submit(run_queue,jobs,['cpu']*24),pool.submit(gpu_recovery,tail,devices)]
                records=[r for f in futures for r in f.result()]
            write_json(RECOVERY/'jobs_completed.json',dict(records=records,failed=sum(r['returncode']!=0 for r in records)))
            if any(r['returncode'] for r in records):raise RuntimeError('Recovery jobs failed')
            # All source groups must now pass before the final receiver phase.
            with (RUN/'supervisor.lock').open('a') as old:
                fcntl.flock(old,fcntl.LOCK_EX)
                barrier=verify_source_barrier(include_scaling=True);write_json(RECOVERY/'generation_verified.json',barrier)
            write_json(RECOVERY/'state.json',dict(status='source_recovery_completed',source_barrier=barrier,finished_at=time.time()))
            stop.set();monitor_thread.join()
            with (RUN/'supervisor-recovered.log').open('a') as log:
                child=subprocess.Popen([str(ROOT.parent/'uvs/HfAsr/.venv/bin/python'),str(ROOT/'scripts/launch_common200.py'),
                    '--start-stage','transfer'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                write_json(RECOVERY/'resumed_supervisor.json',dict(pid=child.pid,started_at=time.time(),stage='transfer'))
                code=child.wait()
            if code:raise RuntimeError(f'Resumed supervisor failed with {code}')
            write_json(RECOVERY/'state.json',dict(status='completed',finished_at=time.time()))
        except Exception:
            stop.set();monitor_thread.join()
            write_json(RECOVERY/'state.json',dict(status='failed',traceback=traceback.format_exc(),time=time.time()))
            report()
            raise


if __name__=='__main__':main()
