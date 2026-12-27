"""Node-local launch helpers; scheduler information stays in the parent."""
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import time
from plan import HERE, LAB, STATE, c, python_for, require


def invoke(log, name, stage, model, device, indices, variant=None, attempts=2):
    env = dict(os.environ)
    for key in ('RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','LOCAL_RANK','NODE_RANK','GROUP_RANK'):
        env.pop(key, None)
    threads = '4' if model == 'A02' else ('1' if device == 'cpu' else '2')
    env.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    cmd = [str(python_for(model)), str(HERE/'worker.py'), name, stage, model, device, ','.join(map(str,indices))]
    if variant:
        cmd.append(variant)
    log.parent.mkdir(parents=True,exist_ok=True)
    for i in range(attempts):
        started = time.time()
        record = dict(stage=stage,model=model,device=device,variant=variant,indices=indices,attempt=i+1,started=started)
        c.write_json(log.with_suffix('.json'),dict(record,status='running'))
        with log.open('a') as f:
            rc = subprocess.run(cmd,env=env,cwd=LAB,stdout=f,stderr=subprocess.STDOUT).returncode
        c.write_json(log.with_suffix('.json'),dict(record,status='failed' if rc else 'complete',returncode=rc,finished=time.time()))
        print('STEP',log.stem,model,device,len(indices),rc,round(time.time()-started,1),flush=True)
        if not rc:
            return
        if i+1 < attempts:
            time.sleep(12)
    raise RuntimeError(f'worker failed: {log}')


def probe(attempt):
    import torch
    n = torch.cuda.device_count()
    print('DEVICES',n,torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),flush=True)
    require(n==8,'expected eight devices')
    logs = STATE/'probe'/attempt
    failed = []
    with ThreadPoolExecutor(max_workers=13) as pool:
        tasks = {m:pool.submit(invoke,logs/(m+'.log'),'seed2','probe',m,'cpu' if m in ('A01','A02') else f'cuda:{i%8}',[0],attempts=1)
                 for i,m in enumerate(c.RECEIVERS)}
        for mid, f in tasks.items():
            if f.exception():
                failed.append(mid)
    require(not failed, 'probe failures ' + str(failed))
    c.write_json(logs/'passed.json',dict(models=c.RECEIVERS,devices=n,torch=torch.__version__,cuda=torch.version.cuda))
    print('PROBE_ALL_OK',flush=True)


if __name__ == '__main__':
    import sys
    probe(sys.argv[1])
