"""One process per DLC node. Peers share only immutable inputs and phase markers."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import hashlib
import socket
import sys
import time
import traceback
from audit import audit_generation, audit_transfer, combine, export, source_map
from launch import invoke
from plan import HERE, GPUS, WIDTH, NODES, bind, c, require, STATE, SEEDS, freeze, NEMO


def deployment(folder):
    paths = [HERE / x for x in ['plan.py','worker.py','entry.sh','env.sh','node.py','launch.py','audit.py']]
    return {p.relative_to(HERE).as_posix(): c.digest(p) for p in paths+[folder/'protocol.json',folder/'lanes.json',STATE/'nemo'/NEMO]}


def peer_id(run):
    return hashlib.sha256((run + '\0' + socket.gethostname()).encode()).hexdigest()


def transfer_jobs(rank):
    for i,mid in enumerate(['S02','S01','A10','B01','A06','A08','A05','A07','A09','A04','A03']):
        yield mid,f'cuda:{i%GPUS}',list(range(rank,200,NODES)),0
    for mid in ['A01','A02']:
        for j in range(4):
            yield mid,'cpu',list(range(rank+j*NODES,200,4*NODES)),j


def execute(name, run):
    rank = int(os.environ.get('RANK',os.environ.get('NODE_RANK','-1')))
    require(int(os.environ['WORLD_SIZE'])==NODES and 0<=rank<NODES, 'DLC topology')
    folder = bind(name)
    root = folder/'jobs'/run
    logs = root/f'node{rank}'
    logs.mkdir(parents=True,exist_ok=True)
    protocol = c.digest(folder/'protocol.json')
    deadline = time.monotonic()+350*60
    def mark(phase, **extra):
        info = dict(time=time.time(),rank=rank,host=peer_id(run),phase=phase,protocol=protocol,**extra)
        c.write_json(root/f'{phase}-{rank}.json',info)
        print('PHASE',rank,phase,info['time'],flush=True)

    def wait(phase, peers=range(NODES)):
        paths = [root/f'{phase}-{r}.json' for r in peers]
        while not all(p.exists() for p in paths):
            if list(root.glob('failed-*.json')):
                raise RuntimeError('peer failed')
            if time.monotonic()>deadline:
                raise TimeoutError(phase)
            time.sleep(5)
        return [c.read_json(p) for p in paths]

    def generate(lane, detail):
        device = f'cuda:{lane%GPUS}'
        time.sleep(lane*0.65)
        for j,t in enumerate(detail['tasks']):
            invoke(logs/f'generate-{lane:02}-{j:02}.log', name,'generate',t['model'],device,t['indices'],t['variant'])

    try:
        import torch
        pins = deployment(folder)
        require(c.read_json(folder/'deployment.json')==pins,'deployment changed')
        require(torch.cuda.device_count()==GPUS and torch.__version__=='2.9.0' and torch.version.cuda=='12.9','runtime')
        require(not (root/f'ready-{rank}.json').exists(),'use a new run id for a restart')
        lanes = c.read_json(folder/'lanes.json')[rank*WIDTH:(rank+1)*WIDTH]
        mark('ready',device=torch.cuda.get_device_name(),pin=c.signature(pins))
        nodes = wait('ready')
        require(len({n['host'] for n in nodes})==8 and len({n['pin'] for n in nodes})==1, 'peer identity')
        mark('generating')
        with ThreadPoolExecutor(max_workers=WIDTH) as pool:
            futures = [pool.submit(generate,i,lane) for i,lane in enumerate(lanes)]
            for future in as_completed(futures):
                future.result()
        count = audit_generation(lanes,root/f'source-{rank}.csv',protocol,SEEDS[name])
        mark('generated',count=count)
        require(sum(s['count'] for s in wait('generated'))==8800,'source total')
        sources = source_map(root)
        mark('transferring')
        with ThreadPoolExecutor(max_workers=19) as pool:
            futures = [pool.submit(invoke,logs/f'transfer-{mid}-{j}.log',name,'transfer',mid,device,indices)
                       for mid,device,indices,j in transfer_jobs(rank)]
            for future in as_completed(futures):
                future.result()
        count = audit_transfer(rank,root/f'transfer-{rank}.csv',sources,protocol)
        require(deployment(folder)==pins, 'deployment drift')
        mark('transferred',count=count)
        require(sum(s['count'] for s in wait('transferred'))==105600, 'transfer total')
        if rank==0:
            files = {}
            for stage in ['source','transfer']:
                dest = folder/(stage+'_observations.csv')
                data = list(combine(root,stage))
                data.sort(key=lambda x:(x['source'],x['variant'],x.get('receiver',''),x['id']))
                export(dest,data)
                files[dest.name] = dict(sha256=c.digest(dest),count=len(data))
            complete = dict(protocol=protocol,run=run,seed=SEEDS[name],files=files,finished=time.time())
            c.write_json(folder/'complete.json',complete)
            mark('merged',files=files)
        wait('merged',[0])
        mark('done')
        if rank==0:
            wait('done')
    except BaseException:
        mark('failed',error=traceback.format_exc())
        raise


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        for name in SEEDS:
            folder = STATE/name
            freeze(folder/'deployment.json',deployment(folder))
    else:
        execute(*sys.argv[1:])
