"""Recover only missing Common200 cases after a stopped generation job."""
from concurrent.futures import ThreadPoolExecutor
import csv
import math
import os
import sys
import time
import traceback
from audit import audit_generation, audit_transfer, combine, export, source_map
from launch import invoke
from plan import HERE, STATE, SEEDS, GROUPS, GPUS, WIDTH, NODES, LAB, c, bind, freeze, partition, require
from node import deployment, peer_id

HOSTS = 4
SOXR = HERE.parent/'uvs/EspnetAsr/.venv/lib/python3.12/site-packages/soxr/soxr_ext.abi3.so'
SOXR_HASH = 'bc2cc091949ba7ea3179e2859128a433f73fb448d6d938129db1ea0204d0f969'


def pins(folder,root):
    original = deployment(folder)
    require(c.read_json(folder/'deployment.json')==original,'original deployment drift')
    require(c.digest(SOXR)==SOXR_HASH,'soxr mismatch')
    return {**original, **{p.relative_to(HERE.parent).as_posix():c.digest(p) for p in [SOXR,HERE/'resume.sh',HERE/'resume.py',root/'schedule.json']}}


def tasks_for(todo, old):
    # Prioritize stragglers. Split by estimated wall time, not by attack outcome.
    batches = []
    for g in GROUPS:
        m,v = g['source'],g['variant']
        items = [(old[m,v,i],i) for mm,vv,i in todo if (m,v)==(mm,vv)]
        if not items:
            continue
        n = min(len(items),max(1,math.ceil(sum(x for x,_ in items)/650)))
        for cost,indices in partition(items,n):
            batches.append(dict(model=m,variant=v,indices=indices,seconds=round(cost,2)))
    hosts = [[] for _ in range(HOSTS)]
    costs = [0.]*HOSTS
    for task in sorted(batches,key=lambda t:-t['seconds']):
        i = min(range(HOSTS),key=costs.__getitem__)
        hosts[i].append(task)
        costs[i]+=task['seconds']
    keys = [(t['model'],t['variant'],i) for h in hosts for t in h for i in t['indices']]
    require(len(keys)==len(todo) and set(keys)==set(todo),'recovery partition')
    return hosts


def prepare(name,run):
    from dlc import descriptor,status
    previous = 'r'+str(int(run[1:])-1)
    title = descriptor(name,previous)['title']
    path = STATE/'receipts'/(title+'.json')
    status(c.read_json(path))
    require(c.read_json(path.with_suffix('.status.json'))['Status'] in ('Failed','Stopped','Terminated'), 'wait for previous exit')
    folder = STATE/name
    root = folder/'jobs'/run
    require(not (folder/'complete.json').exists(),'already complete')
    data = c.rows()
    ids = {r['id']:r['cohort_index'] for r in data}
    with (LAB/'reports/Common200/source_observations.csv').open() as f:
        old = {(r['source'],r['variant'],ids[r['id']]):float(r['seconds']) for r in csv.DictReader(f)}
    def missing(g):
        base = folder/'attacks'/g['source']/g['variant']
        return [(g['source'],g['variant'],r['cohort_index']) for r in data if not (base/r['id']/'verified.json').is_file()]
    with ThreadPoolExecutor(max_workers=10) as pool:
        todo = [key for group in pool.map(missing,GROUPS) for key in group]
    hosts = tasks_for(todo, old)
    rec = dict(name=name,run=run,previous=previous,prior_markers=8800-len(todo),missing=len(todo),hosts=hosts)
    freeze(root/'schedule.json',rec)
    freeze(root/'pins.json',pins(folder,root))
    print('RECOVER',name,len(todo),[len(h) for h in hosts],flush=True)


def receivers(rank):
    # Two shards on the slow GPU receivers, four or eight on the CPU receivers.
    gpu = 0
    for m in ['S02','A07','A10','S01','A06','A05','B01','A04','A08','A09','A03','A01','A02']:
        k = {'S02':2,'A07':2,'A10':2,'S01':2,'A01':8,'A02':4}.get(m,1)
        for j in range(k):
            cpu = m in ['A01','A02']
            device = 'cpu' if cpu else 'cuda:'+str(gpu%GPUS)
            gpu+=int(not cpu)
            yield m,device,list(range(rank+HOSTS*j,200,HOSTS*k)),j


def execute(name,run):
    import torch
    rank = int(os.environ.get('RANK',os.environ.get('NODE_RANK','-1')))
    require(int(os.environ['WORLD_SIZE'])==HOSTS and 0<=rank<HOSTS,'DLC topology')
    folder = bind(name)
    root = folder/'jobs'/run
    logs = root/f'node{rank}'
    logs.mkdir(parents=True,exist_ok=True)
    protocol = c.digest(folder/'protocol.json')
    deadline = time.monotonic()+110*60
    def mark(phase, **extra):
        record = dict(time=time.time(),rank=rank,host=peer_id(run),phase=phase,protocol=protocol,**extra)
        c.write_json(root/f'{phase}-{rank}.json',record)
        print('PHASE',rank,phase,record['time'],flush=True)

    def wait(phase, peers=range(HOSTS)):
        paths = [root/f'{phase}-{r}.json' for r in peers]
        while not all(p.exists() for p in paths):
            require(not list(root.glob('failed-*.json')), 'peer failed')
            require(time.monotonic()<deadline, 'timeout '+phase)
            time.sleep(4)
        return [c.read_json(p) for p in paths]

    def generate(i,task):
        time.sleep(i%GPUS*0.4)
        invoke(logs/f'generate-{i:02}-00.log',name,'generate',task['model'],f'cuda:{i%GPUS}',task['indices'],task['variant'])
    def decode(job):
        m,device,idx,j=job
        invoke(logs/f'transfer-{m}-{j}.log',name,'transfer',m,device,idx)

    try:
        frozen = pins(folder,root)
        require(c.read_json(root/'pins.json')==frozen,'recovery changed')
        require(torch.cuda.device_count()==GPUS and torch.__version__=='2.9.0' and torch.version.cuda=='12.9','runtime')
        require(not (root/f'ready-{rank}.json').exists(),'duplicate launch')
        mark('ready',pin=c.signature(frozen))
        peers=wait('ready')
        require(len({x['host'] for x in peers})==HOSTS and len({x['pin'] for x in peers})==1,'peer identity')
        tasks=c.read_json(root/'schedule.json')['hosts'][rank]
        mark('generating')
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures=[pool.submit(generate,i,t) for i,t in enumerate(tasks)]
            for future in futures:
                future.result()
        mark('recovered',count=sum(len(t['indices']) for t in tasks))
        wait('recovered')
        # Re-audit all original and resumed cases, including records produced by other ranks.
        parts=list(range(rank,NODES,HOSTS))
        lanes=c.read_json(folder/'lanes.json')
        def verify(p):
            return audit_generation(lanes[WIDTH*p:WIDTH*(p+1)],root/f'source-{p}.csv',protocol,SEEDS[name])
        with ThreadPoolExecutor(max_workers=2) as pool:
            count=sum(pool.map(verify,parts))
        mark('generated',count=count)
        require(sum(x['count'] for x in wait('generated'))==8800,'source coverage')
        sources=source_map(root)
        mark('transferring')
        with ThreadPoolExecutor(max_workers=27) as pool:
            list(pool.map(decode,receivers(rank)))
        def verify_rx(p):
            return audit_transfer(p,root/f'transfer-{p}.csv',sources,protocol)
        with ThreadPoolExecutor(max_workers=2) as pool:
            count=sum(pool.map(verify_rx,parts))
        require(pins(folder,root)==frozen,'input drift')
        mark('transferred',count=count)
        require(sum(x['count'] for x in wait('transferred'))==105600,'transfer coverage')
        if rank==0:
            files={}
            for stage in ['source','transfer']:
                dest=folder/(stage+'_observations.csv')
                data=list(combine(root,stage))
                data.sort(key=lambda x:(x['source'],x['variant'],x.get('receiver',''),x['id']))
                export(dest,data)
                files[dest.name]=dict(sha256=c.digest(dest),count=len(data))
            c.write_json(folder/'complete.json',dict(protocol=protocol,run=run,seed=SEEDS[name],files=files,finished=time.time()))
            mark('merged',files=files)
        wait('merged',[0])
        mark('done')
        if rank==0:
            wait('done')
    except BaseException:
        mark('failed',error=traceback.format_exc())
        raise


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare(*sys.argv[2:])
    else:
        execute(*sys.argv[1:])
