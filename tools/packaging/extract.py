from pathlib import Path
import gzip, csv, json, hashlib, itertools, time, shutil, collections, os
from concurrent.futures import ThreadPoolExecutor
base=Path(__file__).resolve().parents[2]
home=Path(os.environ.get('ASR_EXPERIMENT_ROOT',base.parent.parent)).resolve()
if not (home/'AsrAttackLab/runs/Common200').is_dir() or not (home/'Common200DlcOps/state/seed3').is_dir():
 raise SystemExit('Set ASR_EXPERIMENT_ROOT to the original workspace with the raw runs and seed folders.')
ops=home/'Common200DlcOps'
lab=home/'AsrAttackLab'
out=base/'outputs'
seeds=[20261116,20262116,20263116]
variants={'PGD-targeted','ARO-wav2vec2','ARO-hubert','ARO-wavlm'}
cohort={r['id']:r for r in map(json.loads,(lab/'manifests/Common200.jsonl').read_text().splitlines())}
def read(p):
 for j in range(5):
  try:return p.read_bytes()
  except OSError:
   if j==4:raise
   time.sleep(.4)
def dump(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader()
  w.writerows(rows)
def get(row):
 sid=row['id']
 folder=run/'attacks'/row['source']/row['variant']/sid
 marker=json.loads(read(folder/'verified.json'))
 rel=Path(marker['result_relative'])
 assert len(rel.parts)==2 and rel.name=='result.json' and rel.parent.name.startswith('attempt-')
 parent=folder/rel.parent
 item=read(parent/'result.json')
 assert hashlib.sha256(item).hexdigest()==marker['result_sha256']
 meta=json.loads(item)
 assert (meta['source_model'],meta['variant'],meta['id'])==(row['source'],row['variant'],sid)
 assert meta['config']['seed']==seed+cohort[sid]['cohort_index']
 assert meta['waveform_sha256']==marker['waveform_sha256']
 assert meta['gradient_calls']==int(row['gradients'])==500
 vals=[json.loads(s) for s in read(parent/'candidates.jsonl').splitlines()]
 assert [a['step'] for a in vals]==[-1,0]+list(range(25,501,25))
 assert int(any(int(a['key'][0])==0 for a in vals))==int(row['target_exact'])
 entry={**row,'seed':str(meta['config']['seed']),'waveform_sha256':marker['waveform_sha256'],'result_sha256':marker['result_sha256']}
 assert all(entry[k]==row[k] for k in row)
 stem=[seed,row['source'],row['variant'],sid]
 steps=[stem+[a['step'],1-int(a['key'][0]),*a['key'][1:]] for a in vals]
 details=[]
 if cohort[sid]['cohort_index']==0:
  raw=[json.loads(x) for x in read(parent/'curve.jsonl').splitlines()]
  assert [v['step'] for v in raw]==list(range(1,501))
  details=[stem+[v['step'],v['loss'],v['gradient_l2'],v['elapsed_seconds']] for v in raw]
 return entry,steps,details

with gzip.open(out/'curves/decode_checkpoints.csv.gz','wt',encoding='utf8',newline='',compresslevel=5) as fd, gzip.open(out/'curves/example_steps.csv.gz','wt',encoding='utf8',newline='',compresslevel=5) as fe,ThreadPoolExecutor(20) as pool:
 checkpoints=csv.writer(fd)
 example=csv.writer(fe)
 checkpoints.writerow(['base_seed','source','variant','id','step','target_exact','target_cer','target_wer','linf','rms'])
 example.writerow(['base_seed','source','variant','id','step','loss','gradient_l2','elapsed_seconds'])
 for i,seed in enumerate(seeds):
  run=lab/'runs/Common200' if i==0 else ops/'state'/('seed'+str(i+1))
  base=lab/'reports/Common200' if i==0 else run
  root=out/'observations'/str(seed)
  root.mkdir(exist_ok=True)
  src=list(csv.DictReader(open(base/'source_observations.csv')))
  only=[s for s in src if s['variant'] not in variants]
  if i==0:
   assert len(only)==4000
   dump(out/'single_seed/source_observations.csv',only)
  src=sorted([s for s in src if s['variant'] in variants], key=lambda x:(x['source'],x['variant'],x['id']))
  assert len(src)==8800
  seen={}
  e=0
  for row,steps,details in pool.map(get,src):
   k=(row['source'],row['variant'],row['id'])
   assert k not in seen
   seen[k]=row
   checkpoints.writerows(steps)
   example.writerows(details)
   e+=len(details)
   if len(seen)%1000==0:print(seed,len(seen),flush=True)
  assert e==22000
  dump(root/'source_observations.csv',list(seen.values()))
  flat=[]
  extra=[]
  seenrx=set()
  with (base/'transfer_observations.csv').open() as f:
   for row in csv.DictReader(f):
    if row['variant'] not in variants:
     extra.append(row)
     continue
    k=(row['source'],row['variant'],row['id'])
    dest=k+(row['receiver'],)
    assert dest not in seenrx and row['receiver']!=row['source']
    seenrx.add(dest)
    srcrow=seen[k]
    assert srcrow['speaker_id']==row['speaker_id']
    assert row.get('waveform_sha256',srcrow['waveform_sha256'])==srcrow['waveform_sha256']
    assert row.get('seed',srcrow['seed'])==srcrow['seed']
    flat.append({**row,'seed':srcrow['seed'],'waveform_sha256':srcrow['waveform_sha256']})
  if i==0:
   assert len(extra)==7200
   dump(out/'single_seed/transfer_observations.csv',extra)
  assert len(flat)==105600
  dump(root/'transfer_observations.csv',flat)
  print('complete',seed,len(seen),len(flat),flush=True)
print('Extraction finished',flush=True)
