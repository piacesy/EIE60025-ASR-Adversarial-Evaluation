from pathlib import Path
import csv, collections, json, statistics, hashlib, gzip, itertools, math
base=Path(__file__).resolve().parents[2]
if not __debug__:
 raise SystemExit('Verification requires Python without -O or -OO.')
out=base/'outputs'
def read(path):
 with path.open(encoding='utf-8',newline='') as f:
  yield from csv.DictReader(f)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def eq(x,y): assert math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-12),(x,y)
ids={r['id']:r for r in read(base/'data/test_pairs.csv')}
p=json.loads((base/'data/protocol.json').read_text(encoding='utf-8'))
seeds=p['base_seeds']
keys={(m,v,i) for m in p['sources'] for v in p['variants'] for i in ids}
samples={}
assert len(keys)==8800
for stage in ['source','transfer']:
 grouped={}
 for seed in seeds:
  src=out/'observations'/str(seed)/(stage+'_observations.csv')
  bucket=collections.defaultdict(list)
  seen=set()
  for row in read(src):
   k=(row['source'],row['variant'],row['id'])
   assert k in keys
   assert int(row['seed'])==seed+int(ids[k[-1]]['cohort_index'])
   assert row['speaker_id']==ids[k[-1]]['speaker_id']
   rec=row.get('receiver','')
   assert (k,rec) not in seen
   seen.add((k,rec))
   if stage=='source':
    assert int(row['gradients'])==500
    samples[(seed,*k)]=(row['waveform_sha256'],int(row['target_exact']))
   else:
    assert rec in p['receivers'] and rec!=k[0]
    assert row['waveform_sha256']==samples[(seed,*k)][0]
    eq(float(row['wer'])-float(row['clean_wer']),row['wer_increase'])
   bucket[(seed,*k[:2],rec)].append(row)
  assert len(seen)==(8800 if stage=='source' else 105600)
  for k,rows in bucket.items():
   assert len(rows)==200
   def avg(field):return statistics.fmean(float(x[field]) for x in rows)
   m=dict(clean_wer=avg('clean_wer'),target_exact_rate=avg('target_exact'),wer=avg('adversarial_wer' if stage=='source' else 'wer'))
   m['wer_increase']=m['wer']-m['clean_wer']
   if stage=='source':m['target_cer']=avg('target_cer')
   grouped[k]=m
  print(stage,seed,len(seen),flush=True)
 raw=list(read(out/'summary'/(stage+'_by_seed.csv')))
 assert len(raw)==len(grouped)
 for r in raw:
  k=(int(r['base_seed']),r['source'],r['variant'],r['receiver'])
  for field,x in grouped[k].items():eq(r[field],x)
 for r in read(out/'summary/method_summary.csv'):
  if r['stage']!=stage:continue
  field=r['metric']
  xs=[];ds=[]
  for i,seed in enumerate(seeds,1):
   val=statistics.fmean(d[field] for k,d in grouped.items() if k[0]==seed and k[2]==r['method'])
   ref=statistics.fmean(d[field] for k,d in grouped.items() if k[0]==seed and k[2]=='PGD-targeted')
   eq(val,r['seed'+str(i)])
   xs.append(val);ds.append(val-ref)
  eq(statistics.mean(xs),r['mean']);eq(statistics.stdev(xs),r['sample_sd'])
  eq(statistics.mean(ds),r['mean_delta_vs_pgd']);eq(statistics.stdev(ds),r['paired_sd'])
 for suffix in ('stability','paired_delta'):
  for r in read(out/'summary'/(stage+'_'+suffix+'.csv')):
   xs=[grouped[(s,r['source'],r['variant'],r['receiver'])][r['metric']] for s in seeds]
   if suffix=='stability':
    eq(statistics.mean(xs),r['mean']);eq(statistics.stdev(xs),r['sample_sd'])
   else:
    ds=[x-grouped[(s,r['source'],'PGD-targeted',r['receiver'])][r['metric']] for s,x in zip(seeds,xs)]
    eq(statistics.mean(ds),r['mean_delta']);eq(statistics.stdev(ds),r['sample_sd_delta'])
 for path,n in [(out/'single_seed'/(stage+'_observations.csv'),4000 if stage=='source' else 7200)]:
  extra=list(read(path));assert len(extra)==n and not any(x['variant'] in p['variants'] for x in extra)
for filename,num in [('decode_checkpoints',580800),('example_steps',66000)]:
 with gzip.open(out/'curves'/(filename+'.csv.gz'),'rt',newline='') as f:
  rows=csv.reader(f);next(rows)
  total=0
  groups=set()
  for key,g in itertools.groupby(rows,lambda r:(int(r[0]),*r[1:4])):
   assert key not in groups and key in samples
   groups.add(key)
   obs=list(g);total+=len(obs)
   steps=[int(r[4]) for r in obs]
   if filename=='decode_checkpoints':
    assert steps==[-1,0]+list(range(25,501,25))
    assert max(int(r[5]) for r in obs)==samples[key][1]
   else:assert steps==list(range(1,501)) and key[-1]=='2830-3980-0064'
  assert total==num
  print(filename,total,flush=True)
for line in (base/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
 digest,name=line.split('  ',1)
 rel=Path(name)
 if rel.is_absolute() or '..' in rel.parts or (base/rel).is_symlink():
  raise SystemExit('Unexpected path in SHA256SUMS')
 if sha(base/rel)!=digest:
  raise SystemExit('Checksum mismatch: '+name)
print('Verified checksums, source and transfer statistics, and curves.')
