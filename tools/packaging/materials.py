from pathlib import Path
import csv, json, subprocess, hashlib, shutil, zipfile, collections,sys,re
import os
base=Path(__file__).resolve().parents[2]
home=Path(os.environ.get('ASR_EXPERIMENT_ROOT',base.parent.parent)).resolve()
if not (home/'AsrAttackLab/runs/Common200').is_dir() or not (home/'Common200DlcOps/state/seed3').is_dir():
 raise SystemExit('Set ASR_EXPERIMENT_ROOT to the original workspace with the raw runs and seed folders.')
ops=home/'Common200DlcOps'
lab=home/'AsrAttackLab'
data=base/'data'
envroot=base/'environments'
def load(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader()
  w.writerows(rows)
def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]
aud=load(ops/'results/audit.json')
for path in sorted((ops/'results').glob('*.csv')):
 mark=aud['checks'] if path.name=='method_summary.csv' else aud['summary']['files'][path.name]
 assert sha(path)==mark['sha256']
 shutil.copyfile(path,base/'outputs/summary'/path.name)
p=load(lab/'reports/Common200/protocol.json')
prov=load(lab/'manifests/provenance.json')
sel=load(lab/'reports/Common200/selection.json')
sel={k:v for k,v in sel.items() if k not in ['source_index','target_index','expected','candidate_sha256','target_reference_sha256']}
pairs=lines(lab/'manifests/Common200.jsonl')
dev=lines(lab/'manifests/smoke5.jsonl')
refs=load(lab/'manifests/Common200.targets.json')
assert len(refs)==len(pairs)==200 and len(dev)==5
assert set(r['id'] for r in pairs).isdisjoint({x['id'] for x in dev})
assert set(r['speaker_id'] for r in pairs).isdisjoint({x['speaker_id'] for x in dev})
assert set(r['target_source_id'] for r in dev).isdisjoint(refs)
assert len(set(r['target_source_id'] for r in pairs))==200
assert set(collections.Counter(r['speaker_id'] for r in pairs).values())=={5}
assert all(sha(lab/x['audio'])==x['audio_sha256'] for x in pairs+dev+list(refs.values()))
def clean(r):return {k:v for k,v in r.items() if k not in ('audio','target_status')}
dump(data/'test_pairs.csv',[dict(**clean(r),target_audio_sha256=refs[r['target_source_id']]['audio_sha256']) for r in pairs])
dump(data/'development.csv',[clean(r) for r in dev])
save(data/'protocol.json',dict(corpus=prov['dataset'],revision=prov['revision'],license=prov['license'],download='https://www.openslr.org/12/',selection=sel,
   base_seeds=aud['summary']['seeds'],sample_seed='base_seed + cohort_index',common_settings={k:v for k,v in p['base'].items() if k!='seed'},
   variants=['PGD-targeted','ARO-wav2vec2','ARO-hubert','ARO-wavlm'],sources=p['source_models'],receivers=p['receivers'],exclude_self_transfer=True,
   root_manifest_sha256=p['manifest_sha256'],development_manifest_sha256=sha(lab/'manifests/smoke5.jsonl'),
   models_frozen=True,calibration_n=5, sample_rate_hz=16000, sample_format='mono PCM_16',primary=dict(n_seeds=3,n_clips=200,n_source=26400,n_transfer=316800),
   additional_controls=dict(base_seed=20261116,n_source=4000,n_transfer=7200)))
models=[]
for m in load(lab/'configs/models.json'):
 if m['id'] not in p['receivers']:continue
 mid=m['id']
 path=lab/'assets/models'/('A02Vosk' if mid=='A02' else mid)/'asset_revision.json'
 rev=load(path) if path.exists() else {}
 url='https://huggingface.co/'+m['model'] if m.get('asset_format')=='hf' or mid=='A06' else rev.get('source',m.get('source',''))
 if mid=='A05':url='https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_conformer_transducer_small'
 code=m.get('source','') if mid in ('A09','B01') else ''
 if mid=='S01':code='https://github.com/wenet-e2e/wenet'
 if mid=='S02':code='https://github.com/k2-fsa/icefall'
 if mid in ('S01','S02','B01'):
  repo=lab/'assets/code'/dict(S01='Wenet',S02='Icefall',B01='HedgeMamba')[mid]
  commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
 else:commit=''
 models.append({**{k:m[k] for k in ('id','architecture','backbone','mode','model','environment')},'source_in_primary':int(mid in p['source_models']),'model_url':url,
   'model_revision':rev.get('revision','1.6.0' if mid=='A05' else ''),'code_url':code,'code_commit':commit})
dump(data/'models.csv',models)
cal=[]
for m in p['source_models']:
 for rep in ('wav2vec2','hubert','wavlm'):
  r=load(lab/'runs/multisource_aro/calibration'/m/rep/'calibration.json')
  a=r['representation']
  cal.append(dict(source=m,representation=rep,model=a['asset']['repo_id'],revision=a['asset']['revision'],layer=a['layer'],pooling=a['pooling'],transformers=a['transformers'],beta=r['beta'],rho=r['rho']))
dump(data/'calibration.csv',cal)
runtime=load(lab/'reports/host_runtime.json')
save(envroot/'runtime.json',dict(python=runtime['python'],os='Linux x86_64',uv='0.13.8',device='PPU-ZW810',cuda_compatibility='12.9',torch=runtime['torch'],torchaudio=runtime['torchaudio'],torch_wheel_sha256=runtime['torch_origin']['archive_info']['hashes']['sha256'],system_site_packages=True,threads={'A01':1,'A02':4,'neural':2}))
(base/'requirements.txt').write_text('# Shared host runtime for the nine model environments. Python 3.12.3.\n# Use the matching preinstalled PPU builds. Each backend has its own additional pins.\ntorch==2.9.0\ntorchaudio==2.9.0\ntorchvision==0.24.0\ntriton==3.5.0+gitcc5446cf\n')
for env in sorted({m['environment'] for m in models}):
 root=home/'uvs'/env
 target=envroot/env
 target.mkdir(exist_ok=True)
 lines0=subprocess.check_output([home/'uvs/.tools/bin/uv','export','--project',root,'--offline','--frozen','--no-header','--no-annotate','--no-dev','--no-hashes','--no-emit-local'],text=True).splitlines()
 assert not any(('://' in s or '/' in s or ' @ ' in s) for s in lines0)
 extra=[]
 if env=='EspnetAsr':extra.append('soxr==1.1.0')
 if env in ('IcefallAsr','WenetAsr'):
  extra+=['transformers==4.57.1','huggingface-hub==0.34.0','tokenizers==0.22.2','safetensors==0.8.0','soxr==1.1.0','librosa==0.10.2.post1','scipy==1.11.4','scikit-learn==1.9.1']
 if extra:lines0+=['','# Runtime supplements observed outside the original uv lock.',*extra]
 (target/'requirements.txt').write_text('# Python 3.12.3. Install in this backend environment only.\n-r ../../requirements.txt\n'+'\n'.join(lines0)+'\n')
 print(env,len(lines0),flush=True)
print('prepared',len(models),len(cal))
