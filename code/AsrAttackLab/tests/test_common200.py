"""Coverage, resumability and budget regressions for the enlarged campaign."""
import errno
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import common200_lib as lib
from common200_worker import query_attack, audit_waveform, Counted
from launch_common200 import make_jobs, job_name, worker_environment,verify_source_barrier
from report_common200 import cluster_ci, finalize


def test_registry_and_shards_cover_every_case_once():
    groups=lib.experiments()
    assert len(groups)==64 and len({(g['source'],g['variant']) for g in groups})==64
    expected=lib.counts()
    assert expected['source_results']==12800 and expected['transfer_decodes']==112800
    jobs=[j for stage in ['generate','scaling'] for cpu in [True,False] for j in make_jobs(stage,cpu)]
    assert len({job_name(j) for j in jobs})==len(jobs)==1280
    coverage=Counter((j['model'],j['variant'],i) for j in jobs for i in range(200) if i%j['shards']==j['shard'])
    assert len(coverage)==12800 and set(coverage.values())=={1}
    transfer=[j for cpu in [True,False] for j in make_jobs('transfer',cpu)]
    receive=Counter((j['model'],i) for j in transfer for i in range(200) if i%j['shards']==j['shard'])
    assert len(receive)==2600 and set(receive.values())=={1}


def test_sealed_balanced_cohort_and_all_models():
    data=lib.rows();assert len(data)==len({r['id'] for r in data})==200
    speakers=Counter(r['speaker_id'] for r in data)
    assert len(speakers)==40 and set(speakers.values())=={5}
    assert [r['cohort_index'] for r in data]==list(range(200))
    old=lib.rows(lib.ROOT/'manifests/Common20TenModels.jsonl')+lib.rows(lib.ROOT/'manifests/dev20.jsonl')
    assert not {r['id'] for r in data}&{r['id'] for r in old}
    seal=lib.read_json(str(lib.MANIFEST)+'.seal.json')
    assert seal['manifest_sha256']==lib.digest(lib.MANIFEST)
    assert set(seal['validation'])==set(lib.RECEIVERS)
    assert all(len(checks)==200 for checks in seal['validation'].values())


def test_stale_handle_retry_does_not_hide_other_failures(monkeypatch):
    calls=[]
    def transient(self):
        calls.append(1)
        if len(calls)==1:raise OSError(errno.ESTALE,'stale')
        return 'ok'
    monkeypatch.setattr(Path,'read_text',transient)
    assert lib.read_text('unused')=='ok' and len(calls)==2
    def missing(self):raise FileNotFoundError('missing')
    monkeypatch.setattr(Path,'read_text',missing)
    with pytest.raises(FileNotFoundError):lib.read_text('unused')


def test_verified_record_detects_changed_result(tmp_path,monkeypatch):
    monkeypatch.setattr(lib,'RUN',tmp_path)
    g=lib.group('A03','PGD-targeted');folder=lib.case_dir(g,'x');p=folder/'attempt-001/result.json'
    lib.write_json(p,{'ok':True});lib.write_json(folder/'verified.json',dict(result_relative='attempt-001/result.json',result_sha256=lib.digest(p)))
    assert lib.verified_result(g,'x')[1]['ok']
    lib.write_json(p,{'ok':False})
    with pytest.raises(ValueError,match='Changed verified'):lib.verified_result(g,'x')


def test_query_budget_includes_saved_decode_and_float64_audit(tmp_path):
    class Decoder:
        def decode(self,x):return 'HELLO' if float(x.mean())<.1001 else 'OTHER'
    a=Counted(Decoder());x=torch.full((160,),.1).mul(32768).round().div(32768)
    row=dict(id='x',speaker_id='s',text='HELLO',target='OTHER',audio='fixture',audio_sha256='fixture')
    cfg=dict(queries=6,seed=7,direction='targeted',epsilon_db=-35)
    r=query_attack(a,x,row,cfg,tmp_path)
    assert a.decode_calls==r['query_calls']==6
    assert audit_waveform(x,tmp_path/'adversarial.wav',r['epsilon'])['passed']


def test_cluster_bootstrap_and_incomplete_publication_guard():
    ci=cluster_ci(np.ones(200)*3,np.repeat(np.arange(40),5))
    assert ci['mean']==3 and ci['ci95']==[3,3] and ci['clusters']==40
    with pytest.raises(ValueError,match='Full 200/200'):
        finalize(dict(source=[dict(completed=199)],transfers=[]))


def test_vosk_threads_match_clean_validation_without_mutating_parent():
    parent={'OMP_NUM_THREADS':'9','MKL_NUM_THREADS':'9','UNRELATED':'keep'}
    vosk=worker_environment('A02','cpu',parent)
    assert vosk['OMP_NUM_THREADS']==vosk['MKL_NUM_THREADS']=='4'
    assert vosk['UNRELATED']=='keep' and parent['OMP_NUM_THREADS']=='9'
    assert worker_environment('A01','cpu',parent)['OMP_NUM_THREADS']=='1'
    assert worker_environment('A03','cuda:0',parent)['OMP_NUM_THREADS']=='2'


def test_resume_phase_cannot_skip_missing_source_result(tmp_path,monkeypatch):
    import launch_common200 as launcher
    monkeypatch.setattr(launcher,'case_dir',lambda g,sid:tmp_path/sid)
    with pytest.raises(FileNotFoundError):verify_source_barrier()
