"""Regressions for post-experiment aggregation, without model inference."""
import errno
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_multisource_aro as runner
import watch_multisource_aro as watcher


def test_transfer_combines_gpu_queue_and_individual_cpu_results(monkeypatch):
    records=[]
    monkeypatch.setattr(sys,'argv',['run','transfer','--models','A01','A03','--devices','cuda:0'])
    monkeypatch.setattr(runner,'worker',lambda phase,model,device,*args,**kwargs:
                        dict(model=model,returncode=0,status='completed'))
    monkeypatch.setattr(runner,'write_json',lambda path,data:records.append(data))
    runner.main()
    assert records[-1]['completed']==5  # One GPU queue and four HMM shards.
    assert records[-1]['failed']==0
    assert all(isinstance(x,dict) for x in records[-1]['results'])


def test_monitor_reopens_stale_file_handle(monkeypatch):
    class Snapshot:
        calls=0
        def read_text(self):
            self.calls+=1
            if self.calls==1:raise OSError(errno.ESTALE,'stale handle')
            return '{"id": 1}\n'
    monkeypatch.setattr(watcher.time,'sleep',lambda seconds:None)
    p=Snapshot()
    assert watcher.read_snapshot(p)=='{"id": 1}\n'
    assert p.calls==2


def test_monitor_does_not_hide_other_io_errors():
    class Broken:
        def read_text(self):raise OSError(errno.EIO,'read error')
    with pytest.raises(OSError,match='read error'):
        watcher.read_snapshot(Broken())
