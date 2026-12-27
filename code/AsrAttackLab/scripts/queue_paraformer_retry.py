"""Retry the corrected Paraformer backend on another released campaign device."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'runs/campaigns/ParaformerRetry'
out.mkdir(parents=True, exist_ok=True)


def save(stage, **kwargs):
    tmp = out / 'state.tmp'
    tmp.write_text(json.dumps({'pid': os.getpid(), 'stage': stage, 'updated_at': time.time(), **kwargs}, indent=2))
    os.replace(tmp, out / 'state.json')


save('waiting_for_released_device')
while True:
    s = json.loads((ROOT / 'runs/campaigns/Common20TenModels/state.json').read_text())
    q = json.loads((ROOT / 'runs/qualification/A11/queue.json').read_text())
    pending = any(v['stage'] == 'prepared' for v in s['models'].values())
    active = {v.get('device') for v in s['models'].values() if v['stage'] in ('run', 'validate', 'transfer')}
    free = set(s['devices']) - active - {q.get('device')}
    if not pending and q.get('device') is not None and free:
        device = max(free); break
    time.sleep(10)
for i, cmd in enumerate([
    ['qualify', '--manifest', 'manifests/smoke5.jsonl'],
    ['validate', '--manifest', 'manifests/test20.candidates.jsonl'],
    ['run', '--manifest', 'manifests/smoke5.jsonl', '--stage', 'dev', '--steps', '200'],
    ['run', '--manifest', 'manifests/Common20TenModels.jsonl', '--stage', 'formal', '--steps', '500'],
]):
    save('running', device=device, command=cmd)
    with (out / f'{i}-{cmd[0]}.log').open('a') as f:
        r = subprocess.run(['bash', str(ROOT / 'scripts/run_backend.sh'), 'FunAsr', *cmd, '--model', 'A08', '--device', f'cuda:{device}'], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        save('failed', device=device, command=cmd, returncode=r.returncode); raise SystemExit(r.returncode)
save('formal_completed', device=device)
