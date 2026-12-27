"""Run the SSM branch after the GLM check releases a campaign-owned device."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'runs/campaigns/SsmCommon20'
out.mkdir(parents=True, exist_ok=True)


def save(stage, **kwargs):
    tmp = out / 'state.tmp'
    tmp.write_text(json.dumps({'pid': os.getpid(), 'stage': stage, 'updated_at': time.time(), **kwargs}, indent=2))
    os.replace(tmp, out / 'state.json')


save('waiting_for_glm_task_check')
while True:
    q = json.loads((ROOT / 'runs/qualification/A11/queue.json').read_text())
    if q['stage'] in ('completed', 'failed'):
        device = q['device']
        state = json.loads((ROOT / 'runs/campaigns/Common20TenModels/state.json').read_text())
        active = {s.get('device') for s in state['models'].values() if s['stage'] in ('run', 'validate', 'transfer')}
        if device not in active:
            break
    time.sleep(10)

commands = [
    ['qualify', '--manifest', 'manifests/smoke5.jsonl'],
    ['validate', '--manifest', 'manifests/test20.candidates.jsonl'],
    ['seal', '--manifest', 'manifests/test20.candidates.jsonl', '--models', 'B01', '--out', 'manifests/SsmCommon20.jsonl'],
    ['run', '--manifest', 'manifests/smoke5.jsonl', '--stage', 'dev', '--steps', '200'],
    ['run', '--manifest', 'manifests/SsmCommon20.jsonl', '--stage', 'formal', '--steps', '500'],
    ['transfer', '--manifest', 'manifests/SsmCommon20.jsonl', '--sources', 'A03', 'A04', 'A05', 'A06', 'A07', 'A08', 'A09', 'A10', 'S01', 'S02'],
]
for i, cmd in enumerate(commands):
    # If the main campaign starts transfer, allow that short stage to finish.
    while True:
        s = json.loads((ROOT / 'runs/campaigns/Common20TenModels/state.json').read_text())
        active = {v.get('device') for v in s['models'].values() if v['stage'] in ('run', 'validate', 'transfer')}
        if device not in active: break
        save('waiting_for_main_campaign_device', device=device, command=cmd)
        time.sleep(10)
    args = list(cmd)
    if cmd[0] != 'seal': args += ['--model', 'B01', '--device', f'cuda:{device}']
    save('running', device=device, command=cmd)
    invocation = ['bash', '-c', 'source "$1/scripts/local_env.sh"; shift; exec "$1/../uvs/MambaAsr/.venv/bin/python" "$1/scripts/run_extension.py" "${@:2}"', 'ssm-run', str(ROOT), str(ROOT), *args]
    with (out / f'{i}-{cmd[0]}.log').open('a') as f:
        r = subprocess.run(invocation, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        save('failed', device=device, command=cmd, returncode=r.returncode)
        raise SystemExit(r.returncode)
save('completed', device=device)
