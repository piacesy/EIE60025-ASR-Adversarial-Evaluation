"""CPU-only query attacks on two native HMM systems, followed by transfer."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'runs/campaigns/NativeHmmQueries'
out.mkdir(parents=True, exist_ok=True)
state = {'pid': os.getpid(), 'started_at': time.time(), 'models': {}}
lock = threading.Lock()


def update(mid, stage, **kwargs):
    with lock:
        state['models'][mid] = {'stage': stage, 'updated_at': time.time(), **kwargs}
        tmp = out / 'state.tmp'; tmp.write_text(json.dumps(state, indent=2)); os.replace(tmp, out / 'state.json')


def run(mid):
    for stage, queries in [('dev', 25), ('formal', 500)]:
        update(mid, stage, queries=queries)
        command = ['bash', '-c', 'source "$1/scripts/local_env.sh"; exec "$1/../uvs/KaldiAsr/.venv/bin/python" "$1/scripts/run_native_hmm.py" "${@:2}"',
                   'native-hmm', str(ROOT), '--model', mid, '--command', 'attack', '--stage', stage, '--queries', str(queries)]
        with (out / f'{mid}.{stage}.log').open('a') as f:
            r = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode:
            update(mid, 'failed', returncode=r.returncode, failed_stage=stage); return
    update(mid, 'formal_completed')


with ThreadPoolExecutor(max_workers=2) as pool: list(pool.map(run, ['A01', 'A02']))
# Formal query artifacts remain separate; incoming transfer can be refreshed at any time.
for mid in ['A01', 'A02']:
    if state['models'][mid]['stage'] == 'formal_completed':
        command = [str(ROOT / '../uvs/KaldiAsr/.venv/bin/python'), str(ROOT / 'scripts/run_native_hmm.py'), '--model', mid, '--command', 'transfer']
        with (out / f'{mid}.transfer.log').open('a') as f: r = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        update(mid, 'completed' if r.returncode == 0 else 'failed', returncode=r.returncode)
