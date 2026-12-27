"""Complete missing transfer cells after all PPU generation jobs terminate."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--devices', type=int, nargs='+', default=list(range(7)))
args = parser.parse_args()
if not args.devices or len(set(args.devices)) != len(args.devices):
    raise ValueError('Device list must be nonempty and unique')
out = ROOT / 'runs/campaigns/FinalizeCommon20'
out.mkdir(parents=True, exist_ok=True)
expected = ['A03', 'A04', 'A05', 'A06', 'A07', 'A08', 'A09', 'A10', 'B01', 'S01', 'S02']


def save(stage, **kwargs):
    tmp = out / 'state.tmp'; tmp.write_text(json.dumps({'pid': os.getpid(), 'stage': stage, 'updated_at': time.time(), **kwargs}, indent=2))
    os.replace(tmp, out / 'state.json')


def terminal(name):
    path = ROOT / 'runs/campaigns' / name / 'state.json'
    if not path.exists(): return False
    d = json.loads(path.read_text())
    proc = Path('/proc') / str(d['pid']) / 'cmdline'
    alive = proc.exists() and any(s in proc.read_bytes() for s in [b'run_campaign.py', b'queue_'])
    # A terminated process is terminal even after an error; eligibility is checked from artifacts.
    return not alive or 'finished_at' in d or d.get('stage') in ['completed', 'formal_completed', 'failed']


save('waiting_for_generation_and_initial_transfer')
while not all(terminal(n) for n in ['Common20TenModels', 'SsmCommon20', 'ParaformerRetry']): time.sleep(15)
completed = []
transfer_models = []
cohort = ROOT / 'manifests/Common20TenModels.jsonl'
cohort_hash = hashlib.sha256(cohort.read_bytes()).hexdigest()
expected_pairs = {(json.loads(line)['id'], direction) for line in cohort.read_text().splitlines() for direction in ['targeted', 'untargeted']}
targeted_pairs = {pair for pair in expected_pairs if pair[1] == 'targeted'}
for mid in expected:
    for run in (ROOT / 'runs/formal' / mid).glob('*'):
        pairs = set()
        for p in run.glob('*/*/result.json'):
            r = json.loads(p.read_text())
            if r['config']['manifest_sha256'] == cohort_hash and r['config']['steps'] == 500:
                pairs.add((r['id'], r['config']['direction']))
        if targeted_pairs.issubset(pairs) and mid not in transfer_models:
            transfer_models.append(mid)
        if pairs == expected_pairs and mid not in completed:
            completed.append(mid)
missing = sorted(set(expected) - set(completed))
save('transfer_running', completed_models=completed, missing_models=missing, transfer_models=transfer_models, devices=args.devices)
specs = {r['id']: r for r in json.loads((ROOT / 'configs/models.json').read_text())}
devices = queue.Queue()
for d in args.devices: devices.put(d)


def transfer(mid):
    device = devices.get()
    try:
        env = specs[mid]['environment']
        entry = [str(ROOT / 'scripts/run_extension.py')] if mid == 'B01' else ['-m', 'asr_attack_lab.cli']
        cli_args = [*entry, 'transfer', '--model', mid, '--device', f'cuda:{device}', '--manifest', 'manifests/Common20TenModels.jsonl', '--sources', *transfer_models]
        command = ['bash', '-c', 'source "$1/scripts/local_env.sh"; exec "$1/../uvs/$2/.venv/bin/python" "${@:3}"', 'final-transfer', str(ROOT), env, *cli_args]
        with (out / f'{mid}.log').open('a') as f: r = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        return mid, r.returncode
    finally: devices.put(device)


with ThreadPoolExecutor(max_workers=len(args.devices)) as pool: results = dict(pool.map(transfer, transfer_models))
# Avoid simultaneous writes with the native HMM campaign's own transfer pass.
save('waiting_for_native_hmm', completed_models=completed, missing_models=missing, transfer_models=transfer_models, returncodes=results)
while not terminal('NativeHmmQueries'): time.sleep(15)
for mid in ['A01', 'A02']:
    command = ['bash', '-c', 'source "$1/scripts/local_env.sh"; exec "$1/../uvs/KaldiAsr/.venv/bin/python" "$1/scripts/run_native_hmm.py" --command transfer --model "$2"', 'hmm-transfer', str(ROOT), mid]
    with (out / f'{mid}.log').open('a') as f: r = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    results[mid] = r.returncode
save('completed' if not missing and not any(results.values()) else 'needs_attention', completed_models=completed, missing_models=missing, transfer_models=transfer_models, returncodes=results)
subprocess.run(['python', 'scripts/report_status.py'], cwd=ROOT)
subprocess.run(['python', 'scripts/summarize_results.py'], cwd=ROOT)
