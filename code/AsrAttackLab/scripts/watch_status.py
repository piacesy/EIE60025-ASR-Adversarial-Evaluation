"""Refresh user-readable artifacts every minute until the launched jobs end."""
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
while True:
    subprocess.run(['python', 'scripts/report_status.py'], cwd=ROOT)
    subprocess.run(['python', 'scripts/summarize_results.py'], cwd=ROOT)
    final = ROOT / 'runs/campaigns/FinalizeCommon20/state.json'
    hmm = ROOT / 'runs/campaigns/NativeHmmQueries/state.json'
    if final.exists() and hmm.exists():
        a, b = json.loads(final.read_text()), json.loads(hmm.read_text())
        repair = ROOT / 'runs/campaigns/ZipformerRepair/state.json'
        repair_done = not repair.exists() or json.loads(repair.read_text())['stage'] in ('completed', 'failed')
        if repair_done and a['stage'] in ('completed', 'needs_attention') and all(s['stage'] in ('completed', 'failed') for s in b['models'].values()):
            break
    time.sleep(60)
