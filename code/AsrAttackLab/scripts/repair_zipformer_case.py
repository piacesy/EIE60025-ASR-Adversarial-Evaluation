"""Recover the one numerical failure, retaining its original attempt evidence."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from asr_attack_lab.adapters import load_adapter
from asr_attack_lab.attack import pgd
from asr_attack_lab.audio import load_audio
from asr_attack_lab.io import ROOT, digest, read_jsonl, write_json
from asr_attack_lab.runner import runtime, spec_for

sys.path.insert(0, str(ROOT / 'extensions'))
from icefall_stable_grad import repair_discarded_exp_branches

case = '237-134500-0032'
run = ROOT / 'runs/formal/S02/5933d7dea044'
destination = run / case / 'untargeted'
out = ROOT / 'runs/diagnostics/S02NumericalRepair'
state_path = ROOT / 'runs/campaigns/ZipformerRepair/state.json'


def status(stage, **kwargs):
    write_json(state_path, {'pid': os.getpid(), 'stage': stage, 'updated_at': time.time(), 'sample': case, **kwargs})


try:
    status('loading', device=0)
    evidence = json.loads((ROOT / 'reports/zipformer_gradient_repair.json').read_text())
    assert evidence['repair_sha256'] == digest(ROOT / 'extensions/icefall_stable_grad.py')
    assert not (destination / 'result.json').exists(), 'Result already recovered'
    original = json.loads((run / 'run.json').read_text())
    assert original['code_sha256'] == runtime()['source_sha256']
    rows = read_jsonl(original['manifest'])
    index, row = next((i, r) for i, r in enumerate(rows) if r['id'] == case)
    config = {k: v for k, v in original.items() if k not in ('runtime', 'manifest', 'output')}
    config.update(seed=20261116 + index, direction='untargeted', numerical_repair={
        'implementation': 'zero cotangent through discarded overflowed ExpBackward branch',
        'extension_sha256': evidence['repair_sha256'], 'script_sha256': digest(__file__),
        'native_forward_unchanged': True, 'validation': 'reports/zipformer_gradient_repair.json'})
    adapter = load_adapter(spec_for('S02'), 'cuda:0')
    assert adapter.metadata() == original['metadata']
    native_loss = adapter.loss
    repaired_elements = []

    def loss(x, text):
        y = native_loss(x, text)
        repaired_elements.append(repair_discarded_exp_branches(y))
        return y

    adapter.loss = loss
    status('running', device=0, steps=500)
    result = pgd(adapter, load_audio(row['audio'], 'cuda:0'), row, config, out / 'completed_attempt')
    result['repair_provenance'] = {
        'original_failed_step': 136, 'diagnostic_repeat_failed_step': 136,
        'final_attempt_steps': 500, 'attack_gradient_attempts_including_failed_reproduction': 772,
        'validation_gradient_evaluations_separate': True,
        'steps_with_exp_overflow_guard': sum(n > 0 for n in repaired_elements),
        'guarded_elements_total': sum(repaired_elements),
        'source_config_unchanged_except_documented_numerical_guard': True}
    write_json(out / 'completed_attempt/result.json', result)
    archive = ROOT / 'runs/invalidated/S02/Gradient136OriginalAttempt'
    if archive.exists(): raise ValueError('Original attempt archive already exists')
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(destination), str(archive))
    shutil.move(str(out / 'completed_attempt'), str(destination))
    original['per_sample_numerical_repairs'] = {f'{case}/untargeted': result['repair_provenance'] | config['numerical_repair']}
    write_json(run / 'run.json', original)
    completion = run / 'completion.json'
    write_json(archive / 'original_run_completion.json', json.loads(completion.read_text()))
    write_json(completion, {'failures': 0, 'previous_numerical_failures': 1, 'recovered_sample': case, 'finished_at': time.time()})
    status('completed', formal_samples_in_model=len(list(run.glob('*/*/result.json'))), repair_provenance=result['repair_provenance'])
    for script in ['report_status.py', 'summarize_results.py']:
        subprocess.run(['python', str(ROOT / 'scripts' / script)], cwd=ROOT, check=True)
    summary = json.loads((ROOT / 'reports/results.json').read_text())
    completion_summary = {
        'updated_at': time.time(), 'all_formal_groups_complete': all(g['complete'] for g in summary['groups']),
        'formal_pgd_completed': sum(g['n'] for g in summary['groups'] if g['method'] == 'PGD'),
        'formal_query_completed': sum(g['n'] for g in summary['groups'] if g['method'] == 'RandomBlock'),
        'canonical_transfer_decodes': sum(g['n'] for g in summary['transfer']),
        'excluded_branch': 'A11: fixed ASR task qualification failed',
        'numerical_repair': (destination / 'result.json').relative_to(ROOT).as_posix()}
    write_json(ROOT / 'reports/first_round_completion.json', completion_summary)
    final_state = ROOT / 'runs/campaigns/FinalizeCommon20/state.json'
    f = json.loads(final_state.read_text())
    proc = Path('/proc') / str(f['pid']) / 'cmdline'
    if (completion_summary['formal_pgd_completed'], completion_summary['formal_query_completed'], completion_summary['canonical_transfer_decodes']) == (440, 75, 2640) and not proc.exists():
        write_json(final_state.with_name('state-before-gradient-recovery.json'), f)
        f.update(stage='completed', missing_models=[], completed_models=f['transfer_models'], recovered_by='ZipformerRepair', updated_at=time.time())
        write_json(final_state, f)
        subprocess.run(['python', str(ROOT / 'scripts/report_status.py')], cwd=ROOT, check=True)
except Exception:
    status('failed', traceback=traceback.format_exc())
    raise
