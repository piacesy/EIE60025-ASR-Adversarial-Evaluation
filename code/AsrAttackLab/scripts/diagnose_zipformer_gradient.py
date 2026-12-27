"""Repeat one interrupted attack without changing its seed or numerical backend."""
import json
import traceback

import torch

from asr_attack_lab.attack import pgd
from asr_attack_lab.audio import load_audio
from asr_attack_lab.adapters import load_adapter
from asr_attack_lab.io import ROOT, read_jsonl, write_json
from asr_attack_lab.runner import spec_for, runtime

run = ROOT / 'runs/formal/S02/5933d7dea044'
out = ROOT / 'runs/diagnostics/S02Gradient136'
config = json.loads((run / 'run.json').read_text())
rows = read_jsonl(config['manifest'])
index, row = next((i, r) for i, r in enumerate(rows) if r['id'] == '237-134500-0032')
cfg = {k: v for k, v in config.items() if k not in ('runtime', 'manifest', 'output')}
cfg.update(seed=20261116 + index, direction='untargeted')
assert cfg['code_sha256'] == runtime()['source_sha256'], 'Core implementation changed'
adapter = load_adapter(spec_for('S02'), 'cuda:0')
assert adapter.metadata() == cfg['metadata'], 'Model or device changed'
native_grad = torch.autograd.grad
calls = 0


def grad_with_evidence(outputs, inputs, *args, **kwargs):
    global calls
    calls += 1
    grads = native_grad(outputs, inputs, *args, **kwargs)
    g = grads[0]
    if not torch.isfinite(g).all() or not torch.any(g != 0):
        out.mkdir(parents=True, exist_ok=True)
        torch.save({'waveform': inputs.detach().cpu(), 'loss': outputs.detach().cpu()}, out / 'failure.pt')
        write_json(out / 'failure.json', {'step': calls, 'loss': float(outputs.detach()),
                   'nan': int(torch.isnan(g).sum()), 'inf': int(torch.isinf(g).sum()),
                   'zero': int((g == 0).sum()), 'samples': g.numel(), 'config': cfg})
    return grads


torch.autograd.grad = grad_with_evidence
write_json(out / 'status.json', {'stage': 'repeating_original_attack', 'runtime': runtime(), 'config': cfg})
try:
    result = pgd(adapter, load_audio(row['audio'], 'cuda:0'), row, cfg, out / 'repeat')
    write_json(out / 'status.json', {'stage': 'repeat_completed', 'steps': calls, 'result': str(out / 'repeat/result.json')})
except Exception:
    write_json(out / 'status.json', {'stage': 'repeat_failed', 'steps': calls, 'traceback': traceback.format_exc()})
    torch.autograd.grad = native_grad
    if (out / 'failure.pt').exists():
        x = torch.load(out / 'failure.pt', weights_only=True)['waveform'].to('cuda:0').requires_grad_(True)
        # Recompute the same failing point with the native autograd diagnostic.
        with torch.autograd.detect_anomaly():
            loss = adapter.loss(x, row['text'])
            native_grad(loss, x)
    raise
