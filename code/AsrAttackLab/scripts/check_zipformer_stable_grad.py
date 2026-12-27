import sys
import torch

from asr_attack_lab.io import ROOT, read_jsonl, write_json, digest
from asr_attack_lab.adapters import load_adapter
from asr_attack_lab.audio import load_audio
from asr_attack_lab.runner import spec_for, gradient_check

sys.path.insert(0, str(ROOT / 'extensions'))
from icefall_stable_grad import repair_discarded_exp_branches

a = load_adapter(spec_for('S02'), 'cuda:0')
native_loss = a.loss
counts = []


def repaired_loss(x, text):
    loss = native_loss(x, text)
    counts.append(repair_discarded_exp_branches(loss))
    return loss


row = next(r for r in read_jsonl(ROOT / 'manifests/Common20TenModels.jsonl') if r['id'] == '237-134500-0032')
clean = load_audio(row['audio'], 'cuda:0').requires_grad_(True)
native = native_loss(clean, row['text'])
g1, = torch.autograd.grad(native, clean)
fixed = repaired_loss(clean, row['text'])
g2, = torch.autograd.grad(fixed, clean)
torch.testing.assert_close(native, fixed, atol=0, rtol=0)
gradient_abs = float((g1 - g2).abs().max())
gradient_relative_l2 = float((g1 - g2).norm() / g1.norm())
assert gradient_abs < 1e-4 and gradient_relative_l2 < 1e-5
bad = torch.load(ROOT / 'runs/diagnostics/S02Gradient136/failure.pt', weights_only=True)['waveform'].to('cuda:0')
a.loss = repaired_loss
check = gradient_check(a, bad, row['text'], difference=True)
write_json(ROOT / 'reports/zipformer_gradient_repair.json', {'clean_loss_bitwise_equal': True,
           'clean_gradient_max_abs_difference': gradient_abs, 'clean_gradient_relative_l2': gradient_relative_l2,
           'failing_waveform_check': check, 'overflow_elements_by_forward': counts,
           'repair_sha256': digest(ROOT / 'extensions/icefall_stable_grad.py'),
           'scope': 'zero cotangent through an overflowed exp output only; native forward unchanged'})
print('Stable gradient validation passed', check, flush=True)
