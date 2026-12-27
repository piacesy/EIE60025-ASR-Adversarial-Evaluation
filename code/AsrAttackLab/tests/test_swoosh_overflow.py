import importlib.util
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location('stable_grad', Path(__file__).resolve().parents[1] / 'extensions/icefall_stable_grad.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def swoosh(x):
    z = x - 4
    log_sum = (1 + z.exp()).log()
    return torch.where(torch.isposinf(log_sum), z, log_sum) - .08 * x - .035


def test_discarded_overflow_matches_finite_float64_derivative():
    x = torch.tensor([-200., 0., 5., 100., 200.], requires_grad=True)
    y = swoosh(x)
    assert torch.isfinite(y).all()
    assert module.repair_discarded_exp_branches(y.sum()) == 2
    g, = torch.autograd.grad(y.sum(), x)
    ref = x.detach().double().requires_grad_(True)
    expected = torch.logaddexp(torch.zeros_like(ref), ref - 4) - .08 * ref - .035
    rg, = torch.autograd.grad(expected.sum(), ref)
    torch.testing.assert_close(y.double(), expected, atol=2e-5, rtol=1e-6)
    torch.testing.assert_close(g.double(), rg, atol=1e-7, rtol=1e-6)


def test_real_overflow_is_not_silently_replaced_by_zero():
    x = torch.tensor([100.], requires_grad=True)
    y = x.exp().sum()
    module.repair_discarded_exp_branches(y)
    g, = torch.autograd.grad(y, x)
    assert torch.isposinf(g).all()
