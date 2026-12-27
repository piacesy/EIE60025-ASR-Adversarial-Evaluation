"""Handle zero cotangents through overflowed, unselected Swoosh branches.

Icefall's exported Swoosh computes log(1+exp(z)), then selects z when that
intermediate is +inf. Forward is finite, but stock ExpBackward computes 0*inf
for the discarded branch. Only this zero-cotangent case is repaired; genuine
nonfinite gradients with nonzero cotangent remain errors.
"""
import torch


def repair_discarded_exp_branches(loss):
    pending = [loss.grad_fn]
    seen = set()
    repaired = 0
    while pending:
        node = pending.pop()
        if node is None or node in seen: continue
        seen.add(node)
        pending.extend(parent for parent, _ in node.next_functions)
        if node.name() != 'ExpBackward0': continue
        overflow = torch.isposinf(node._saved_result.detach())
        if not bool(overflow.any()): continue

        def hook(grad_inputs, grad_outputs, overflow=overflow):
            mask = overflow & (grad_outputs[0] == 0)
            return (torch.where(mask, torch.zeros_like(grad_inputs[0]), grad_inputs[0]),)

        node.register_hook(hook)
        repaired += int(overflow.sum())
    return repaired
