import random
import numpy as np
import torch

from asr_attack_lab.seeding import seed_everything


def test_retry_and_shard_order_match():
    def draw(index):
        seed_everything(20261116+index)
        return (random.random(), np.random.random(), torch.rand(()).item())

    original = {i:draw(i) for i in (0,1,199)}
    assert all(len(set(stream)) == len(original) for stream in zip(*original.values()))
    assert {i:draw(i) for i in (199,0,1)} == original
