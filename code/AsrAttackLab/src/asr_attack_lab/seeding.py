"""Seed process-wide RNGs before loading a backend and at each sample boundary."""
import random


def seed_everything(seed):
    import numpy as np
    import torch

    random.seed(seed)
    # Also covers scikit-learn operations using the shared RandomState.
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
