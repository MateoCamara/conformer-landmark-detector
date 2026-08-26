"""Reproducibility helpers (picklable for Windows spawn DataLoader workers)."""

import random

import numpy as np
import torch


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WorkerInitFn:
    """Picklable worker_init_fn: seeds random/numpy/torch per DataLoader worker."""

    def __init__(self, base_seed: int):
        self.base_seed = base_seed

    def __call__(self, worker_id: int):
        seed = self.base_seed + worker_id
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
