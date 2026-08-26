"""
Learning rate schedulers for landmark detection training.

Single-cycle linear warmup + cosine decay, stepped per batch.
"""

import math

from torch.optim.lr_scheduler import LambdaLR


def build_scheduler(
    optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01
) -> LambdaLR:
    """
    Linear warmup followed by cosine decay to min_lr_ratio * base_lr.

    Must be stepped once per optimizer step (per batch), not per epoch.

    Args:
        optimizer: Wrapped optimizer (base LR = peak LR)
        total_steps: Total number of optimizer steps for the whole run
        warmup_steps: Steps of linear warmup from 0 to peak LR
        min_lr_ratio: Final LR as a fraction of the peak LR
    """
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)
