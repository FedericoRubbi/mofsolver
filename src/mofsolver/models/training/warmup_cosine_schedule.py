# warmup_cosine_schedule.py
"""Learning rate with linear warm-up and cosine decay to a floor."""

import math

from torch.optim import Optimizer


class WarmupCosineSchedule:
    """lr(t) = peak t / w                                              for t <= w
    lr(t) = peak (rho + (1 - rho) (1 + cos(pi f)) / 2),  f = min(1, (t - w) / (T - w))   otherwise,

    with warm-up w, total steps T and floor ratio rho; `constant` keeps lr = peak after the warm-up.
    """

    def __init__(self, peak: float, warmup: int, total: int, floor_ratio: float = 0.0, constant: bool = False) -> None:
        self.peak = peak
        self.warmup = warmup
        self.total = total
        self.floor_ratio = floor_ratio
        self.constant = constant

    def __call__(self, step: int) -> float:
        if step <= self.warmup:
            return self.peak * step / max(1, self.warmup)
        if self.constant:
            return self.peak
        fraction = min(1.0, (step - self.warmup) / max(1, self.total - self.warmup))
        return self.peak * (self.floor_ratio + (1 - self.floor_ratio) * 0.5 * (1 + math.cos(math.pi * fraction)))

    def apply(self, optimizer: Optimizer, step: int) -> float:
        learning_rate = self(step)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate
