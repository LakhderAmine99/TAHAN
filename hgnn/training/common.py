import copy
import time
from typing import Optional

import numpy as np
import torch


def count_parameters(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


class BestCheckpoint:
    def __init__(self, patience: Optional[int]):
        self.patience = patience
        self.best_score = -float('inf')
        self.best_epoch = 0
        self.state = None
        self.bad = 0

    def update(self, score: float, epoch: int, model: torch.nn.Module) -> bool:
        if score > self.best_score:
            self.best_score, self.best_epoch, self.bad = score, epoch, 0
            self.state = copy.deepcopy({k: v.detach().cpu() for k, v in
                                        model.state_dict().items()})
            return False
        self.bad += 1
        return self.patience is not None and self.bad >= self.patience


class EpochTimer:
    def __init__(self):
        self.times = []
        self._t = None

    def start(self):
        self._t = time.perf_counter()

    def stop(self):
        self.times.append(time.perf_counter() - self._t)

    @property
    def mean(self) -> Optional[float]:
        t = self.times[1:] if len(self.times) > 1 else self.times
        return float(np.mean(t)) if t else None
