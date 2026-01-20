from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class ReplayBuffer:
    capacity: int
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.x: List[np.ndarray] = []
        self.y: List[np.ndarray] = []
        self.role: List[np.ndarray] = []

    def add(self, x: np.ndarray, y: np.ndarray, role: np.ndarray, importance: np.ndarray | None = None) -> None:
        n = x.shape[0]
        if importance is None:
            importance = np.ones((n,), dtype=np.float32)
        # sample top-k by importance
        k = min(self.capacity, n)
        idx = np.argsort(-importance)[:k]
        self.x.append(x[idx].astype(np.float32))
        self.y.append(y[idx].astype(np.int64))
        self.role.append(role[idx].astype(np.int64))
        # trim
        self._trim()

    def _trim(self) -> None:
        # flatten and keep most recent up to capacity
        if not self.x:
            return
        x = np.concatenate(self.x, axis=0)
        y = np.concatenate(self.y, axis=0)
        r = np.concatenate(self.role, axis=0)
        if x.shape[0] > self.capacity:
            keep = np.arange(x.shape[0] - self.capacity, x.shape[0])
            x, y, r = x[keep], y[keep], r[keep]
        self.x, self.y, self.role = [x], [y], [r]

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.x:
            raise RuntimeError("ReplayBuffer is empty")
        x = self.x[0]
        y = self.y[0]
        r = self.role[0]
        n = x.shape[0]
        idx = self.rng.integers(0, n, size=(min(batch_size, n),))
        return x[idx], y[idx], r[idx]

    def __len__(self) -> int:
        return 0 if not self.x else int(self.x[0].shape[0])
