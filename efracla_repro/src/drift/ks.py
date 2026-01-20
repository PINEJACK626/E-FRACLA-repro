from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import ks_2samp


@dataclass
class KSDriftDetector:
    alpha: float = 0.01
    last_ref: Optional[np.ndarray] = None

    def update_ref(self, feats: np.ndarray) -> None:
        # store a small sample as reference
        if feats.ndim == 2:
            feats = feats.mean(axis=0)
        self.last_ref = feats.astype(np.float32)

    def detect(self, feats: np.ndarray) -> bool:
        if self.last_ref is None:
            self.update_ref(feats)
            return False
        if feats.ndim == 2:
            feats_vec = feats.mean(axis=0)
        else:
            feats_vec = feats
        # KS test per feature dim (demo)
        pvals = []
        for i in range(min(len(self.last_ref), len(feats_vec))):
            # compare two singletons by adding jitter samples (demo only)
            a = self.last_ref[i] + np.random.normal(0, 1e-3, size=128)
            b = feats_vec[i] + np.random.normal(0, 1e-3, size=128)
            _, p = ks_2samp(a, b)
            pvals.append(p)
        pvals = np.array(pvals)
        drift = bool((pvals < self.alpha).mean() > 0.2)
        # update ref to current
        self.update_ref(feats_vec)
        return drift
