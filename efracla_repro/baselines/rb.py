from __future__ import annotations

import numpy as np


class RuleBasedThreshold:
    """Simple heuristic: predict fraud if a chosen feature exceeds a threshold.

    This is a reviewer-demo baseline only.
    """

    def __init__(self, feat_idx: int = 0, quantile: float = 0.95):
        self.feat_idx = feat_idx
        self.quantile = quantile
        self.thresh = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.thresh = float(np.quantile(X[:, self.feat_idx], self.quantile))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.thresh is None:
            raise RuntimeError("Call fit first")
        return (X[:, self.feat_idx] >= self.thresh).astype(int)
