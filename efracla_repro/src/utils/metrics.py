from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class WindowMetrics:
    acc: float
    f1: float


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    return float((y_true == y_pred).mean())


def f1_score_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    return float(2 * precision * recall / (precision + recall + 1e-12))


def compute_bwt_fwt(acc_matrix: np.ndarray) -> Tuple[float, float]:
    """Compute Backward Transfer (BWT) and Forward Transfer (FWT).

    acc_matrix shape: [T, T]
      - row t: after training on window t (inclusive)
      - col k: evaluated on window k

    BWT = mean_{k < t} (acc_{t,k} - acc_{k,k})
    FWT = mean_{t > k} (acc_{k,t} - b_t)

    Here we use a simple definition with b_t as the random guess baseline (0.5).
    This is sufficient for reviewer-facing demo; you can replace with your paper's exact definition.
    """
    T = acc_matrix.shape[0]
    # BWT
    diffs = []
    for t in range(1, T):
        for k in range(0, t):
            diffs.append(acc_matrix[t, k] - acc_matrix[k, k])
    bwt = float(np.mean(diffs)) if diffs else 0.0

    # FWT (relative to 0.5 baseline)
    fwt_diffs = []
    b = 0.5
    for k in range(0, T - 1):
        for t in range(k + 1, T):
            fwt_diffs.append(acc_matrix[k, t] - b)
    fwt = float(np.mean(fwt_diffs)) if fwt_diffs else 0.0
    return bwt, fwt
