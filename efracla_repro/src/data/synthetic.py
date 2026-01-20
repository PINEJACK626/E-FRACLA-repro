from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class WindowGraph:
    x: np.ndarray  # node features [N, F]
    y: np.ndarray  # labels [N]
    role: np.ndarray  # role id per node [N]
    adj: np.ndarray  # dense adjacency [N, N] (demo only)


def generate_synthetic_dynamic_graph(
    n_nodes: int = 800,
    n_features: int = 32,
    n_windows: int = 12,
    fraud_rate: float = 0.08,
    drift_strength: float = 0.6,
    seed: int = 7,
) -> List[WindowGraph]:
    """Generate a small synthetic temporal fraud graph for reviewer demo.

    - Nodes are fixed across windows.
    - Features drift over time to mimic concept drift.
    - Fraud labels are imbalanced.
    - Roles: 0=benign, 1=initiator, 2=executor, 3=intermediary (subset of fraud).

    NOTE: Uses dense adjacency (N x N) for simplicity; this is for demo only.
    """
    rng = np.random.default_rng(seed)

    # Base features
    base = rng.normal(0, 1, size=(n_nodes, n_features)).astype(np.float32)

    # Fixed adjacency (Erdos-Renyi)
    p = min(0.02, 10 / n_nodes)
    adj = (rng.random((n_nodes, n_nodes)) < p).astype(np.float32)
    adj = np.triu(adj, 1)
    adj = adj + adj.T
    np.fill_diagonal(adj, 0.0)

    windows: List[WindowGraph] = []
    for t in range(n_windows):
        # Drift: gradually rotate the feature means
        drift_vec = rng.normal(0, 1, size=(n_features,)).astype(np.float32)
        drift_vec = drift_vec / (np.linalg.norm(drift_vec) + 1e-12)
        mean_shift = (t / max(1, n_windows - 1)) * drift_strength

        x = base + mean_shift * drift_vec[None, :] + rng.normal(0, 0.15, size=base.shape).astype(np.float32)

        # Fraud labels with drifting decision boundary
        w = rng.normal(0, 1, size=(n_features,)).astype(np.float32)
        logits = (x @ w) + rng.normal(0, 0.5, size=(n_nodes,)).astype(np.float32)
        thresh = np.quantile(logits, 1.0 - fraud_rate)
        y = (logits >= thresh).astype(np.int64)

        # Assign roles: only for fraud nodes
        role = np.zeros((n_nodes,), dtype=np.int64)
        fraud_idx = np.where(y == 1)[0]
        if len(fraud_idx) > 0:
            # split fraud nodes into 3 roles
            r = rng.integers(1, 4, size=(len(fraud_idx),), endpoint=False)
            role[fraud_idx] = r

        windows.append(WindowGraph(x=x, y=y, role=role, adj=adj))

    return windows
