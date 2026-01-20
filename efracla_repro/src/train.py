from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Reviewer-facing demo: keep CPU runtime predictable.
torch.set_num_threads(1)

from src.buffer.replay import ReplayBuffer
from src.drift.ks import KSDriftDetector
from src.models.efracla import EFRACLA, EFRACLAConfig
from src.utils.metrics import accuracy, f1_score_binary, compute_bwt_fwt


@dataclass
class TrainConfig:
    batch_size: int = 256
    lr: float = 1e-3
    epochs_per_window: int = 2
    buffer_capacity: int = 200
    drift_alpha: float = 0.01
    device: str = "cpu"


def _iterate_minibatches(rng: np.random.Generator, x: np.ndarray, y: np.ndarray, role: np.ndarray, batch_size: int):
    n = x.shape[0]
    idx = rng.permutation(n)
    for s in range(0, n, batch_size):
        b = idx[s:s+batch_size]
        yield x[b], y[b], role[b]


def train_efracla(windows, cfg: TrainConfig) -> Dict[str, float]:
    rng = np.random.default_rng(0)
    in_dim = windows[0].x.shape[1]
    model = EFRACLA(in_dim=in_dim, cfg=EFRACLAConfig(hidden=64, n_experts=4)).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    buffer = ReplayBuffer(capacity=cfg.buffer_capacity, seed=0)
    drift = KSDriftDetector(alpha=cfg.drift_alpha)

    T = len(windows)
    acc_mat = np.zeros((T, T), dtype=np.float32)

    for t in range(T):
        w = windows[t]
        x = w.x
        y = w.y
        r = w.role

        # drift detection (demo): if drift triggers, increase replay ratio slightly
        drift_flag = drift.detect(x)
        replay_ratio = 0.5 if drift_flag else 0.3

        # training epochs
        model.train()
        for _ in range(cfg.epochs_per_window):
            for xb, yb, rb in _iterate_minibatches(rng, x, y, r, cfg.batch_size):
                xb_t = torch.from_numpy(xb).to(cfg.device)
                yb_t = torch.from_numpy(yb).to(cfg.device)
                rb_t = torch.from_numpy(rb).to(cfg.device)

                # optional replay
                if len(buffer) > 0 and rng.random() < replay_ratio:
                    rx, ry, rr = buffer.sample(cfg.batch_size)
                    xb_t = torch.cat([xb_t, torch.from_numpy(rx).to(cfg.device)], dim=0)
                    yb_t = torch.cat([yb_t, torch.from_numpy(ry).to(cfg.device)], dim=0)
                    rb_t = torch.cat([rb_t, torch.from_numpy(rr).to(cfg.device)], dim=0)

                logits = model(xb_t, rb_t)
                loss = F.cross_entropy(logits, yb_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        # update replay buffer using simple importance = predicted uncertainty
        model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x).to(cfg.device)
            rt = torch.from_numpy(r).to(cfg.device)
            probs = torch.softmax(model(xt, rt), dim=-1)[:, 1].cpu().numpy()
            importance = np.abs(probs - 0.5).astype(np.float32)
        buffer.add(x, y, r, importance=importance)

        # evaluate on all seen windows
        for k in range(T):
            wk = windows[k]
            with torch.no_grad():
                xt = torch.from_numpy(wk.x).to(cfg.device)
                rt = torch.from_numpy(wk.role).to(cfg.device)
                probs = torch.softmax(model(xt, rt), dim=-1)[:, 1].cpu().numpy()
                pred = (probs >= 0.5).astype(int)
            acc_mat[t, k] = accuracy(wk.y, pred)

    bwt, fwt = compute_bwt_fwt(acc_mat)
    final_acc = float(acc_mat[-1, -1])
    # final f1 on last window
    wk = windows[-1]
    with torch.no_grad():
        xt = torch.from_numpy(wk.x).to(cfg.device)
        rt = torch.from_numpy(wk.role).to(cfg.device)
        probs = torch.softmax(model(xt, rt), dim=-1)[:, 1].cpu().numpy()
        pred = (probs >= 0.5).astype(int)
    final_f1 = f1_score_binary(wk.y, pred)

    return {"ACC": final_acc, "F1": final_f1, "BWT": bwt, "FWT": fwt}
