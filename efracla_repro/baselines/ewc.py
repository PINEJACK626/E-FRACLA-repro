from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class EWCState:
    fisher: Dict[str, torch.Tensor]
    params: Dict[str, torch.Tensor]


def estimate_fisher(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> Dict[str, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    fisher = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        fisher[n] = p.grad.detach().pow(2).clone()
    return fisher


def ewc_penalty(model: nn.Module, state: EWCState, lam: float = 10.0) -> torch.Tensor:
    loss = torch.tensor(0.0, device=next(model.parameters()).device)
    for n, p in model.named_parameters():
        if n in state.fisher:
            loss = loss + (state.fisher[n] * (p - state.params[n]).pow(2)).sum()
    return lam * loss
