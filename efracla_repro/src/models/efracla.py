from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RoleMoE(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, n_experts: int = 4):
        super().__init__()
        self.n_experts = n_experts
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2))
            for _ in range(n_experts)
        ])
        # gating uses role one-hot (demo) + feature summary
        self.gate = nn.Sequential(nn.Linear(in_dim + n_experts, hidden), nn.ReLU(), nn.Linear(hidden, n_experts))

    def forward(self, x: torch.Tensor, role_id: torch.Tensor) -> torch.Tensor:
        # role_id: 0..3, map to one-hot for gating
        role_oh = F.one_hot(role_id.clamp(0, self.n_experts - 1), num_classes=self.n_experts).float()
        g = self.gate(torch.cat([x, role_oh], dim=-1))
        w = F.softmax(g, dim=-1)  # [B, E]
        # expert logits
        logits = torch.stack([e(x) for e in self.experts], dim=1)  # [B, E, 2]
        out = (w.unsqueeze(-1) * logits).sum(dim=1)  # [B, 2]
        return out


@dataclass
class EFRACLAConfig:
    hidden: int = 64
    n_experts: int = 4


class EFRACLA(nn.Module):
    def __init__(self, in_dim: int, cfg: EFRACLAConfig):
        super().__init__()
        self.moe = RoleMoE(in_dim=in_dim, hidden=cfg.hidden, n_experts=cfg.n_experts)

    def forward(self, x: torch.Tensor, role_id: torch.Tensor) -> torch.Tensor:
        return self.moe(x, role_id)
