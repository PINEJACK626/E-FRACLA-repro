from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.att = nn.Linear(2 * out_dim, 1, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.W(x)  # [N, D]
        N = h.size(0)
        # compute pairwise attention scores only where adj==1 (dense demo)
        # a_ij = att([h_i || h_j])
        h_i = h.unsqueeze(1).expand(N, N, -1)
        h_j = h.unsqueeze(0).expand(N, N, -1)
        a_input = torch.cat([h_i, h_j], dim=-1)
        e = self.att(a_input).squeeze(-1)
        e = F.leaky_relu(e, negative_slope=0.2)
        # mask non-edges
        mask = (adj > 0)
        e = e.masked_fill(~mask, float('-inf'))
        alpha = F.softmax(e, dim=1)
        out = torch.matmul(alpha, h)
        return out


class FraudGAT(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.gat1 = SimpleGATLayer(in_dim, hidden)
        self.lin = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.gat1(x, adj)
        h = F.elu(h)
        return self.lin(h)
