from __future__ import annotations

import torch
import torch.nn as nn

from .hamiltonian_features import LocalHamiltonianEncoder
from .utils import time_encoding


class PropagationHead(nn.Module):
    """
    TGN-side head: propagation / cascade semantics from memory + temporal roles.

    Inputs:
      - shared node state h_i^(t)
      - depth / hop in propagation tree
      - time since last memory update
      - infected / frontier flags
    """

    def __init__(self, in_dim: int, out_dim: int = 128, time_dim: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + 1 + time_dim + 2, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        depth: torch.Tensor,
        dt_last: torch.Tensor,
        is_infected: torch.Tensor,
        is_frontier: torch.Tensor,
        max_depth: int = 1,
    ) -> torch.Tensor:
        depth_norm = (depth.float() / max(max_depth, 1)).unsqueeze(-1)
        dt_enc = time_encoding(dt_last.float(), self.time_dim)
        roles = torch.stack([is_infected.float(), is_frontier.float()], dim=-1)
        x = torch.cat([h, depth_norm, dt_enc, roles], dim=-1)
        return self.mlp(x)


class BackgroundHead(nn.Module):
    """
    Static directed-graph head: topology + direction via local A_s / Theta features.

    Inputs:
      - shared node state h_i^(t)  (temporal context from TGN)
      - cumulative directed edges for Hamiltonian local patch
      - cumulative in/out degree
    """

    def __init__(
        self,
        in_dim: int,
        ham_dim: int = 32,
        out_dim: int = 128,
        time_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ham_encoder = LocalHamiltonianEncoder(out_dim=ham_dim)
        self.time_dim = time_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + ham_dim + 2 + time_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        cum_src: torch.Tensor,
        cum_dst: torch.Tensor,
        in_deg: torch.Tensor,
        out_deg: torch.Tensor,
        dt_last: torch.Tensor,
    ) -> torch.Tensor:
        ham = self.ham_encoder(cum_src, cum_dst, num_nodes=h.size(0))
        deg = torch.stack([in_deg.float(), out_deg.float()], dim=-1)
        dt_enc = time_encoding(dt_last.float(), self.time_dim)
        x = torch.cat([h, ham, deg, dt_enc], dim=-1)
        return self.mlp(x)
