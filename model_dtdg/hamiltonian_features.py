"""Local amplitude (A_s) + phase (Theta) features for directed topology."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LocalHamiltonianEncoder(nn.Module):
    """
    Build node-level local features from a directed edge list using
    amplitude-phase decomposition (static directed-graph view).

    For each directed edge u -> v:
      - amplitude support: both endpoints participate in topology
      - phase: Theta[u,v] = +phi, Theta[v,u] = -phi

    Per node i we aggregate 1-hop in/out phase vectors and neighbor counts.
    """

    def __init__(self, out_dim: int = 32, phi: float = math.pi / 2) -> None:
        super().__init__()
        self.phi = phi
        self.cos_p = math.cos(phi)
        self.sin_p = math.sin(phi)
        # [in_topo, out_topo, in_cos, in_sin, out_cos, out_sin]
        self.proj = nn.Sequential(
            nn.Linear(6, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, src: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
        device = src.device
        n = torch.zeros(num_nodes, dtype=torch.float32, device=device)

        in_topo = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        out_topo = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        in_cos = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        in_sin = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        out_cos = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        out_sin = torch.zeros(num_nodes, dtype=torch.float32, device=device)

        if src.numel() == 0:
            return self.proj(torch.zeros(num_nodes, 6, device=device))

        ones = torch.ones(src.size(0), dtype=torch.float32, device=device)

        in_cnt = torch.zeros(num_nodes, dtype=torch.float32, device=device)
        out_cnt = torch.zeros(num_nodes, dtype=torch.float32, device=device)

        in_cnt.index_add_(0, dst, ones)
        out_cnt.index_add_(0, src, ones)
        in_cos.index_add_(0, dst, ones * self.cos_p)
        in_sin.index_add_(0, dst, ones * self.sin_p)
        out_cos.index_add_(0, src, ones * self.cos_p)
        out_sin.index_add_(0, src, ones * self.sin_p)

        in_cnt_safe = in_cnt.clamp_min(1.0)
        out_cnt_safe = out_cnt.clamp_min(1.0)
        in_topo = torch.log1p(in_cnt)
        out_topo = torch.log1p(out_cnt)
        in_cos = in_cos / in_cnt_safe
        in_sin = in_sin / in_cnt_safe
        out_cos = out_cos / out_cnt_safe
        out_sin = out_sin / out_cnt_safe

        feat = torch.stack([in_topo, out_topo, in_cos, in_sin, out_cos, out_sin], dim=-1)
        return self.proj(feat)
