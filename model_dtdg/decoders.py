from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ParentDecoder(nn.Module):
    """
    Propagation path-edge head: score directed parent -> child edges.

    logit(u -> v) = MLP([e_u ; e_v])
    """

    def __init__(
        self,
        emb_dim: int = 128,
        dropout: float = 0.0,
        use_struct_prior: bool = False,
        init_tau_sec: float = 6.0 * 3600.0,
    ) -> None:
        super().__init__()
        # use_struct_prior / init_tau_sec kept for checkpoint API compatibility only
        del use_struct_prior, init_tau_sec
        self.scorer = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, 1),
        )

    def score_edges(self, e_src: torch.Tensor, e_dst: torch.Tensor) -> torch.Tensor:
        x = torch.cat([e_src, e_dst], dim=-1)
        return self.scorer(x).squeeze(-1)

    def forward_all_pairs(self, e_prop: torch.Tensor) -> torch.Tensor:
        """Dense S[u,v] = score(u->v); debug only (O(N^2))."""
        N = e_prop.size(0)
        src = e_prop.unsqueeze(1).expand(N, N, -1)
        dst = e_prop.unsqueeze(0).expand(N, N, -1)
        s = self.score_edges(src.reshape(-1, src.size(-1)), dst.reshape(-1, dst.size(-1)))
        return s.view(N, N)


class EdgeScoreDecoder(nn.Module):
    """Background edge score head: score directed edges u -> v."""

    def __init__(self, emb_dim: int = 128, cond_dim: int = 0, dropout: float = 0.0) -> None:
        super().__init__()
        in_dim = emb_dim * 2 + (cond_dim if cond_dim > 0 else 0)
        self.scorer = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, 1),
        )
        self.cond_dim = cond_dim

    def score_edges(
        self,
        e_src: torch.Tensor,
        e_dst: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.cond_dim > 0:
            if cond is None:
                raise ValueError("cond must be provided when cond_dim>0")
            x = torch.cat([e_src, e_dst, cond], dim=-1)
        else:
            x = torch.cat([e_src, e_dst], dim=-1)
        return self.scorer(x).squeeze(-1)
