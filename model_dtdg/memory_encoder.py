from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .dtdg_types import WindowBatch
from .utils import degree_from_edges, time_encoding


@dataclass
class MemoryState:
    mem: torch.Tensor  # [N, d]
    last_t: torch.Tensor  # [N] long, last update time (unix seconds), 0 means never


class WindowMemoryEncoder(nn.Module):
    """
    Window-level memory update over directed delta edges.

    - Keeps a node memory vector m_i^(t)
    - For each window, aggregates in/out messages from ΔE^(t)
    - Updates memory with GRUCell

    This module is intentionally implemented without torch-scatter to avoid
    Windows binary dependency issues; it uses index_add_.
    """

    def __init__(
        self,
        mem_dim: int = 128,
        msg_dim: int = 128,
        time_dim: int = 16,
        kind_vocab: int = 3,
        kind_emb_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.mem_dim = mem_dim
        self.msg_dim = msg_dim
        self.time_dim = time_dim

        self.kind_emb = nn.Embedding(kind_vocab, kind_emb_dim)
        self.msg_mlp = nn.Sequential(
            nn.Linear(mem_dim * 2 + kind_emb_dim + time_dim, msg_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(msg_dim, msg_dim),
        )

        self.gru = nn.GRUCell(input_size=msg_dim * 2 + time_dim, hidden_size=mem_dim)
        self.out_norm = nn.LayerNorm(mem_dim)

        self.window_time_proj = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.ReLU(),
        )

    def init_state(self, num_nodes: int, device: torch.device) -> MemoryState:
        return MemoryState(
            mem=torch.zeros(num_nodes, self.mem_dim, device=device),
            last_t=torch.zeros(num_nodes, dtype=torch.long, device=device),
        )

    def forward_window(self, state: MemoryState, window: WindowBatch) -> Tuple[MemoryState, torch.Tensor]:
        """
        Update memory state with one window's delta edges.

        Returns:
        - new_state
        - shared node representation h: [N, mem_dim]
        """
        mem, last_t = state.mem, state.last_t
        device = mem.device
        N = mem.size(0)

        t_end = torch.tensor(window.t_end, device=device, dtype=torch.long)
        dt_win = torch.tensor(window.t_end - window.t_start, device=device, dtype=torch.float32)
        win_te = self.window_time_proj(time_encoding(dt_win, self.time_dim))  # [time_dim]

        # time since last update per node (for stability across window sizes)
        dt_last = (t_end - last_t).clamp_min(0).float()  # [N]
        dt_last_enc = time_encoding(dt_last, self.time_dim)  # [N, time_dim]

        src = window.delta_src.to(device)
        dst = window.delta_dst.to(device)
        kind = window.delta_kind.to(device)

        if src.numel() == 0:
            # no update; just return current state + representation
            h = self.out_norm(mem)
            return state, h

        kind_e = self.kind_emb(kind)  # [E, kind_emb_dim]
        # approximate event time inside a window as window end (window-level)
        dt_edge = torch.zeros(src.size(0), device=device, dtype=torch.float32)
        dt_edge_enc = time_encoding(dt_edge, self.time_dim)  # [E, time_dim]

        msg_in = torch.zeros(N, self.msg_dim, device=device)
        msg_out = torch.zeros(N, self.msg_dim, device=device)

        # message along directed edges (src -> dst)
        m_s = mem[src]
        m_d = mem[dst]
        msg_feat = torch.cat([m_s, m_d, kind_e, dt_edge_enc], dim=-1)
        msg = self.msg_mlp(msg_feat)  # [E, msg_dim]

        # aggregate incoming / outgoing separately to preserve direction
        msg_in.index_add_(0, dst, msg)
        msg_out.index_add_(0, src, msg)

        # normalize by degrees (window-local)
        in_deg, out_deg = degree_from_edges(N, src, dst)
        in_deg_f = in_deg.clamp_min(1).unsqueeze(-1).float()
        out_deg_f = out_deg.clamp_min(1).unsqueeze(-1).float()
        msg_in = msg_in / in_deg_f
        msg_out = msg_out / out_deg_f

        gru_in = torch.cat([msg_in, msg_out, dt_last_enc], dim=-1)  # [N, 2*msg_dim+time_dim]
        new_mem = self.gru(gru_in, mem)
        new_mem = self.out_norm(new_mem)

        # update last_t for nodes that participated in delta edges
        touched = torch.zeros(N, dtype=torch.bool, device=device)
        touched[src] = True
        touched[dst] = True
        new_last_t = last_t.clone()
        new_last_t[touched] = t_end

        new_state = MemoryState(mem=new_mem, last_t=new_last_t)
        h = new_mem
        return new_state, h

