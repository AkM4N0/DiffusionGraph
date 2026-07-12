from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from .dtdg_types import SequenceBatch, WindowBatch
from .utils import compute_propagation_roles, degree_from_edges


@dataclass
class WindowEncoding:
    e_prop: torch.Tensor
    e_bg: torch.Tensor
    is_infected: torch.Tensor
    is_frontier: torch.Tensor
    depth: torch.Tensor
    dt_last: torch.Tensor  # [N] seconds since last memory update
    h: torch.Tensor  # [N, mem_dim] shared temporal memory (pre-head)


def _to_device(w: WindowBatch, device: torch.device) -> WindowBatch:
    return WindowBatch(
        t_start=w.t_start,
        t_end=w.t_end,
        cum_node_mask=w.cum_node_mask.to(device),
        delta_src=w.delta_src.to(device),
        delta_dst=w.delta_dst.to(device),
        delta_kind=w.delta_kind.to(device),
        delta_skel_mask=w.delta_skel_mask.to(device),
        delta_other_mask=w.delta_other_mask.to(device),
        parent=w.parent,
        parents_multi=getattr(w, "parents_multi", {}) or {},
        depth=w.depth.to(device),
        seq_id=w.seq_id,
    )


class WindowEncoderMixin:
    """Shared per-window encoding used by inference and training."""

    def encode_window(
        self,
        state,
        window: WindowBatch,
        cum_src: torch.Tensor,
        cum_dst: torch.Tensor,
        device: torch.device,
    ) -> Tuple[object, WindowEncoding]:
        w = _to_device(window, device)
        N = w.cum_node_mask.numel()

        state, h = self.encoder.forward_window(state, w)

        t_end = torch.tensor(w.t_end, device=device, dtype=torch.long)
        dt_last = (t_end - state.last_t).clamp_min(0).float()

        depth, is_infected, is_frontier = compute_propagation_roles(
            w.parent,
            N,
            device=device,
            parents_multi=getattr(w, "parents_multi", None),
        )
        max_depth = int(depth.max().item()) if depth.numel() else 1

        cum_in_deg, cum_out_deg = degree_from_edges(N, cum_src, cum_dst)

        e_prop = self.prop_head(
            h,
            depth=depth,
            dt_last=dt_last,
            is_infected=is_infected,
            is_frontier=is_frontier,
            max_depth=max_depth,
        )
        e_bg = self.bg_head(
            h,
            cum_src=cum_src,
            cum_dst=cum_dst,
            in_deg=cum_in_deg,
            out_deg=cum_out_deg,
            dt_last=dt_last,
        )

        enc = WindowEncoding(
            e_prop=e_prop,
            e_bg=e_bg,
            is_infected=is_infected,
            is_frontier=is_frontier,
            depth=depth,
            dt_last=dt_last,
            h=h,
        )
        return state, enc

    def append_cum_edges(
        self,
        cum_src: torch.Tensor,
        cum_dst: torch.Tensor,
        window: WindowBatch,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w = _to_device(window, device)
        if w.delta_src.numel() == 0:
            return cum_src, cum_dst
        if cum_src.numel() == 0:
            return w.delta_src, w.delta_dst
        return torch.cat([cum_src, w.delta_src], dim=0), torch.cat([cum_dst, w.delta_dst], dim=0)
