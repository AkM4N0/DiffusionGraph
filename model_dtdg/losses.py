"""Losses for DTDG path-edge / background link prediction."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .decoders import EdgeScoreDecoder, ParentDecoder
from .dtdg_types import WindowBatch


def _recent_unique(nodes: torch.Tensor, max_k: int) -> torch.Tensor:
    """Return up to max_k unique node ids, preserving recency (last occurrences first)."""
    if max_k <= 0 or nodes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=nodes.device)
    seen: set[int] = set()
    out: list[int] = []
    for x in nodes.flip(0).tolist():
        if x in seen:
            continue
        seen.add(x)
        out.append(int(x))
        if len(out) >= max_k:
            break
    if not out:
        return torch.empty(0, dtype=torch.long, device=nodes.device)
    return torch.tensor(out, dtype=torch.long, device=nodes.device)


def merge_recent_nodes(
    accumulated: torch.Tensor,
    new_nodes: torch.Tensor,
    max_k: int,
) -> torch.Tensor:
    """Append new node ids and keep the max_k most recent unique entries."""
    if max_k <= 0:
        return new_nodes
    if accumulated.numel() == 0:
        return _recent_unique(new_nodes, max_k)
    if new_nodes.numel() == 0:
        return _recent_unique(accumulated, max_k)
    return _recent_unique(torch.cat([accumulated, new_nodes]), max_k)


def delta_skel_parents(window: WindowBatch, max_k: int | None = None) -> torch.Tensor:
    """Parent endpoints of new path/skeleton edges in this window."""
    mask = window.delta_skel_mask
    if mask.numel() == 0 or not mask.any():
        return torch.empty(0, dtype=torch.long, device=mask.device)
    parents = window.delta_dst[mask]
    if max_k is None:
        return parents
    return _recent_unique(parents, max_k)


def other_edges(next_window: WindowBatch) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (src, dst) for background/other edges in the next window."""
    mask = next_window.delta_other_mask
    if mask is None or mask.numel() == 0 or not bool(mask.any()):
        device = next_window.delta_src.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    return next_window.delta_src[mask], next_window.delta_dst[mask]


def path_edges(next_window: WindowBatch) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return (parent, child) for temporally feasible RT path edges in next window.

    SNAP: src retweets dst => path edge parent=dst, child=src.
    """
    mask = next_window.delta_skel_mask
    if mask is None or mask.numel() == 0 or not bool(mask.any()):
        device = next_window.delta_src.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    return next_window.delta_dst[mask], next_window.delta_src[mask]


def _sample_negative_edges(
    num_nodes: int,
    n_neg: int,
    forbidden: set[Tuple[int, int]],
    active_nodes: torch.Tensor,
    device: torch.device,
    max_tries: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample directed negative edges among active nodes, avoiding forbidden pairs."""
    if n_neg <= 0 or active_nodes.numel() < 2:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    active = active_nodes.tolist()
    src_list: list[int] = []
    dst_list: list[int] = []
    tries = 0
    while len(src_list) < n_neg and tries < n_neg * max_tries:
        tries += 1
        u = int(active[torch.randint(0, len(active), (1,)).item()])
        v = int(active[torch.randint(0, len(active), (1,)).item()])
        if u == v or (u, v) in forbidden:
            continue
        src_list.append(u)
        dst_list.append(v)
        forbidden.add((u, v))
    if not src_list:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    return (
        torch.tensor(src_list, dtype=torch.long, device=device),
        torch.tensor(dst_list, dtype=torch.long, device=device),
    )


def background_edge_loss(
    decoder: EdgeScoreDecoder,
    e_bg: torch.Tensor,
    next_window: WindowBatch,
    cum_node_mask: torch.Tensor,
    *,
    neg_ratio: float = 1.0,
    max_pos: int = 0,
    existing_edges: Optional[set[Tuple[int, int]]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """BCE link prediction on next-window other/background edges."""
    device = e_bg.device
    pos_src, pos_dst = other_edges(next_window)
    n_pos = int(pos_src.numel())
    if n_pos == 0:
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return zero, {"n_pos": 0.0, "n_neg": 0.0, "loss": 0.0, "pos_score": 0.0, "neg_score": 0.0}

    if max_pos > 0 and n_pos > max_pos:
        pick = torch.randperm(n_pos, device=device)[:max_pos]
        pos_src = pos_src[pick]
        pos_dst = pos_dst[pick]
        n_pos = int(pos_src.numel())

    forbidden: set[Tuple[int, int]] = set(existing_edges or [])
    for u, v in zip(pos_src.tolist(), pos_dst.tolist()):
        forbidden.add((int(u), int(v)))

    n_neg = max(int(round(n_pos * float(neg_ratio))), 1)
    active = cum_node_mask.nonzero(as_tuple=False).squeeze(-1)
    neg_src, neg_dst = _sample_negative_edges(
        num_nodes=e_bg.size(0),
        n_neg=n_neg,
        forbidden=forbidden,
        active_nodes=active,
        device=device,
    )
    n_neg = int(neg_src.numel())
    if n_neg == 0:
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return zero, {"n_pos": float(n_pos), "n_neg": 0.0, "loss": 0.0, "pos_score": 0.0, "neg_score": 0.0}

    pos_logits = decoder.score_edges(e_bg[pos_src], e_bg[pos_dst])
    neg_logits = decoder.score_edges(e_bg[neg_src], e_bg[neg_dst])
    logits = torch.cat([pos_logits, neg_logits], dim=0)
    labels = torch.cat(
        [torch.ones(n_pos, device=device), torch.zeros(n_neg, device=device)],
        dim=0,
    )
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    return loss, {
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "loss": float(loss.detach()),
        "pos_score": float(pos_logits.detach().mean()),
        "neg_score": float(neg_logits.detach().mean()),
    }


@torch.no_grad()
def background_edge_metrics(
    decoder: EdgeScoreDecoder,
    e_bg: torch.Tensor,
    next_window: WindowBatch,
    cum_node_mask: torch.Tensor,
    *,
    neg_ratio: float = 1.0,
    max_pos: int = 0,
    existing_edges: Optional[set[Tuple[int, int]]] = None,
) -> Dict[str, float]:
    """Ranking / classification metrics for background edges (no grad)."""
    device = e_bg.device
    pos_src, pos_dst = other_edges(next_window)
    n_pos = int(pos_src.numel())
    if n_pos == 0:
        return {
            "n_pos": 0.0,
            "n_neg": 0.0,
            "auc": 0.5,
            "ap": 0.0,
            "acc": 0.0,
            "pos_score": 0.0,
            "neg_score": 0.0,
        }

    if max_pos > 0 and n_pos > max_pos:
        pick = torch.randperm(n_pos, device=device)[:max_pos]
        pos_src = pos_src[pick]
        pos_dst = pos_dst[pick]
        n_pos = int(pos_src.numel())

    forbidden: set[Tuple[int, int]] = set(existing_edges or [])
    for u, v in zip(pos_src.tolist(), pos_dst.tolist()):
        forbidden.add((int(u), int(v)))

    n_neg = max(int(round(n_pos * float(neg_ratio))), 1)
    active = cum_node_mask.nonzero(as_tuple=False).squeeze(-1)
    neg_src, neg_dst = _sample_negative_edges(
        num_nodes=e_bg.size(0),
        n_neg=n_neg,
        forbidden=forbidden,
        active_nodes=active,
        device=device,
    )
    n_neg = int(neg_src.numel())
    if n_neg == 0:
        return {
            "n_pos": float(n_pos),
            "n_neg": 0.0,
            "auc": 0.5,
            "ap": 0.0,
            "acc": 0.0,
            "pos_score": 0.0,
            "neg_score": 0.0,
        }

    pos_logits = decoder.score_edges(e_bg[pos_src], e_bg[pos_dst])
    neg_logits = decoder.score_edges(e_bg[neg_src], e_bg[neg_dst])

    n_pair = min(4000, n_pos * n_neg)
    pi = pos_logits[torch.randint(0, n_pos, (n_pair,), device=device)]
    ni = neg_logits[torch.randint(0, n_neg, (n_pair,), device=device)]
    auc = float((pi > ni).float().mean() + 0.5 * (pi == ni).float().mean())

    logits = torch.cat([pos_logits, neg_logits], dim=0)
    labels = torch.cat([torch.ones(n_pos, device=device), torch.zeros(n_neg, device=device)], dim=0)
    pred = (logits > 0).float()
    acc = float((pred == labels).float().mean())

    order = torch.argsort(logits, descending=True)
    y = labels[order]
    tp = torch.cumsum(y, dim=0)
    prec = tp / torch.arange(1, y.numel() + 1, device=device).float()
    ap = float((prec * y).sum() / max(float(y.sum()), 1.0))

    return {
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "auc": auc,
        "ap": ap,
        "acc": acc,
        "pos_score": float(pos_logits.mean()),
        "neg_score": float(neg_logits.mean()),
    }


def path_edge_loss(
    decoder: ParentDecoder,
    e_prop: torch.Tensor,
    next_window: WindowBatch,
    cum_node_mask: torch.Tensor,
    *,
    neg_ratio: float = 1.0,
    max_pos: int = 0,
    existing_edges: Optional[set[Tuple[int, int]]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    BCE link prediction on next-window temporally-feasible RT path edges.

    Positives: (parent, child). Negatives: random pairs among cumulative nodes.
    """
    device = e_prop.device
    pos_parent, pos_child = path_edges(next_window)
    n_pos = int(pos_parent.numel())
    if n_pos == 0:
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return zero, {"n_pos": 0.0, "n_neg": 0.0, "loss": 0.0, "pos_score": 0.0, "neg_score": 0.0}

    if max_pos > 0 and n_pos > max_pos:
        pick = torch.randperm(n_pos, device=device)[:max_pos]
        pos_parent = pos_parent[pick]
        pos_child = pos_child[pick]
        n_pos = int(pos_parent.numel())

    forbidden: set[Tuple[int, int]] = set(existing_edges or [])
    for u, v in zip(pos_parent.tolist(), pos_child.tolist()):
        forbidden.add((int(u), int(v)))

    n_neg = max(int(round(n_pos * float(neg_ratio))), 1)
    active = cum_node_mask.nonzero(as_tuple=False).squeeze(-1)
    neg_parent, neg_child = _sample_negative_edges(
        num_nodes=e_prop.size(0),
        n_neg=n_neg,
        forbidden=forbidden,
        active_nodes=active,
        device=device,
    )
    n_neg = int(neg_parent.numel())
    if n_neg == 0:
        zero = torch.tensor(0.0, device=device, requires_grad=True)
        return zero, {"n_pos": float(n_pos), "n_neg": 0.0, "loss": 0.0, "pos_score": 0.0, "neg_score": 0.0}

    pos_logits = decoder.score_edges(e_prop[pos_parent], e_prop[pos_child])
    neg_logits = decoder.score_edges(e_prop[neg_parent], e_prop[neg_child])
    logits = torch.cat([pos_logits, neg_logits], dim=0)
    labels = torch.cat(
        [torch.ones(n_pos, device=device), torch.zeros(n_neg, device=device)],
        dim=0,
    )
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    return loss, {
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "loss": float(loss.detach()),
        "pos_score": float(pos_logits.detach().mean()),
        "neg_score": float(neg_logits.detach().mean()),
    }


@torch.no_grad()
def path_edge_metrics(
    decoder: ParentDecoder,
    e_prop: torch.Tensor,
    next_window: WindowBatch,
    cum_node_mask: torch.Tensor,
    *,
    neg_ratio: float = 1.0,
    max_pos: int = 0,
    existing_edges: Optional[set[Tuple[int, int]]] = None,
) -> Dict[str, float]:
    """Ranking / classification metrics for path edges (no grad)."""
    device = e_prop.device
    pos_parent, pos_child = path_edges(next_window)
    n_pos = int(pos_parent.numel())
    if n_pos == 0:
        return {
            "n_pos": 0.0,
            "n_neg": 0.0,
            "auc": 0.5,
            "ap": 0.0,
            "acc": 0.0,
            "pos_score": 0.0,
            "neg_score": 0.0,
        }

    if max_pos > 0 and n_pos > max_pos:
        pick = torch.randperm(n_pos, device=device)[:max_pos]
        pos_parent = pos_parent[pick]
        pos_child = pos_child[pick]
        n_pos = int(pos_parent.numel())

    forbidden: set[Tuple[int, int]] = set(existing_edges or [])
    for u, v in zip(pos_parent.tolist(), pos_child.tolist()):
        forbidden.add((int(u), int(v)))

    n_neg = max(int(round(n_pos * float(neg_ratio))), 1)
    active = cum_node_mask.nonzero(as_tuple=False).squeeze(-1)
    neg_parent, neg_child = _sample_negative_edges(
        num_nodes=e_prop.size(0),
        n_neg=n_neg,
        forbidden=forbidden,
        active_nodes=active,
        device=device,
    )
    n_neg = int(neg_parent.numel())
    if n_neg == 0:
        return {
            "n_pos": float(n_pos),
            "n_neg": 0.0,
            "auc": 0.5,
            "ap": 0.0,
            "acc": 0.0,
            "pos_score": 0.0,
            "neg_score": 0.0,
        }

    pos_logits = decoder.score_edges(e_prop[pos_parent], e_prop[pos_child])
    neg_logits = decoder.score_edges(e_prop[neg_parent], e_prop[neg_child])

    n_pair = min(4000, n_pos * n_neg)
    pi = pos_logits[torch.randint(0, n_pos, (n_pair,), device=device)]
    ni = neg_logits[torch.randint(0, n_neg, (n_pair,), device=device)]
    auc = float((pi > ni).float().mean() + 0.5 * (pi == ni).float().mean())

    logits = torch.cat([pos_logits, neg_logits], dim=0)
    labels = torch.cat([torch.ones(n_pos, device=device), torch.zeros(n_neg, device=device)], dim=0)
    pred = (logits > 0).float()
    acc = float((pred == labels).float().mean())

    order = torch.argsort(logits, descending=True)
    y = labels[order]
    tp = torch.cumsum(y, dim=0)
    prec = tp / torch.arange(1, y.numel() + 1, device=device).float()
    ap = float((prec * y).sum() / max(float(y.sum()), 1.0))

    return {
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "auc": auc,
        "ap": ap,
        "acc": acc,
        "pos_score": float(pos_logits.mean()),
        "neg_score": float(neg_logits.mean()),
    }
