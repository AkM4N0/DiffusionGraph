"""Heuristic baselines for propagation path-edge link prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch

from .decoders import ParentDecoder
from .dtdg_types import SequenceBatch
from .losses import (
    _sample_negative_edges,
    delta_skel_parents,
    path_edges,
)
from .utils import degree_from_edges
from .window_encoder import _to_device

PathEdgeScorer = Callable[["PathEdgeBatch"], torch.Tensor]


@dataclass
class PathEdgeBatch:
    """Batch of candidate directed path edges (parent -> child) to score."""

    parents: torch.Tensor  # [E]
    children: torch.Tensor  # [E]
    depth: torch.Tensor  # [N]
    in_deg: torch.Tensor  # [N]
    out_deg: torch.Tensor  # [N]
    recent_skel_parents: torch.Tensor
    dt_last: Optional[torch.Tensor] = None
    is_infected: Optional[torch.Tensor] = None


def _existing_path_edge_set(cum_src: torch.Tensor, cum_dst: torch.Tensor) -> Set[Tuple[int, int]]:
    if cum_src.numel() == 0:
        return set()
    return {(int(d), int(s)) for s, d in zip(cum_src.tolist(), cum_dst.tolist())}


def score_path_random(batch: PathEdgeBatch) -> torch.Tensor:
    g = torch.Generator(device=batch.parents.device)
    seed = int(batch.parents.numel() * 97 + (batch.parents.sum().item() if batch.parents.numel() else 0)) % (
        2**31
    )
    g.manual_seed(seed)
    return torch.rand(batch.parents.numel(), device=batch.parents.device, generator=g)


def score_path_parent_out_deg(batch: PathEdgeBatch) -> torch.Tensor:
    return batch.out_deg[batch.parents].float()


def score_path_parent_in_deg(batch: PathEdgeBatch) -> torch.Tensor:
    return batch.in_deg[batch.parents].float()


def score_path_pref_attach(batch: PathEdgeBatch) -> torch.Tensor:
    return batch.out_deg[batch.parents].float() + batch.in_deg[batch.children].float()


def score_path_recent_spreader(batch: PathEdgeBatch) -> torch.Tensor:
    scores = torch.zeros(batch.parents.numel(), device=batch.parents.device)
    if batch.recent_skel_parents.numel() == 0:
        return scores
    recent = set(int(x) for x in batch.recent_skel_parents.tolist())
    for i, p in enumerate(batch.parents.tolist()):
        if int(p) in recent:
            scores[i] = 1.0
    return scores


def score_path_depth_match(batch: PathEdgeBatch) -> torch.Tensor:
    """Prefer parent depth ≈ child_depth - 1 when child already infected; else prefer deep parents."""
    d_p = batch.depth[batch.parents].float()
    d_c = batch.depth[batch.children].float()
    child_infected = d_c > 0
    target = (d_c - 1.0).clamp_min(0.0)
    match = -torch.abs(d_p - target)
    deep = d_p
    return torch.where(child_infected, match, deep)


def score_path_recency(batch: PathEdgeBatch) -> torch.Tensor:
    """Prefer recently active parents (small dt_last)."""
    if batch.dt_last is None:
        return torch.zeros(batch.parents.numel(), device=batch.parents.device)
    dt = batch.dt_last[batch.parents].float().clamp_min(0.0)
    return -dt


def score_path_model(decoder: ParentDecoder, e_prop: torch.Tensor, batch: PathEdgeBatch) -> torch.Tensor:
    return decoder.score_edges(e_prop[batch.parents], e_prop[batch.children])


PATH_BASELINE_SCORERS: Dict[str, PathEdgeScorer] = {
    "random": score_path_random,
    "parent_out_deg": score_path_parent_out_deg,
    "parent_in_deg": score_path_parent_in_deg,
    "pref_attach": score_path_pref_attach,
    "recent_spreader": score_path_recent_spreader,
    "depth_match": score_path_depth_match,
    "recency": score_path_recency,
}


def _pair_auc_ap_acc(
    pos_scores: torch.Tensor,
    neg_scores: torch.Tensor,
) -> Dict[str, float]:
    n_pos = int(pos_scores.numel())
    n_neg = int(neg_scores.numel())
    if n_pos == 0 or n_neg == 0:
        return {
            "auc": 0.5,
            "ap": 0.0,
            "acc": 0.0,
            "n_pos": float(n_pos),
            "n_neg": float(n_neg),
            "pos_score": 0.0,
            "neg_score": 0.0,
        }

    device = pos_scores.device
    n_pair = min(4000, n_pos * n_neg)
    pi = pos_scores[torch.randint(0, n_pos, (n_pair,), device=device)]
    ni = neg_scores[torch.randint(0, n_neg, (n_pair,), device=device)]
    auc = float((pi > ni).float().mean() + 0.5 * (pi == ni).float().mean())

    logits = torch.cat([pos_scores, neg_scores], dim=0)
    labels = torch.cat([torch.ones(n_pos, device=device), torch.zeros(n_neg, device=device)], dim=0)
    pred = (logits > 0).float() if logits.dtype.is_floating_point else (logits > logits.median()).float()
    # for heuristic scores that are not logits, use median threshold among all
    if float(pos_scores.mean()) > 5 or float(neg_scores.mean()) > 5 or float(pos_scores.max()) > 10:
        thr = float(logits.median())
        pred = (logits > thr).float()
    else:
        pred = (logits > 0).float()
    acc = float((pred == labels).float().mean())

    order = torch.argsort(logits, descending=True)
    y = labels[order]
    tp = torch.cumsum(y, dim=0)
    prec = tp / torch.arange(1, y.numel() + 1, device=device).float()
    ap = float((prec * y).sum() / max(float(y.sum()), 1.0))

    return {
        "auc": auc,
        "ap": ap,
        "acc": acc,
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "pos_score": float(pos_scores.mean()),
        "neg_score": float(neg_scores.mean()),
    }


def eval_path_edge_scorer(
    scorer: PathEdgeScorer,
    seq: SequenceBatch,
    device: torch.device,
    encode_window_fn,
    *,
    neg_ratio: float = 1.0,
    max_pos: int = 512,
    recent_spreaders_k: int = 64,
) -> Dict[str, float]:
    """Evaluate a path-edge scorer on one sequence (macro over windows with labels)."""
    state = encode_window_fn.encoder.init_state(seq.num_nodes, device)
    cum_src = torch.empty(0, dtype=torch.long, device=device)
    cum_dst = torch.empty(0, dtype=torch.long, device=device)
    cum_spreaders = torch.empty(0, dtype=torch.long, device=device)

    sum_auc = sum_ap = sum_acc = 0.0
    sum_pos = sum_neg = 0.0
    n_steps = 0
    n_pos_total = n_neg_total = 0.0

    for i in range(len(seq.windows) - 1):
        w = seq.windows[i]
        w_next = seq.windows[i + 1]
        cum_src, cum_dst = encode_window_fn.append_cum_edges(cum_src, cum_dst, w, device)
        state, enc = encode_window_fn.encode_window(state, w, cum_src, cum_dst, device)

        w_t = _to_device(w, device)
        w_next_t = _to_device(w_next, device)
        pos_p, pos_c = path_edges(w_next_t)
        n_pos = int(pos_p.numel())
        if n_pos == 0:
            continue

        if max_pos > 0 and n_pos > max_pos:
            pick = torch.randperm(n_pos, device=device)[:max_pos]
            pos_p = pos_p[pick]
            pos_c = pos_c[pick]
            n_pos = int(pos_p.numel())

        skel_parents_t = delta_skel_parents(w_t)
        if recent_spreaders_k > 0:
            from .losses import merge_recent_nodes

            cum_spreaders = merge_recent_nodes(cum_spreaders, skel_parents_t, recent_spreaders_k)
            skel_parents_t = cum_spreaders

        forbidden = _existing_path_edge_set(cum_src, cum_dst)
        for u, v in zip(pos_p.tolist(), pos_c.tolist()):
            forbidden.add((int(u), int(v)))

        n_neg = max(int(round(n_pos * float(neg_ratio))), 1)
        active = w_t.cum_node_mask.nonzero(as_tuple=False).squeeze(-1)
        neg_p, neg_c = _sample_negative_edges(
            num_nodes=seq.num_nodes,
            n_neg=n_neg,
            forbidden=forbidden,
            active_nodes=active,
            device=device,
        )
        n_neg = int(neg_p.numel())
        if n_neg == 0:
            continue

        in_deg, out_deg = degree_from_edges(seq.num_nodes, cum_src, cum_dst)
        all_p = torch.cat([pos_p, neg_p], dim=0)
        all_c = torch.cat([pos_c, neg_c], dim=0)
        batch = PathEdgeBatch(
            parents=all_p,
            children=all_c,
            depth=enc.depth,
            in_deg=in_deg,
            out_deg=out_deg,
            recent_skel_parents=skel_parents_t,
            dt_last=enc.dt_last,
            is_infected=enc.is_infected,
        )
        scores = scorer(batch)
        m = _pair_auc_ap_acc(scores[:n_pos], scores[n_pos:])
        sum_auc += m["auc"]
        sum_ap += m["ap"]
        sum_acc += m["acc"]
        sum_pos += m["pos_score"]
        sum_neg += m["neg_score"]
        n_pos_total += m["n_pos"]
        n_neg_total += m["n_neg"]
        n_steps += 1

    if n_steps == 0:
        return {
            "auc": 0.5,
            "ap": 0.0,
            "acc": 0.0,
            "pos_score": 0.0,
            "neg_score": 0.0,
            "n_pos": 0.0,
            "n_neg": 0.0,
            "n_steps": 0.0,
        }
    return {
        "auc": sum_auc / n_steps,
        "ap": sum_ap / n_steps,
        "acc": sum_acc / n_steps,
        "pos_score": sum_pos / n_steps,
        "neg_score": sum_neg / n_steps,
        "n_pos": n_pos_total,
        "n_neg": n_neg_total,
        "n_steps": float(n_steps),
    }


def eval_path_edge_model(
    model,
    seq: SequenceBatch,
    device: torch.device,
    *,
    neg_ratio: float = 1.0,
    max_pos: int = 512,
    recent_spreaders_k: int = 64,
) -> Dict[str, float]:
    """Evaluate ParentDecoder as a path-edge scorer on one sequence."""
    state = model.encoder.init_state(seq.num_nodes, device)
    cum_src = torch.empty(0, dtype=torch.long, device=device)
    cum_dst = torch.empty(0, dtype=torch.long, device=device)
    cum_spreaders = torch.empty(0, dtype=torch.long, device=device)

    sum_auc = sum_ap = sum_acc = 0.0
    sum_pos = sum_neg = 0.0
    n_steps = 0
    n_pos_total = n_neg_total = 0.0

    for i in range(len(seq.windows) - 1):
        w = seq.windows[i]
        w_next = seq.windows[i + 1]
        cum_src, cum_dst = model.append_cum_edges(cum_src, cum_dst, w, device)
        state, enc = model.encode_window(state, w, cum_src, cum_dst, device)

        w_t = _to_device(w, device)
        w_next_t = _to_device(w_next, device)
        pos_p, pos_c = path_edges(w_next_t)
        n_pos = int(pos_p.numel())
        if n_pos == 0:
            continue
        if max_pos > 0 and n_pos > max_pos:
            pick = torch.randperm(n_pos, device=device)[:max_pos]
            pos_p, pos_c = pos_p[pick], pos_c[pick]
            n_pos = int(pos_p.numel())

        skel_parents_t = delta_skel_parents(w_t)
        if recent_spreaders_k > 0:
            from .losses import merge_recent_nodes

            cum_spreaders = merge_recent_nodes(cum_spreaders, skel_parents_t, recent_spreaders_k)

        forbidden = _existing_path_edge_set(cum_src, cum_dst)
        for u, v in zip(pos_p.tolist(), pos_c.tolist()):
            forbidden.add((int(u), int(v)))
        n_neg = max(int(round(n_pos * float(neg_ratio))), 1)
        active = w_t.cum_node_mask.nonzero(as_tuple=False).squeeze(-1)
        neg_p, neg_c = _sample_negative_edges(
            num_nodes=seq.num_nodes,
            n_neg=n_neg,
            forbidden=forbidden,
            active_nodes=active,
            device=device,
        )
        n_neg = int(neg_p.numel())
        if n_neg == 0:
            continue

        pos_scores = model.parent_decoder.score_edges(enc.e_prop[pos_p], enc.e_prop[pos_c])
        neg_scores = model.parent_decoder.score_edges(enc.e_prop[neg_p], enc.e_prop[neg_c])
        m = _pair_auc_ap_acc(pos_scores, neg_scores)
        sum_auc += m["auc"]
        sum_ap += m["ap"]
        sum_acc += m["acc"]
        sum_pos += m["pos_score"]
        sum_neg += m["neg_score"]
        n_pos_total += m["n_pos"]
        n_neg_total += m["n_neg"]
        n_steps += 1

    if n_steps == 0:
        return {
            "auc": 0.5,
            "ap": 0.0,
            "acc": 0.0,
            "pos_score": 0.0,
            "neg_score": 0.0,
            "n_pos": 0.0,
            "n_neg": 0.0,
            "n_steps": 0.0,
        }
    return {
        "auc": sum_auc / n_steps,
        "ap": sum_ap / n_steps,
        "acc": sum_acc / n_steps,
        "pos_score": sum_pos / n_steps,
        "neg_score": sum_neg / n_steps,
        "n_pos": n_pos_total,
        "n_neg": n_neg_total,
        "n_steps": float(n_steps),
    }


def aggregate_path_metrics(per_seq: List[Dict[str, float]]) -> Dict[str, float]:
    usable = [m for m in per_seq if m.get("n_steps", 0) > 0]
    if not usable:
        return {
            "auc": 0.5,
            "ap": 0.0,
            "acc": 0.0,
            "pos_score": 0.0,
            "neg_score": 0.0,
            "n_pos": 0.0,
            "n_neg": 0.0,
            "n_steps": 0.0,
        }
    k = float(len(usable))
    out = {
        "auc": sum(m["auc"] for m in usable) / k,
        "ap": sum(m["ap"] for m in usable) / k,
        "acc": sum(m["acc"] for m in usable) / k,
        "pos_score": sum(m["pos_score"] for m in usable) / k,
        "neg_score": sum(m["neg_score"] for m in usable) / k,
        "n_pos": sum(m["n_pos"] for m in usable),
        "n_neg": sum(m["n_neg"] for m in usable),
        "n_steps": sum(m["n_steps"] for m in usable),
    }
    return out
