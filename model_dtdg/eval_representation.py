#!/usr/bin/env python3
"""
Representation-quality probes on frozen DTDG encodings.

Freezes the trained encoder (+ optional prop head features) and trains shallow
probes for:
  1) Path-edge link prediction (next-window temporally-feasible RT edges)
  2) Node classification (depth bucket, frontier on DAG roles)
  3) Path-DAG reconstruction (is parent->child a path edge?)

Use memory `h` for role probes (no depth/frontier leakage from PropagationHead).
Use `e_prop` optionally for path-edge probe comparison.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from model_dtdg.dataset_higgs_dtdg import HiggsDTDGDataset
from model_dtdg.losses import path_edges
from model_dtdg.model import DTDGFrameworkModel
from model_dtdg.window_encoder import _to_device


@dataclass
class PathEdgeExample:
    z_pair: torch.Tensor  # concat(z_parent, z_child)
    label: int  # 1 = path edge


@dataclass
class NodeExample:
    z: torch.Tensor
    depth_bucket: int
    is_frontier: int


@dataclass
class EdgeExample:
    z_pair: torch.Tensor  # concat(zu, zv)
    label: int  # 1 = path DAG edge parent->child


class LinearProbe(nn.Module):
    def __init__(self, dim: int, n_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)


class PairLinearProbe(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(dim * 2, 1)

    def forward(self, z_pair: torch.Tensor) -> torch.Tensor:
        return self.fc(z_pair).squeeze(-1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Frozen representation probes (path DAG)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--skip-days", type=str, default="2012-07-04")
    p.add_argument("--val-days", type=str, default="2012-07-06,2012-07-07")
    p.add_argument("--max-seqs", type=int, default=7)
    p.add_argument("--max-nodes", type=int, default=1024)
    p.add_argument("--delta-t-hours", type=float, default=6.0)
    p.add_argument("--node-cap-mode", choices=["propagation", "chronological"], default="propagation")
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "processed" / "dtdg_cache",
    )
    p.add_argument(
        "--activity",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "higgs-twitter" / "higgs-activity_time.txt",
    )
    p.add_argument("--feat", choices=["h", "e_prop", "e_bg"], default="h", help="frozen feature source")
    p.add_argument("--probe-epochs", type=int, default=30)
    p.add_argument("--probe-lr", type=float, default=1e-2)
    p.add_argument("--max-depth-bucket", type=int, default=3, help="depth>=K collapsed into bucket K")
    p.add_argument("--neg-ratio", type=float, default=1.0, help="negatives per positive path edge")
    p.add_argument("--max-pos-per-window", type=int, default=256)
    p.add_argument("--max-neg-per-pos", type=int, default=5, help="DAG-recon negatives per positive")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _split_indices(ds: HiggsDTDGDataset, val_days: Sequence[str]) -> Tuple[List[int], List[int]]:
    val_set = set(val_days)
    train_idx, val_idx = [], []
    for i, (seq_id, _) in enumerate(ds._seq_defs):
        day = seq_id.replace("higgs_", "")
        (val_idx if day in val_set else train_idx).append(i)
    return train_idx, val_idx


def _infer_dims_from_state(state: dict) -> tuple[int, int, int]:
    mem_dim = 64
    if "encoder.gru.weight_hh" in state:
        mem_dim = int(state["encoder.gru.weight_hh"].shape[0] // 3)
    head_dim = mem_dim
    for k, v in state.items():
        if k.endswith("prop_head.mlp.3.weight"):
            head_dim = int(v.shape[0])
            break
    return mem_dim, head_dim, 32


def _load_model(ckpt_path: Path, device: torch.device) -> DTDGFrameworkModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    args = dict(ckpt.get("args") or {})

    if "mem_dim" not in args:
        prop_path = args.get("prop_ckpt")
        if prop_path and Path(prop_path).exists():
            prop = torch.load(prop_path, map_location="cpu", weights_only=False)
            args = {**(prop.get("args") or {}), **args}
    mem_dim, head_dim, ham_dim = _infer_dims_from_state(state)
    model = DTDGFrameworkModel(
        mem_dim=int(args.get("mem_dim", mem_dim)),
        head_dim=int(args.get("head_dim", head_dim)),
        ham_dim=int(args.get("ham_dim", ham_dim)),
        dropout=float(args.get("dropout", 0.1)),
        use_struct_prior=bool(args.get("struct_prior", False)),
        init_tau_sec=float(args.get("prior_tau_hours", 6.0)) * 3600.0,
    ).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"load warn: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _depth_bucket(depth: int, max_bucket: int) -> int:
    return min(int(depth), max_bucket)


def _sample_neg_pairs(
    n_pos: int,
    active: List[int],
    forbidden: set[Tuple[int, int]],
    neg_ratio: float,
) -> List[Tuple[int, int]]:
    if n_pos <= 0 or len(active) < 2:
        return []
    n_neg = max(int(round(n_pos * float(neg_ratio))), 1)
    out: List[Tuple[int, int]] = []
    tries = 0
    while len(out) < n_neg and tries < n_neg * 40:
        tries += 1
        u = int(active[torch.randint(0, len(active), (1,)).item()])
        v = int(active[torch.randint(0, len(active), (1,)).item()])
        if u == v or (u, v) in forbidden:
            continue
        forbidden.add((u, v))
        out.append((u, v))
    return out


@torch.no_grad()
def collect_examples(
    model: DTDGFrameworkModel,
    ds: HiggsDTDGDataset,
    indices: List[int],
    device: torch.device,
    feat: str,
    max_depth_bucket: int,
    neg_ratio: float,
    max_pos: int,
    max_neg_per_pos: int,
) -> Tuple[List[PathEdgeExample], List[NodeExample], List[EdgeExample]]:
    path_out: List[PathEdgeExample] = []
    nodes_out: List[NodeExample] = []
    edges_out: List[EdgeExample] = []

    for idx in indices:
        seq = ds[idx]
        state = model.encoder.init_state(seq.num_nodes, device=device)
        cum_src = torch.empty(0, dtype=torch.long, device=device)
        cum_dst = torch.empty(0, dtype=torch.long, device=device)

        for i in range(len(seq.windows) - 1):
            w = seq.windows[i]
            w_next = seq.windows[i + 1]
            cum_src, cum_dst = model.append_cum_edges(cum_src, cum_dst, w, device)
            state, enc = model.encode_window(state, w, cum_src, cum_dst, device)
            if feat == "h":
                z_all = enc.h
            elif feat == "e_bg":
                z_all = enc.e_bg
            else:
                z_all = enc.e_prop

            # --- node classification on currently infected nodes ---
            infected_idx = (enc.is_infected > 0).nonzero(as_tuple=False).squeeze(-1)
            for node in infected_idx.tolist():
                node = int(node)
                nodes_out.append(
                    NodeExample(
                        z=z_all[node].detach().cpu(),
                        depth_bucket=_depth_bucket(int(enc.depth[node].item()), max_depth_bucket),
                        is_frontier=int(enc.is_frontier[node].item() > 0),
                    )
                )

            # --- path-DAG reconstruction from parents_multi at end of window t ---
            parents_multi = getattr(w, "parents_multi", None) or {}
            pos_pairs = [(int(p), int(c)) for c, pars in parents_multi.items() for p in pars]
            infected = infected_idx.tolist()
            for par, child in pos_pairs:
                if child >= z_all.size(0) or par >= z_all.size(0):
                    continue
                edges_out.append(
                    EdgeExample(
                        z_pair=torch.cat([z_all[par], z_all[child]], dim=0).detach().cpu(),
                        label=1,
                    )
                )
                if infected and max_neg_per_pos > 0:
                    for _ in range(max_neg_per_pos):
                        neg = int(infected[torch.randint(0, len(infected), (1,)).item()])
                        if neg == par or neg == child:
                            continue
                        edges_out.append(
                            EdgeExample(
                                z_pair=torch.cat([z_all[neg], z_all[child]], dim=0).detach().cpu(),
                                label=0,
                            )
                        )

            # --- next-window path-edge LP examples ---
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

            forbidden = {(int(u), int(v)) for u, v in zip(pos_p.tolist(), pos_c.tolist())}
            active = w_t.cum_node_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
            neg_pairs = _sample_neg_pairs(n_pos, active, forbidden, neg_ratio)

            for u, v in zip(pos_p.tolist(), pos_c.tolist()):
                path_out.append(
                    PathEdgeExample(
                        z_pair=torch.cat([z_all[int(u)], z_all[int(v)]], dim=0).detach().cpu(),
                        label=1,
                    )
                )
            for u, v in neg_pairs:
                path_out.append(
                    PathEdgeExample(
                        z_pair=torch.cat([z_all[int(u)], z_all[int(v)]], dim=0).detach().cpu(),
                        label=0,
                    )
                )

    return path_out, nodes_out, edges_out


def _train_pair_probe(
    train_ex: List,
    val_ex: List,
    dim: int,
    device: torch.device,
    epochs: int,
    lr: float,
) -> Dict[str, float]:
    if not train_ex or not val_ex:
        return {"acc": 0.0, "auc_approx": 0.0, "ap": 0.0, "n_train": 0.0, "n_val": 0.0, "pos_rate": 0.0}

    probe = PairLinearProbe(dim).to(device)
    opt = optim.Adam(probe.parameters(), lr=lr)

    def _batch(examples):
        z = torch.stack([e.z_pair for e in examples], dim=0).to(device)
        y = torch.tensor([e.label for e in examples], device=device, dtype=torch.float32)
        return z, y

    def _eval(examples) -> Dict[str, float]:
        probe.eval()
        z, y = _batch(examples)
        with torch.no_grad():
            logits = probe(z)
            pred = (logits > 0).float()
            acc = float((pred == y).float().mean())
            pos = logits[y > 0.5]
            neg = logits[y < 0.5]
            if pos.numel() == 0 or neg.numel() == 0:
                auc = 0.5
                ap = 0.0
            else:
                n = min(4000, pos.numel() * neg.numel())
                pi = pos[torch.randint(0, pos.numel(), (n,), device=device)]
                ni = neg[torch.randint(0, neg.numel(), (n,), device=device)]
                auc = float((pi > ni).float().mean() + 0.5 * (pi == ni).float().mean())
                order = torch.argsort(logits, descending=True)
                yy = y[order]
                tp = torch.cumsum(yy, dim=0)
                prec = tp / torch.arange(1, yy.numel() + 1, device=device).float()
                ap = float((prec * yy).sum() / max(float(yy.sum()), 1.0))
            return {
                "acc": acc,
                "auc_approx": auc,
                "ap": ap,
                "n_val": float(len(examples)),
                "pos_rate": float(y.mean()),
            }

    best = {"acc": 0.0, "auc_approx": 0.0, "ap": 0.0}
    for _ in range(epochs):
        probe.train()
        order = torch.randperm(len(train_ex)).tolist()
        bs = 512
        for s in range(0, len(order), bs):
            chunk = [train_ex[i] for i in order[s : s + bs]]
            z, y = _batch(chunk)
            loss = F.binary_cross_entropy_with_logits(probe(z), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        cur = _eval(val_ex)
        if cur["auc_approx"] >= best.get("auc_approx", 0.0):
            best = {**cur, "n_train": float(len(train_ex))}
    return best


def _train_node_probes(
    train_ex: List[NodeExample],
    val_ex: List[NodeExample],
    dim: int,
    n_depth: int,
    device: torch.device,
    epochs: int,
    lr: float,
) -> Dict[str, float]:
    if not train_ex or not val_ex:
        return {
            "depth_acc": 0.0,
            "frontier_acc": 0.0,
            "frontier_base": 0.0,
            "n_train": 0.0,
            "n_val": 0.0,
        }

    depth_probe = LinearProbe(dim, n_depth).to(device)
    frontier_probe = LinearProbe(dim, 2).to(device)
    opt = optim.Adam(list(depth_probe.parameters()) + list(frontier_probe.parameters()), lr=lr)

    def _batch(examples: List[NodeExample]):
        z = torch.stack([e.z for e in examples], dim=0).to(device)
        d = torch.tensor([e.depth_bucket for e in examples], device=device)
        f = torch.tensor([e.is_frontier for e in examples], device=device)
        return z, d, f

    def _eval(examples: List[NodeExample]) -> Dict[str, float]:
        depth_probe.eval()
        frontier_probe.eval()
        z, d, f = _batch(examples)
        with torch.no_grad():
            d_acc = float((depth_probe(z).argmax(-1) == d).float().mean())
            f_pred = frontier_probe(z).argmax(-1)
            f_acc = float((f_pred == f).float().mean())
            f_base = float(max(f.float().mean(), 1.0 - f.float().mean()))
        return {"depth_acc": d_acc, "frontier_acc": f_acc, "frontier_base": f_base, "n_val": float(len(examples))}

    best = {"depth_acc": 0.0, "frontier_acc": 0.0, "frontier_base": 0.0}
    for _ in range(epochs):
        depth_probe.train()
        frontier_probe.train()
        order = torch.randperm(len(train_ex)).tolist()
        bs = 256
        for s in range(0, len(order), bs):
            chunk = [train_ex[i] for i in order[s : s + bs]]
            z, d, f = _batch(chunk)
            loss = F.cross_entropy(depth_probe(z), d) + F.cross_entropy(frontier_probe(z), f)
            opt.zero_grad()
            loss.backward()
            opt.step()
        cur = _eval(val_ex)
        score = cur["depth_acc"] + cur["frontier_acc"]
        if score >= best["depth_acc"] + best["frontier_acc"]:
            best = {**cur, "n_train": float(len(train_ex))}
    return best


def _print_section(title: str, rows: Dict[str, float]) -> None:
    print(f"\n=== {title} ===")
    for k, v in rows.items():
        if k.startswith("n_"):
            print(f"  {k}: {int(v)}")
        else:
            print(f"  {k}: {v:.4f}")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip_days = [d.strip() for d in args.skip_days.split(",") if d.strip()]
    val_days = [d.strip() for d in args.val_days.split(",") if d.strip()]

    ds = HiggsDTDGDataset(
        activity_path=args.activity,
        split="daily",
        max_seqs=args.max_seqs,
        max_nodes=args.max_nodes,
        skip_days=skip_days,
        cache_dir=args.cache_dir,
        node_cap_mode=args.node_cap_mode,
        delta_t_sec=int(args.delta_t_hours * 3600),
    )
    train_idx, val_idx = _split_indices(ds, val_days)
    if not train_idx or not val_idx:
        raise SystemExit("need non-empty train/val splits")

    print(f"device={device} feat={args.feat} checkpoint={args.checkpoint}")
    print(f"train_seqs={len(train_idx)} val_seqs={len(val_idx)} val_days={val_days}")
    ds.preload(verbose=False)

    model = _load_model(args.checkpoint, device)
    seq0 = ds[train_idx[0]]
    st = model.encoder.init_state(seq0.num_nodes, device=device)
    cs = torch.empty(0, dtype=torch.long, device=device)
    cd = torch.empty(0, dtype=torch.long, device=device)
    cs, cd = model.append_cum_edges(cs, cd, seq0.windows[0], device)
    _, enc0 = model.encode_window(st, seq0.windows[0], cs, cd, device)
    dim = int((enc0.h if args.feat == "h" else (enc0.e_bg if args.feat == "e_bg" else enc0.e_prop)).size(-1))
    print(f"feature dim={dim}")

    print("collecting frozen embeddings ...")
    tr_p, tr_n, tr_e = collect_examples(
        model,
        ds,
        train_idx,
        device,
        args.feat,
        args.max_depth_bucket,
        args.neg_ratio,
        args.max_pos_per_window,
        args.max_neg_per_pos,
    )
    va_p, va_n, va_e = collect_examples(
        model,
        ds,
        val_idx,
        device,
        args.feat,
        args.max_depth_bucket,
        args.neg_ratio,
        args.max_pos_per_window,
        args.max_neg_per_pos,
    )
    print(
        f"examples: path train/val={len(tr_p)}/{len(va_p)} | "
        f"node={len(tr_n)}/{len(va_n)} | dag_edge={len(tr_e)}/{len(va_e)}"
    )

    print("\ntraining probes (encoder frozen) ...")
    path_m = _train_pair_probe(tr_p, va_p, dim, device, args.probe_epochs, args.probe_lr)
    node_m = _train_node_probes(
        tr_n, va_n, dim, args.max_depth_bucket + 1, device, args.probe_epochs, args.probe_lr
    )
    edge_m = _train_pair_probe(tr_e, va_e, dim, device, args.probe_epochs, args.probe_lr)

    _print_section("1) Path-edge LP probe (pair linear on frozen z)", path_m)
    _print_section("2) Node Classification probe (linear on frozen z)", node_m)
    _print_section("3) Path-DAG Reconstruction probe (pair linear on frozen z)", edge_m)
    print(
        "\nnote: use feat=h (memory) for role probes to avoid depth/frontier leakage "
        "from PropagationHead inputs; feat=e_prop compares task-aligned embeddings."
    )


if __name__ == "__main__":
    main()
