#!/usr/bin/env python3
"""Train propagation path-edge head (BCE + negative sampling on RT path DAG)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.optim as optim

from model_dtdg.dataset_higgs_dtdg import HiggsDTDGDataset
from model_dtdg.losses import path_edge_loss, path_edge_metrics
from model_dtdg.model import DTDGFrameworkModel
from model_dtdg.window_encoder import _to_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train propagation path-edge head")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5, help="early stop on val AUC (0=off)")
    p.add_argument("--mem-dim", type=int, default=64)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--ham-dim", type=int, default=32)
    p.add_argument("--max-seqs", "--max-seq", type=int, default=7, help="0 = all eligible days")
    p.add_argument("--max-nodes", type=int, default=1024)
    p.add_argument("--delta-t-hours", type=float, default=6.0)
    p.add_argument("--max-events-per-day", type=int, default=0)
    p.add_argument(
        "--node-cap-mode",
        choices=["propagation", "chronological"],
        default="propagation",
    )
    p.add_argument("--skip-days", type=str, default="2012-07-04")
    p.add_argument("--val-days", type=str, default="2012-07-06,2012-07-07")
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "processed" / "dtdg_cache",
    )
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-preload", action="store_true")
    p.add_argument("--neg-ratio", type=float, default=1.0, help="negatives per positive path edge")
    p.add_argument("--max-pos-per-window", type=int, default=512, help="0 = no cap")
    p.add_argument(
        "--balance-mode",
        choices=["off", "resample"],
        default="resample",
        help="off=one pass; resample=equal day draws/epoch",
    )
    p.add_argument(
        "--day-draws",
        type=int,
        default=0,
        help="optimizer steps per epoch under resample (0 = 2 * num train days)",
    )
    p.add_argument(
        "--activity",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "higgs-twitter" / "higgs-activity_time.txt",
    )
    p.add_argument("--save", type=Path, default=Path("processed/prop_model.pt"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _split_indices(ds: HiggsDTDGDataset, val_days: List[str]) -> tuple[List[int], List[int]]:
    val_set = set(val_days)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for i, (seq_id, _) in enumerate(ds._seq_defs):
        day = seq_id.replace("higgs_", "")
        (val_idx if day in val_set else train_idx).append(i)
    return train_idx, val_idx


def _existing_path_edge_set(cum_src: torch.Tensor, cum_dst: torch.Tensor) -> Set[Tuple[int, int]]:
    """SNAP (src,dst)=(child,parent) -> path orientation (parent, child)."""
    if cum_src.numel() == 0:
        return set()
    return {(int(d), int(s)) for s, d in zip(cum_src.tolist(), cum_dst.tolist())}


def _run_sequence(
    model: DTDGFrameworkModel,
    seq,
    device: torch.device,
    *,
    train: bool,
    compute_loss: bool,
    neg_ratio: float,
    max_pos: int,
) -> Dict[str, object]:
    if train and compute_loss:
        model.train()
    else:
        model.eval()

    state = model.encoder.init_state(seq.num_nodes, device=device)
    cum_src = torch.empty(0, dtype=torch.long, device=device)
    cum_dst = torch.empty(0, dtype=torch.long, device=device)

    total_loss = torch.tensor(0.0, device=device)
    n_loss_steps = 0
    sum_auc = sum_ap = sum_acc = 0.0
    sum_pos = sum_neg = 0.0
    n_metric_steps = 0
    n_pos_total = n_neg_total = 0.0

    ctx = torch.enable_grad() if train and compute_loss else torch.no_grad()
    with ctx:
        for i in range(len(seq.windows) - 1):
            w = seq.windows[i]
            w_next = seq.windows[i + 1]
            cum_src, cum_dst = model.append_cum_edges(cum_src, cum_dst, w, device)
            state, enc = model.encode_window(state, w, cum_src, cum_dst, device)

            w_t = _to_device(w, device)
            w_next_t = _to_device(w_next, device)
            existing = _existing_path_edge_set(cum_src, cum_dst)

            if train and compute_loss:
                loss, lm = path_edge_loss(
                    model.parent_decoder,
                    enc.e_prop,
                    w_next_t,
                    w_t.cum_node_mask,
                    neg_ratio=neg_ratio,
                    max_pos=max_pos,
                    existing_edges=existing,
                )
                if lm["n_pos"] > 0 and lm["n_neg"] > 0:
                    total_loss = total_loss + loss
                    n_loss_steps += 1

            with torch.no_grad():
                m = path_edge_metrics(
                    model.parent_decoder,
                    enc.e_prop,
                    w_next_t,
                    w_t.cum_node_mask,
                    neg_ratio=neg_ratio,
                    max_pos=max_pos,
                    existing_edges=existing,
                )
                if m["n_pos"] > 0 and m["n_neg"] > 0:
                    sum_auc += m["auc"]
                    sum_ap += m["ap"]
                    sum_acc += m["acc"]
                    sum_pos += m["pos_score"]
                    sum_neg += m["neg_score"]
                    n_pos_total += m["n_pos"]
                    n_neg_total += m["n_neg"]
                    n_metric_steps += 1

    metrics = {
        "auc": sum_auc / max(n_metric_steps, 1),
        "ap": sum_ap / max(n_metric_steps, 1),
        "acc": sum_acc / max(n_metric_steps, 1),
        "pos_score": sum_pos / max(n_metric_steps, 1),
        "neg_score": sum_neg / max(n_metric_steps, 1),
        "n_pos": n_pos_total,
        "n_neg": n_neg_total,
        "n_steps": float(n_metric_steps),
    }
    return {"loss": total_loss, "n_loss_steps": n_loss_steps, "metrics": metrics}


def train_epoch(
    model: DTDGFrameworkModel,
    ds: HiggsDTDGDataset,
    indices: List[int],
    device: torch.device,
    optimizer,
    *,
    balance_mode: str,
    day_draws: int,
    neg_ratio: float,
    max_pos: int,
) -> Dict[str, float]:
    if balance_mode == "resample":
        n_draws = day_draws if day_draws > 0 else max(2 * len(indices), len(indices))
        order = [random.choice(indices) for _ in range(n_draws)]
    else:
        order = list(indices)
        random.shuffle(order)

    loss_sum = 0.0
    n_seq = 0
    agg = {"auc": 0.0, "ap": 0.0, "acc": 0.0, "pos_score": 0.0, "neg_score": 0.0, "n_pos": 0.0, "n_neg": 0.0}
    n_m = 0

    for idx in order:
        optimizer.zero_grad(set_to_none=True)
        out = _run_sequence(
            model,
            ds[idx],
            device,
            train=True,
            compute_loss=True,
            neg_ratio=neg_ratio,
            max_pos=max_pos,
        )
        if out["n_loss_steps"] > 0:
            seq_loss = out["loss"] / float(out["n_loss_steps"])
            seq_loss.backward()
            optimizer.step()
            loss_sum += float(seq_loss.detach())
            n_seq += 1
        m = out["metrics"]
        if m["n_steps"] > 0:
            for k in ("auc", "ap", "acc", "pos_score", "neg_score"):
                agg[k] += m[k]
            agg["n_pos"] += m["n_pos"]
            agg["n_neg"] += m["n_neg"]
            n_m += 1

    result = {"loss": loss_sum / max(n_seq, 1)}
    if n_m > 0:
        for k in ("auc", "ap", "acc", "pos_score", "neg_score"):
            result[k] = agg[k] / n_m
        result["n_pos"] = agg["n_pos"]
        result["n_neg"] = agg["n_neg"]
    else:
        result.update(
            {"auc": 0.0, "ap": 0.0, "acc": 0.0, "pos_score": 0.0, "neg_score": 0.0, "n_pos": 0.0, "n_neg": 0.0}
        )
    return result


@torch.no_grad()
def eval_epoch(
    model: DTDGFrameworkModel,
    ds: HiggsDTDGDataset,
    indices: List[int],
    device: torch.device,
    *,
    neg_ratio: float,
    max_pos: int,
) -> Dict[str, float]:
    agg = {"auc": 0.0, "ap": 0.0, "acc": 0.0, "pos_score": 0.0, "neg_score": 0.0, "n_pos": 0.0, "n_neg": 0.0}
    n_m = 0
    for idx in indices:
        out = _run_sequence(
            model,
            ds[idx],
            device,
            train=False,
            compute_loss=False,
            neg_ratio=neg_ratio,
            max_pos=max_pos,
        )
        m = out["metrics"]
        if m["n_steps"] > 0:
            for k in ("auc", "ap", "acc", "pos_score", "neg_score"):
                agg[k] += m[k]
            agg["n_pos"] += m["n_pos"]
            agg["n_neg"] += m["n_neg"]
            n_m += 1
    if n_m == 0:
        return agg
    for k in ("auc", "ap", "acc", "pos_score", "neg_score"):
        agg[k] /= n_m
    return agg


def _fmt(m: Dict[str, float]) -> str:
    return (
        f"auc={m['auc']:.3f} ap={m['ap']:.3f} acc={m['acc']:.3f} "
        f"pos={m['pos_score']:.3f} neg={m['neg_score']:.3f} "
        f"n_pos={int(m['n_pos'])} n_neg={int(m['n_neg'])}"
    )


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip_days = [d.strip() for d in args.skip_days.split(",") if d.strip()]
    val_days = [d.strip() for d in args.val_days.split(",") if d.strip()]

    ds = HiggsDTDGDataset(
        activity_path=args.activity,
        split="daily",
        max_seqs=args.max_seqs,
        max_nodes=args.max_nodes,
        max_events_per_day=args.max_events_per_day,
        skip_days=skip_days,
        cache_dir=None if args.no_cache else args.cache_dir,
        node_cap_mode=args.node_cap_mode,
        delta_t_sec=int(args.delta_t_hours * 3600),
    )
    train_idx, val_idx = _split_indices(ds, val_days) if val_days else (list(range(len(ds))), [])
    if not train_idx:
        train_idx = list(range(len(ds)))

    print(
        f"device={device} task=path_edge_lp "
        f"neg_ratio={args.neg_ratio} max_pos={args.max_pos_per_window} "
        f"balance={args.balance_mode}"
    )
    print(f"sequences={len(ds)} train={len(train_idx)} val={len(val_idx)}")
    for row in ds.seq_summary():
        print(f"  {row['seq_id']}: {row['n_events']:,} events")
    if not args.no_preload:
        ds.preload()

    model = DTDGFrameworkModel(
        mem_dim=args.mem_dim,
        head_dim=args.head_dim,
        ham_dim=args.ham_dim,
        dropout=args.dropout,
        use_struct_prior=False,
    ).to(device)
    # background head unused while training prop
    for p in model.bg_head.parameters():
        p.requires_grad_(False)
    for p in model.edge_decoder.parameters():
        p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    print(f"trainable params: {sum(p.numel() for p in params):,}")

    best_val_auc = -1.0
    best_state = None
    bad = 0

    for epoch in range(1, args.epochs + 1):
        tr = train_epoch(
            model,
            ds,
            train_idx,
            device,
            optimizer,
            balance_mode=args.balance_mode,
            day_draws=args.day_draws,
            neg_ratio=args.neg_ratio,
            max_pos=args.max_pos_per_window,
        )
        line = f"epoch {epoch:02d} | loss={tr['loss']:.4f} | train {_fmt(tr)}"
        if val_idx:
            ev = eval_epoch(
                model,
                ds,
                val_idx,
                device,
                neg_ratio=args.neg_ratio,
                max_pos=args.max_pos_per_window,
            )
            line += f" || val {_fmt(ev)}"
            if ev["auc"] > best_val_auc:
                best_val_auc = ev["auc"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
        print(line)
        if val_idx and args.patience > 0 and bad >= args.patience:
            print(f"early stop at epoch {epoch} (best val AUC={best_val_auc:.3f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"restored best checkpoint (val AUC={best_val_auc:.3f})")

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        state = best_state if best_state is not None else model.state_dict()
        torch.save(
            {
                "model": state,
                "args": vars(args),
                "best_val_auc": best_val_auc,
                "best_val_mrr": best_val_auc,  # legacy key for joint merge logs
                "task": "propagation_path",
            },
            args.save,
        )
        print(f"saved checkpoint: {args.save}")


if __name__ == "__main__":
    main()
