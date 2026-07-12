#!/usr/bin/env python3
"""Compare model vs heuristic baselines on path-edge link prediction."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from model_dtdg.baselines import (
    PATH_BASELINE_SCORERS,
    aggregate_path_metrics,
    eval_path_edge_model,
    eval_path_edge_scorer,
)
from model_dtdg.dataset_higgs_dtdg import HiggsDTDGDataset
from model_dtdg.model import DTDGFrameworkModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate path-edge baselines (AUC/AP)")
    p.add_argument("--max-seqs", "--max-seq", type=int, default=0, help="0 = all eligible days")
    p.add_argument("--max-nodes", type=int, default=1024)
    p.add_argument("--delta-t-hours", type=float, default=6.0)
    p.add_argument("--max-events-per-day", type=int, default=0)
    p.add_argument(
        "--node-cap-mode",
        choices=["propagation", "chronological"],
        default="propagation",
    )
    p.add_argument("--skip-days", type=str, default="2012-07-04")
    p.add_argument(
        "--val-days",
        type=str,
        default="2012-07-06,2012-07-07",
        help="comma-separated hold-out days",
    )
    p.add_argument("--neg-ratio", type=float, default=1.0)
    p.add_argument("--max-pos-per-window", type=int, default=512)
    p.add_argument("--recent-spreaders-k", type=int, default=64)
    p.add_argument("--checkpoint", type=Path, default=None, help="optional trained model .pt")
    p.add_argument("--mem-dim", type=int, default=64)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--ham-dim", type=int, default=32)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument(
        "--activity",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "higgs-twitter" / "higgs-activity_time.txt",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "processed" / "dtdg_cache",
    )
    return p.parse_args()


def _split_by_val_days(
    ds: HiggsDTDGDataset,
    val_days: Sequence[str],
) -> tuple[List[int], List[int]]:
    val_set = set(val_days)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for i, (seq_id, _) in enumerate(ds._seq_defs):
        day = seq_id.replace("higgs_", "")
        if day in val_set:
            val_idx.append(i)
        else:
            train_idx.append(i)
    return train_idx, val_idx


@torch.no_grad()
def _eval_baselines_path(
    ds: HiggsDTDGDataset,
    indices: List[int],
    device: torch.device,
    model: DTDGFrameworkModel,
    *,
    neg_ratio: float,
    max_pos: int,
    recent_spreaders_k: int,
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}
    for name, scorer in PATH_BASELINE_SCORERS.items():
        per_seq = [
            eval_path_edge_scorer(
                scorer,
                ds[idx],
                device,
                model,
                neg_ratio=neg_ratio,
                max_pos=max_pos,
                recent_spreaders_k=recent_spreaders_k,
            )
            for idx in indices
        ]
        results[name] = aggregate_path_metrics(per_seq)
    return results


@torch.no_grad()
def _eval_model_path(
    model: DTDGFrameworkModel,
    ds: HiggsDTDGDataset,
    indices: List[int],
    device: torch.device,
    *,
    neg_ratio: float,
    max_pos: int,
    recent_spreaders_k: int,
) -> Dict[str, float]:
    model.eval()
    per_seq = [
        eval_path_edge_model(
            model,
            ds[idx],
            device,
            neg_ratio=neg_ratio,
            max_pos=max_pos,
            recent_spreaders_k=recent_spreaders_k,
        )
        for idx in indices
    ]
    return aggregate_path_metrics(per_seq)


def _print_table(title: str, rows: Dict[str, Dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'method':<16} {'auc':>7} {'ap':>7} {'acc':>7} {'n_pos':>8}")
    print("-" * 50)
    for name, m in sorted(rows.items(), key=lambda kv: kv[1]["auc"], reverse=True):
        print(
            f"{name:<16} {m['auc']:7.3f} {m['ap']:7.3f} "
            f"{m['acc']:7.3f} {int(m['n_pos']):8d}"
        )


def main() -> None:
    args = parse_args()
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
    print(f"device: {device}  task=path_edge_lp  neg_ratio={args.neg_ratio}")
    print(f"sequences: {len(ds)}")
    for row in ds.seq_summary():
        print(f"  {row['seq_id']}: {row['n_events']:,} events")
    ds.preload(verbose=False)

    if val_days:
        train_idx, val_idx = _split_by_val_days(ds, val_days)
        splits = [("train", train_idx), ("val", val_idx)]
        print(f"split: train={len(train_idx)} seqs, val={len(val_idx)} seqs  val_days={val_days}")
    else:
        splits = [("all", list(range(len(ds))))]

    model = DTDGFrameworkModel(
        mem_dim=args.mem_dim,
        head_dim=args.head_dim,
        ham_dim=args.ham_dim,
        use_struct_prior=False,
    ).to(device)
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state_dict = ckpt.get("model", ckpt)
        ckpt_args = ckpt.get("args") or {}
        if isinstance(ckpt_args, dict):
            model = DTDGFrameworkModel(
                mem_dim=int(ckpt_args.get("mem_dim", args.mem_dim)),
                head_dim=int(ckpt_args.get("head_dim", args.head_dim)),
                ham_dim=int(ckpt_args.get("ham_dim", args.ham_dim)),
                dropout=float(ckpt_args.get("dropout", 0.1)),
                use_struct_prior=bool(ckpt_args.get("struct_prior", False)),
                init_tau_sec=float(ckpt_args.get("prior_tau_hours", 6.0)) * 3600.0,
            ).to(device)
        model.load_state_dict(state_dict, strict=False)
        print(f"loaded checkpoint: {args.checkpoint}")

    eval_kwargs = dict(
        neg_ratio=args.neg_ratio,
        max_pos=args.max_pos_per_window,
        recent_spreaders_k=args.recent_spreaders_k,
    )

    for split_name, indices in splits:
        if not indices:
            print(f"\n[{split_name}] no sequences, skip")
            continue

        rows = _eval_baselines_path(ds, indices, device, model, **eval_kwargs)
        rows["model"] = _eval_model_path(model, ds, indices, device, **eval_kwargs)
        _print_table(split_name, rows)

        baselines_only = {k: v for k, v in rows.items() if k != "model"}
        best_name, best_m = max(baselines_only.items(), key=lambda kv: kv[1]["auc"])
        model_m = rows["model"]
        delta = model_m["auc"] - best_m["auc"]
        sign = "+" if delta >= 0 else ""
        print(
            f"  best heuristic: {best_name} (auc={best_m['auc']:.3f}) | "
            f"model auc={model_m['auc']:.3f} ({sign}{delta:.3f} vs best)"
        )


if __name__ == "__main__":
    main()
