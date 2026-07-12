#!/usr/bin/env python3
"""Count path / background edge labels under current dataset settings."""

from __future__ import annotations

import argparse
from pathlib import Path

from model_dtdg.dataset_higgs_dtdg import HiggsDTDGDataset
from model_dtdg.losses import other_edges, path_edges


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Count path-edge / background labels")
    p.add_argument("--max-seqs", "--max-seq", type=int, default=0)
    p.add_argument("--max-nodes", type=int, default=1024)
    p.add_argument("--delta-t-hours", type=float, default=6.0)
    p.add_argument("--max-events-per-day", type=int, default=0)
    p.add_argument("--skip-days", type=str, default="2012-07-04")
    p.add_argument(
        "--node-cap-mode",
        choices=["propagation", "chronological"],
        default="propagation",
    )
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


def count_sequence_labels(seq) -> dict:
    n_path = n_other = 0
    for i in range(len(seq.windows) - 1):
        w_next = seq.windows[i + 1]
        parents, children = path_edges(w_next)
        n_path += int(parents.numel())
        src, dst = other_edges(w_next)
        n_other += int(src.numel())
    return {"path": n_path, "other": n_other}


def main() -> None:
    args = parse_args()
    skip_days = [d.strip() for d in args.skip_days.split(",") if d.strip()]
    ds = HiggsDTDGDataset(
        activity_path=args.activity,
        split="daily",
        max_seqs=args.max_seqs,
        max_nodes=args.max_nodes,
        max_events_per_day=args.max_events_per_day,
        skip_days=skip_days,
        node_cap_mode=args.node_cap_mode,
        cache_dir=None if args.no_cache else args.cache_dir,
        delta_t_sec=int(args.delta_t_hours * 3600),
    )
    print(
        f"settings: max_nodes={args.max_nodes} node_cap={args.node_cap_mode} "
        f"max_events_per_day={args.max_events_per_day or 'none'}"
    )
    print(f"sequences: {len(ds)}\n")
    print(f"{'seq_id':<22} {'events':>8} {'nodes':>6} {'path':>6} {'other':>6}")
    print("-" * 56)
    total_path = total_other = 0
    for idx in range(len(ds)):
        seq = ds[idx]
        n_events = len(ds._seq_defs[idx][1])
        m = count_sequence_labels(seq)
        total_path += m["path"]
        total_other += m["other"]
        print(
            f"{seq.seq_id:<22} {n_events:8,d} {seq.num_nodes:6d} "
            f"{m['path']:6d} {m['other']:6d}"
        )
    print("-" * 56)
    print(f"{'TOTAL':<22} {'':>8} {'':>6} {total_path:6d} {total_other:6d}")


if __name__ == "__main__":
    main()
