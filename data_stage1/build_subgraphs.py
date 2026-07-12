#!/usr/bin/env python3
"""
Stage-1: extract propagation subgraphs from a temporal activity stream.

Usage:
    python build_subgraphs.py \\
        --activity ../higgs-twitter/higgs-activity_time.txt \\
        --out ../processed \\
        --max-hops 5 \\
        --max-duration-hours 6 \\
        --max-samples 500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from propagation_graph import PropagationGraph
from save_dataset import save_manifest, save_split
from temporal_bfs import temporal_bfs
from temporal_index import TemporalIndex
from utils import load_activity, project_root, split_indices


def parse_args() -> argparse.Namespace:
    root = project_root()
    p = argparse.ArgumentParser(description="Extract propagation subgraphs (stage 1)")
    p.add_argument(
        "--activity",
        type=Path,
        default=root / "higgs-twitter" / "higgs-activity_time.txt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=root / "processed",
    )
    p.add_argument("--max-hops", type=int, default=5)
    p.add_argument("--max-duration-hours", type=float, default=6.0)
    p.add_argument("--min-nodes", type=int, default=3)
    p.add_argument("--max-samples", type=int, default=0, help="0 = no limit")
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--t-min", type=int, default=None)
    p.add_argument("--t-max", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    max_duration_sec = int(args.max_duration_hours * 3600)

    print(f"Loading {args.activity} ...")
    events = load_activity(args.activity)
    print(f"  events: {len(events):,}")

    print("Building temporal index ...")
    index = TemporalIndex.from_events(events)
    print(f"  propagation edges: {len(index.prop_by_ts):,}")

    print("Extracting subgraphs via temporal BFS ...")
    graphs: List[Dict] = []
    for i, seed in enumerate(index.iter_seeds(t_min=args.t_min, t_max=args.t_max)):
        if args.max_samples and len(graphs) >= args.max_samples:
            break
        bfs = temporal_bfs(
            index,
            seed,
            max_hops=args.max_hops,
            max_duration_sec=max_duration_sec,
            min_nodes=args.min_nodes,
        )
        if bfs is None:
            continue
        pg = PropagationGraph.from_bfs(bfs, split="train")
        graphs.append(pg.to_dict())
        if (len(graphs) % 100) == 0:
            print(f"  extracted {len(graphs)} subgraphs (scanned {i + 1} seeds)")

    print(f"Total subgraphs: {len(graphs)}")
    if not graphs:
        print("No subgraphs extracted; try lowering --min-nodes or widening time window.")
        return

    splits = split_indices(
        len(graphs),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    buckets: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}
    for split_name, idxs in splits.items():
        buckets[split_name] = [graphs[i] for i in idxs]

    written: Dict[str, List[str]] = {}
    for split_name, samples in buckets.items():
        paths = save_split(samples, args.out, split_name)
        written[split_name] = paths
        print(f"  {split_name}: {len(paths)} files -> {args.out / split_name}")

    manifest_path = save_manifest(
        args.out,
        meta={
            "activity": str(args.activity),
            "max_hops": args.max_hops,
            "max_duration_hours": args.max_duration_hours,
            "min_nodes": args.min_nodes,
            "max_samples": args.max_samples,
            "total_subgraphs": len(graphs),
            "splits": {k: len(v) for k, v in buckets.items()},
        },
        paths=written,
    )
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
