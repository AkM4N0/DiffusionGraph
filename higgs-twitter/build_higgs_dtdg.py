"""
Build DTDG snapshots from the SNAP Higgs Twitter activity stream.

Input:  higgs-activity_time.txt  (source target unix_ts RT|RE|MT)
Output: processed/ manifest + per-sequence pickle files

RT propagation semantics (SNAP): source retweets target -> information target -> source
  tree parent(child)=target for an RT edge (source, target).

Other edges: RE, MT, and non-first RT for the same user.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

Edge = Tuple[int, int]  # (u, v) directed


@dataclass
class Event:
    src: int
    dst: int
    ts: int
    kind: str  # RT, RE, MT


@dataclass
class Snapshot:
    """One discrete-time window snapshot (incremental + cumulative)."""

    seq_id: str
    window_idx: int
    t_start: int
    t_end: int
    nodes: List[int]
    delta_edges: List[Tuple[int, int, str]]  # (u, v, kind)
    delta_tree_edges: List[Edge]
    delta_other_edges: List[Edge]
    cum_edges: List[Tuple[int, int, str]]
    parent: Dict[int, int]  # child -> parent on propagation tree
    hop: Dict[int, int]
    frontier: List[int]
    infected: List[int]
    n_delta_rt: int = 0
    n_delta_re: int = 0
    n_delta_mt: int = 0


@dataclass
class DTDGSequence:
    seq_id: str
    delta_t_sec: int
    t_min: int
    t_max: int
    snapshots: List[Snapshot] = field(default_factory=list)


def load_activity(path: Path, kinds: Optional[Set[str]] = None) -> List[Event]:
    kinds = kinds or {"RT", "RE", "MT"}
    events: List[Event] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 4:
                continue
            src, dst, ts, kind = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
            if kind not in kinds:
                continue
            events.append(Event(src, dst, ts, kind))
    events.sort(key=lambda e: (e.ts, e.src, e.dst, e.kind))
    return events


def split_events_by_day(events: List[Event]) -> Dict[str, List[Event]]:
    """Optional: one sequence per UTC day (Higgs spans ~7 days)."""
    buckets: Dict[str, List[Event]] = defaultdict(list)
    for e in events:
        day = _day_key(e.ts)
        buckets[day].append(e)
    return dict(buckets)


def _day_key(ts: int) -> str:
    import datetime as dt

    return dt.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")


def build_dtdg_sequence(
    events: List[Event],
    seq_id: str,
    delta_t_sec: int,
    t_min: Optional[int] = None,
    t_max: Optional[int] = None,
) -> DTDGSequence:
    if not events:
        raise ValueError(f"No events for sequence {seq_id}")

    t_min = t_min if t_min is not None else events[0].ts
    t_max = t_max if t_max is not None else events[-1].ts
    if t_max <= t_min:
        t_max = t_min + 1

    n_windows = max(1, (t_max - t_min + delta_t_sec - 1) // delta_t_sec)
    window_events: List[List[Event]] = [[] for _ in range(n_windows)]
    for e in events:
        idx = min((e.ts - t_min) // delta_t_sec, n_windows - 1)
        window_events[idx].append(e)

    # Propagation-tree state carried across windows
    parent: Dict[int, int] = {}
    first_rt_seen: Set[int] = set()
    cum_edge_set: Set[Tuple[int, int, str]] = set()
    cum_nodes: Set[int] = set()

    snapshots: List[Snapshot] = []
    for w in range(n_windows):
        w_start = t_min + w * delta_t_sec
        w_end = t_min + (w + 1) * delta_t_sec

        delta_records: List[Tuple[int, int, str]] = []
        delta_tree: List[Edge] = []
        delta_other: List[Edge] = []
        n_rt = n_re = n_mt = 0

        for e in window_events[w]:
            delta_records.append((e.src, e.dst, e.kind))
            cum_edge_set.add((e.src, e.dst, e.kind))
            cum_nodes.add(e.src)
            cum_nodes.add(e.dst)

            if e.kind == "RT":
                n_rt += 1
                # SNAP: src retweets dst -> propagation edge dst -> src
                if e.src not in first_rt_seen:
                    first_rt_seen.add(e.src)
                    parent[e.src] = e.dst
                    delta_tree.append((e.dst, e.src))
                else:
                    delta_other.append((e.dst, e.src))
            elif e.kind == "RE":
                n_re += 1
                delta_other.append((e.src, e.dst))
            else:  # MT
                n_mt += 1
                delta_other.append((e.src, e.dst))

        hop = _compute_hop(parent)
        frontier = _compute_frontier(parent, hop)
        infected = sorted(cum_nodes)

        snapshots.append(
            Snapshot(
                seq_id=seq_id,
                window_idx=w + 1,
                t_start=w_start,
                t_end=w_end,
                nodes=sorted(cum_nodes),
                delta_edges=delta_records,
                delta_tree_edges=sorted(set(delta_tree)),
                delta_other_edges=sorted(set(delta_other)),
                cum_edges=sorted(cum_edge_set),
                parent=dict(parent),
                hop=hop,
                frontier=frontier,
                infected=infected,
                n_delta_rt=n_rt,
                n_delta_re=n_re,
                n_delta_mt=n_mt,
            )
        )

    return DTDGSequence(
        seq_id=seq_id,
        delta_t_sec=delta_t_sec,
        t_min=t_min,
        t_max=t_max,
        snapshots=snapshots,
    )


def _compute_hop(parent: Dict[int, int]) -> Dict[int, int]:
    children: Dict[int, List[int]] = defaultdict(list)
    nodes = set(parent.keys()) | set(parent.values())
    for child, par in parent.items():
        children[par].append(child)

    roots = [n for n in nodes if n not in parent]
    hop: Dict[int, int] = {}
    queue: List[Tuple[int, int]] = [(r, 0) for r in roots]
    seen: Set[int] = set()
    while queue:
        node, d = queue.pop(0)
        if node in seen:
            continue
        seen.add(node)
        hop[node] = d
        for ch in children.get(node, []):
            if ch not in seen:
                queue.append((ch, d + 1))
    for n in nodes:
        hop.setdefault(n, 0)
    return hop


def _compute_frontier(parent: Dict[int, int], hop: Dict[int, int]) -> List[int]:
    children: Dict[int, Set[int]] = defaultdict(set)
    for child, par in parent.items():
        children[par].add(child)
    nodes = set(parent.keys()) | set(parent.values())
    frontier = [n for n in nodes if n not in parent or len(children.get(n, ())) > 0]
    # users who already propagated (have tree child) or are roots
    active = []
    for n in frontier:
        if len(children.get(n, ())) > 0 or n not in parent:
            active.append(n)
    return sorted(active, key=lambda x: (hop.get(x, 0), x))


def summarize_sequence(seq: DTDGSequence) -> dict:
    non_empty = [s for s in seq.snapshots if s.delta_edges]
    total_delta = sum(len(s.delta_edges) for s in seq.snapshots)
    total_tree = sum(len(s.delta_tree_edges) for s in seq.snapshots)
    total_other = sum(len(s.delta_other_edges) for s in seq.snapshots)
    return {
        "seq_id": seq.seq_id,
        "delta_t_sec": seq.delta_t_sec,
        "n_windows": len(seq.snapshots),
        "non_empty_windows": len(non_empty),
        "t_min": seq.t_min,
        "t_max": seq.t_max,
        "total_delta_edges": total_delta,
        "total_tree_edges": total_tree,
        "total_other_edges": total_other,
        "final_nodes": len(seq.snapshots[-1].nodes) if seq.snapshots else 0,
        "final_cum_edges": len(seq.snapshots[-1].cum_edges) if seq.snapshots else 0,
        "tree_fraction": round(total_tree / total_delta, 4) if total_delta else 0.0,
        "other_fraction": round(total_other / total_delta, 4) if total_delta else 0.0,
    }


def save_sequence(seq: DTDGSequence, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{seq.seq_id}.pkl"
    with out_path.open("wb") as f:
        pickle.dump(seq, f, protocol=pickle.HIGHEST_PROTOCOL)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Higgs DTDG snapshots")
    parser.add_argument(
        "--activity",
        type=Path,
        default=Path(__file__).resolve().parent / "higgs-activity_time.txt",
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "processed")
    parser.add_argument(
        "--delta-t-hours",
        type=float,
        default=6.0,
        help="DTDG window size in hours (default: 6h)",
    )
    parser.add_argument(
        "--split",
        choices=["global", "daily"],
        default="daily",
        help="global: one long sequence; daily: one sequence per UTC day",
    )
    parser.add_argument("--min-events-per-day", type=int, default=1000)
    args = parser.parse_args()

    delta_t_sec = int(args.delta_t_hours * 3600)
    print(f"Loading {args.activity} ...")
    events = load_activity(args.activity)
    print(f"Loaded {len(events):,} events")

    sequences: List[DTDGSequence] = []
    if args.split == "global":
        sequences.append(build_dtdg_sequence(events, seq_id="higgs_global", delta_t_sec=delta_t_sec))
    else:
        day_buckets = split_events_by_day(events)
        for day, day_events in sorted(day_buckets.items()):
            if len(day_events) < args.min_events_per_day:
                continue
            sequences.append(
                build_dtdg_sequence(day_events, seq_id=f"higgs_{day}", delta_t_sec=delta_t_sec)
            )

    manifest = []
    for seq in sequences:
        save_sequence(seq, args.out)
        summary = summarize_sequence(seq)
        manifest.append(summary)
        print(
            f"[{summary['seq_id']}] windows={summary['n_windows']} "
            f"non_empty={summary['non_empty_windows']} "
            f"delta={summary['total_delta_edges']} "
            f"tree={summary['total_tree_edges']} other={summary['total_other_edges']} "
            f"tree%={summary['tree_fraction']:.2%}"
        )

    manifest_path = args.out / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "activity": str(args.activity),
                "delta_t_hours": args.delta_t_hours,
                "split": args.split,
                "sequences": manifest,
            },
            f,
            indent=2,
        )
    print(f"Wrote {len(sequences)} sequences to {args.out}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
