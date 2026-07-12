from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch

from .dtdg_types import SequenceBatch, WindowBatch
from .utils import KIND_TO_ID, compute_propagation_roles, remap_ids


def _load_higgs_events(activity_path: Path) -> List[Tuple[int, int, int, str]]:
    """Read higgs-activity_time.txt (src dst ts kind) and return sorted events."""
    events: List[Tuple[int, int, int, str]] = []
    with activity_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 4:
                continue
            src, dst, ts, kind = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
            if kind not in KIND_TO_ID:
                continue
            events.append((src, dst, ts, kind))
    events.sort(key=lambda x: (x[2], x[0], x[1], x[3]))
    return events


def _day_key(ts: int) -> str:
    import datetime as dt

    return dt.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")


def _split_by_day(events: Sequence[Tuple[int, int, int, str]]) -> Dict[str, List[Tuple[int, int, int, str]]]:
    buckets: Dict[str, List[Tuple[int, int, int, str]]] = {}
    for src, dst, ts, kind in events:
        k = _day_key(ts)
        buckets.setdefault(k, []).append((src, dst, ts, kind))
    return buckets


def _propagation_skeleton_nodes(
    events: Sequence[Tuple[int, int, int, str]],
) -> Set[int]:
    """Nodes on temporally feasible RT path edges within this event list."""
    infected_time: Dict[int, int] = {}
    nodes: Set[int] = set()
    for src, dst, ts, kind in events:
        if kind != "RT":
            continue
        if dst not in infected_time:
            infected_time[dst] = ts
        if infected_time[dst] <= ts:
            nodes.add(src)
            nodes.add(dst)
            prev = infected_time.get(src)
            infected_time[src] = ts if prev is None else min(prev, ts)
    return nodes


def _filter_events_by_max_nodes(
    events: Sequence[Tuple[int, int, int, str]],
    max_nodes: int,
    node_cap_mode: str = "propagation",
) -> List[Tuple[int, int, int, str]]:
    """
    Cap distinct nodes to max_nodes, then keep only edges with both endpoints kept.

    - chronological: add nodes in time order until the budget is full.
    - propagation: reserve budget for path-subgraph RT endpoints first, then fill
      chronologically.
    """
    if max_nodes <= 0:
        return list(events)

    node_first_ts: Dict[int, int] = {}
    for src, dst, ts, kind in events:
        for node in (src, dst):
            if node not in node_first_ts:
                node_first_ts[node] = ts

    allowed: Set[int] = set()
    if node_cap_mode == "propagation":
        skel_nodes = _propagation_skeleton_nodes(events)
        for node in sorted(skel_nodes, key=lambda n: node_first_ts.get(n, 0)):
            if len(allowed) >= max_nodes:
                break
            allowed.add(node)

    filtered: List[Tuple[int, int, int, str]] = []
    for src, dst, ts, kind in events:
        src_ok = src in allowed
        dst_ok = dst in allowed
        if not src_ok and len(allowed) < max_nodes:
            allowed.add(src)
            src_ok = True
        if not dst_ok and len(allowed) < max_nodes:
            allowed.add(dst)
            dst_ok = True
        if src_ok and dst_ok:
            filtered.append((src, dst, ts, kind))
    return filtered


def build_higgs_sequence(
    day_events: Sequence[Tuple[int, int, int, str]],
    seq_id: str,
    delta_t_sec: int,
    max_nodes: int = 0,
    node_cap_mode: str = "propagation",
) -> SequenceBatch:
    """
    Build a DTDG sequence in-memory with:
    - delta edges (all kinds) for window-level memory update
    - path-subgraph edges = all temporally feasible RTs (DAG, multi-parent)
    - other edges = RE / MT

    Propagation semantics (SNAP Higgs): src retweets dst => path edge dst -> src.
    An RT is temporally feasible iff upstream dst is already infected at time t
    (roots become infected when first retweeted).
    """
    if not day_events:
        raise ValueError("empty day_events")

    if max_nodes > 0:
        day_events = _filter_events_by_max_nodes(day_events, max_nodes, node_cap_mode=node_cap_mode)
        if not day_events:
            raise ValueError(f"no events left after max_nodes={max_nodes} filter")

    t_min = day_events[0][2]
    t_max = day_events[-1][2]
    n_windows = max(1, (t_max - t_min + delta_t_sec - 1) // delta_t_sec)

    window_events: List[List[Tuple[int, int, int, str]]] = [[] for _ in range(n_windows)]
    for src, dst, ts, kind in day_events:
        idx = min((ts - t_min) // delta_t_sec, n_windows - 1)
        window_events[idx].append((src, dst, ts, kind))

    cum_nodes: List[int] = []
    cum_set: set[int] = set()
    infected_time: Dict[int, int] = {}
    earliest_parent: Dict[int, int] = {}
    parents_multi: Dict[int, List[int]] = defaultdict(list)
    first_infect_child: Dict[int, int] = {}

    windows_global: List[dict] = []
    for w in range(n_windows):
        w_start = t_min + w * delta_t_sec
        w_end = t_min + (w + 1) * delta_t_sec

        delta_src: List[int] = []
        delta_dst: List[int] = []
        delta_kind: List[int] = []
        delta_skel_mask: List[bool] = []
        delta_other_mask: List[bool] = []

        for src, dst, ts, kind in window_events[w]:
            cum_set.add(src)
            cum_set.add(dst)
            delta_src.append(src)
            delta_dst.append(dst)
            delta_kind.append(KIND_TO_ID[kind])

            is_path = False
            if kind == "RT":
                if dst not in infected_time:
                    infected_time[dst] = ts
                if infected_time[dst] <= ts:
                    is_path = True
                    if dst not in parents_multi[src]:
                        parents_multi[src].append(dst)
                    prev_t = first_infect_child.get(src)
                    if prev_t is None or ts < prev_t:
                        first_infect_child[src] = ts
                        earliest_parent[src] = dst
                    prev_src = infected_time.get(src)
                    infected_time[src] = ts if prev_src is None else min(prev_src, ts)

            delta_skel_mask.append(is_path)
            delta_other_mask.append(not is_path)

        if len(cum_set) != len(cum_nodes):
            for src, dst, _, _ in window_events[w]:
                if src not in cum_nodes and src in cum_set:
                    cum_nodes.append(src)
                if dst not in cum_nodes and dst in cum_set:
                    cum_nodes.append(dst)

        windows_global.append(
            {
                "t_start": w_start,
                "t_end": w_end,
                "cum_nodes": list(cum_nodes),
                "delta_src": delta_src,
                "delta_dst": delta_dst,
                "delta_kind": delta_kind,
                "delta_skel_mask": delta_skel_mask,
                "delta_other_mask": delta_other_mask,
                "parent_global": dict(earliest_parent),
                "parents_multi_global": {c: list(ps) for c, ps in parents_multi.items()},
            }
        )

    g2l, global_node_ids = remap_ids(windows_global[-1]["cum_nodes"])
    N = len(global_node_ids)

    windows: List[WindowBatch] = []
    for wg in windows_global:
        cum_mask = torch.zeros(N, dtype=torch.bool)
        for gid in wg["cum_nodes"]:
            if gid in g2l:
                cum_mask[g2l[gid]] = True

        f_src: List[int] = []
        f_dst: List[int] = []
        f_kind: List[int] = []
        f_skel: List[bool] = []
        f_other: List[bool] = []
        for s, d, k, sm, om in zip(
            wg["delta_src"], wg["delta_dst"], wg["delta_kind"], wg["delta_skel_mask"], wg["delta_other_mask"]
        ):
            if s in g2l and d in g2l:
                f_src.append(g2l[s])
                f_dst.append(g2l[d])
                f_kind.append(k)
                f_skel.append(sm)
                f_other.append(om)

        parent_local: Dict[int, int] = {}
        for child_gid, par_gid in wg["parent_global"].items():
            if child_gid in g2l and par_gid in g2l:
                parent_local[g2l[child_gid]] = g2l[par_gid]

        parents_multi_local: Dict[int, List[int]] = {}
        for child_gid, pars in wg["parents_multi_global"].items():
            if child_gid not in g2l:
                continue
            local_pars = [g2l[p] for p in pars if p in g2l]
            if local_pars:
                parents_multi_local[g2l[child_gid]] = local_pars

        depth, _, _ = compute_propagation_roles(
            parent_local, N, parents_multi=parents_multi_local
        )

        windows.append(
            WindowBatch(
                t_start=int(wg["t_start"]),
                t_end=int(wg["t_end"]),
                cum_node_mask=cum_mask,
                delta_src=torch.tensor(f_src, dtype=torch.long),
                delta_dst=torch.tensor(f_dst, dtype=torch.long),
                delta_kind=torch.tensor(f_kind, dtype=torch.long),
                delta_skel_mask=torch.tensor(f_skel, dtype=torch.bool),
                delta_other_mask=torch.tensor(f_other, dtype=torch.bool),
                parent=parent_local,
                parents_multi=parents_multi_local,
                depth=depth,
                seq_id=seq_id,
            )
        )

    return SequenceBatch(seq_id=seq_id, num_nodes=N, global_node_ids=global_node_ids, windows=windows)


def _activity_fingerprint(activity_path: Path) -> str:
    st = activity_path.stat()
    payload = f"{activity_path.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


class HiggsDTDGDataset:
    """
    Build DTDG sequences from `higgs-activity_time.txt` with optional disk/memory cache.
    """

    def __init__(
        self,
        activity_path: Path,
        delta_t_sec: int = 6 * 3600,
        split: str = "daily",
        min_events_per_seq: int = 1000,
        max_seqs: int = 0,
        max_nodes: int = 0,
        max_events_per_day: int = 0,
        skip_days: Optional[Sequence[str]] = None,
        cache_dir: Optional[Path] = None,
        node_cap_mode: str = "propagation",
    ) -> None:
        self.activity_path = Path(activity_path)
        self.delta_t_sec = int(delta_t_sec)
        self.split = split
        self.min_events_per_seq = int(min_events_per_seq)
        self.max_seqs = int(max_seqs)
        self.max_nodes = int(max_nodes)
        self.max_events_per_day = int(max_events_per_day)
        self.node_cap_mode = str(node_cap_mode)
        self.skip_days: Set[str] = set(skip_days or [])
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._memory_cache: Dict[int, SequenceBatch] = {}
        self._activity_fp = _activity_fingerprint(self.activity_path)

        events = _load_higgs_events(self.activity_path)
        if split == "global":
            self._seq_defs = [("higgs_global", events)]
        else:
            buckets = _split_by_day(events)
            self._seq_defs = []
            for day, day_events in sorted(buckets.items()):
                if day in self.skip_days:
                    continue
                if len(day_events) < self.min_events_per_seq:
                    continue
                if self.max_events_per_day > 0 and len(day_events) > self.max_events_per_day:
                    continue
                self._seq_defs.append((f"higgs_{day}", day_events))

        if self.max_seqs and len(self._seq_defs) > self.max_seqs:
            self._seq_defs = self._seq_defs[: self.max_seqs]

    def __len__(self) -> int:
        return len(self._seq_defs)

    def seq_summary(self) -> List[dict]:
        rows = []
        for seq_id, day_events in self._seq_defs:
            day = seq_id.replace("higgs_", "")
            rows.append({"seq_id": seq_id, "day": day, "n_events": len(day_events)})
        return rows

    def _cache_path(self, seq_id: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        name = (
            f"{seq_id}_fp{self._activity_fp}_dt{self.delta_t_sec}"
            f"_mn{self.max_nodes}_me{self.max_events_per_day}_nc{self.node_cap_mode}_pathrt.pt"
        )
        return self.cache_dir / name

    def _build_sequence(self, idx: int) -> SequenceBatch:
        seq_id, day_events = self._seq_defs[idx]
        return build_higgs_sequence(
            day_events,
            seq_id=seq_id,
            delta_t_sec=self.delta_t_sec,
            max_nodes=self.max_nodes,
            node_cap_mode=self.node_cap_mode,
        )

    def _load_or_build(self, idx: int) -> SequenceBatch:
        if idx in self._memory_cache:
            return self._memory_cache[idx]

        cache_path = self._cache_path(self._seq_defs[idx][0])
        if cache_path is not None and cache_path.is_file():
            seq = torch.load(cache_path, weights_only=False)
            self._memory_cache[idx] = seq
            return seq

        seq = self._build_sequence(idx)
        self._memory_cache[idx] = seq
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(seq, cache_path)
        return seq

    def preload(self, verbose: bool = True) -> None:
        """Build or load all sequences once (avoids per-epoch rebuild)."""
        if verbose:
            print(f"preloading {len(self)} sequences ...")
        for idx in range(len(self)):
            seq_id = self._seq_defs[idx][0]
            if verbose:
                n_events = len(self._seq_defs[idx][1])
                print(f"  [{idx + 1}/{len(self)}] {seq_id} ({n_events:,} events) ...", flush=True)
            self._load_or_build(idx)
            if verbose:
                seq = self._memory_cache[idx]
                print(
                    f"       -> nodes={seq.num_nodes}, windows={len(seq.windows)}",
                    flush=True,
                )
        if verbose:
            manifest = {
                "activity": str(self.activity_path),
                "activity_fp": self._activity_fp,
                "delta_t_sec": self.delta_t_sec,
                "max_nodes": self.max_nodes,
                "max_events_per_day": self.max_events_per_day,
                "node_cap_mode": self.node_cap_mode,
                "skip_days": sorted(self.skip_days),
                "sequences": self.seq_summary(),
            }
            if self.cache_dir is not None:
                manifest_path = self.cache_dir / "manifest.json"
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                with manifest_path.open("w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2)

    def __getitem__(self, idx: int) -> SequenceBatch:
        return self._load_or_build(idx)
