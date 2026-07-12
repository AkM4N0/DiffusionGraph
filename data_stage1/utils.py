"""Shared helpers for stage-1 propagation subgraph extraction."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

EdgeKind = str  # RT, RE, MT

KIND_TO_ID: Dict[str, int] = {"RT": 0, "RE": 1, "MT": 2}
ID_TO_KIND: Dict[int, str] = {v: k for k, v in KIND_TO_ID.items()}


@dataclass(frozen=True)
class Event:
    src: int
    dst: int
    ts: int
    kind: EdgeKind


@dataclass(frozen=True)
class PropagationEdge:
    """Directed propagation edge: parent -> child at timestamp."""

    parent: int
    child: int
    ts: int
    kind: EdgeKind = "RT"


def load_activity(
    path: Path,
    kinds: Optional[Set[str]] = None,
) -> List[Event]:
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


def build_propagation_edges(events: Sequence[Event]) -> List[PropagationEdge]:
    """
    SNAP Higgs RT semantics: src retweets dst -> propagation edge dst -> src.
    Only the first RT per user enters the propagation tree.
    """
    first_rt_seen: Set[int] = set()
    prop_edges: List[PropagationEdge] = []
    for e in events:
        if e.kind != "RT":
            continue
        if e.src in first_rt_seen:
            continue
        first_rt_seen.add(e.src)
        prop_edges.append(PropagationEdge(parent=e.dst, child=e.src, ts=e.ts, kind="RT"))
    return prop_edges


def remap_nodes(
    node_ids: Sequence[int],
) -> Tuple[Dict[int, int], List[int]]:
    """Map global user ids to contiguous local indices [0..N-1]."""
    unique = list(dict.fromkeys(node_ids))
    global_to_local = {gid: i for i, gid in enumerate(unique)}
    return global_to_local, unique


def encode_edge_attr(kinds: Sequence[str]) -> "torch.Tensor":
    import torch

    ids = [KIND_TO_ID.get(k, len(KIND_TO_ID)) for k in kinds]
    return torch.tensor(ids, dtype=torch.long)


def split_indices(
    n: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[int]]:
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_root() -> Path:
    """Project root: parent of stage1/."""
    return Path(__file__).resolve().parent.parent
