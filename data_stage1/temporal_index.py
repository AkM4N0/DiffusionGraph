"""Build temporal indices over propagation edges and raw events."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from utils import Event, PropagationEdge


@dataclass
class TemporalIndex:
    """
    Indices for fast temporal neighborhood queries on propagation trees.

    - prop_by_parent[parent]: propagation edges sorted by timestamp
    - prop_by_ts: all propagation edges sorted by timestamp (seed enumeration)
    - events_by_ts: optional raw events for edge_attr enrichment
    """

    prop_by_parent: Dict[int, List[PropagationEdge]] = field(default_factory=dict)
    prop_by_ts: List[PropagationEdge] = field(default_factory=list)
    events_by_ts: List[Event] = field(default_factory=list)
    _parent_ts: Dict[int, List[int]] = field(default_factory=dict)

    @classmethod
    def from_events(
        cls,
        events: Sequence[Event],
        prop_edges: Optional[Sequence[PropagationEdge]] = None,
    ) -> "TemporalIndex":
        from utils import build_propagation_edges

        prop_edges = list(prop_edges or build_propagation_edges(events))
        idx = cls(
            prop_by_ts=sorted(prop_edges, key=lambda e: (e.ts, e.parent, e.child)),
            events_by_ts=sorted(events, key=lambda e: (e.ts, e.src, e.dst, e.kind)),
        )
        by_parent: Dict[int, List[PropagationEdge]] = defaultdict(list)
        parent_ts: Dict[int, List[int]] = defaultdict(list)
        for pe in idx.prop_by_ts:
            by_parent[pe.parent].append(pe)
            parent_ts[pe.parent].append(pe.ts)
        idx.prop_by_parent = dict(by_parent)
        idx._parent_ts = dict(parent_ts)
        return idx

    def children_in_window(
        self,
        parent: int,
        t_after: int,
        t_end: int,
    ) -> List[PropagationEdge]:
        """Propagation children of `parent` with t_after < ts <= t_end."""
        edges = self.prop_by_parent.get(parent, [])
        ts_list = self._parent_ts.get(parent, [])
        if not edges:
            return []
        lo = bisect_left(ts_list, t_after + 1)
        hi = bisect_left(ts_list, t_end + 1)
        return edges[lo:hi]

    def iter_seeds(
        self,
        t_min: Optional[int] = None,
        t_max: Optional[int] = None,
        min_subgraph_edges: int = 0,
    ) -> Iterable[PropagationEdge]:
        """Yield candidate seed propagation edges in time order."""
        for pe in self.prop_by_ts:
            if t_min is not None and pe.ts < t_min:
                continue
            if t_max is not None and pe.ts > t_max:
                continue
            if min_subgraph_edges > 0:
                future = self.children_in_window(pe.parent, pe.ts, pe.ts + 86400)
                if len(future) < min_subgraph_edges:
                    continue
            yield pe

    def raw_events_in_window(
        self,
        t_start: int,
        t_end: int,
        nodes: Optional[set] = None,
    ) -> List[Event]:
        out: List[Event] = []
        for e in self.events_by_ts:
            if e.ts < t_start:
                continue
            if e.ts > t_end:
                break
            if nodes is not None and e.src not in nodes and e.dst not in nodes:
                continue
            out.append(e)
        return out
