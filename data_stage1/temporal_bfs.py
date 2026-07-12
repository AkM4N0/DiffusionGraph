"""Temporal BFS over propagation trees."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from temporal_index import TemporalIndex
from utils import PropagationEdge


@dataclass
class BFSResult:
    """Nodes and propagation edges reachable from a seed within temporal bounds."""

    seed_parent: int
    seed_child: int
    seed_time: int
    node_depth: Dict[int, int] = field(default_factory=dict)
    node_time: Dict[int, int] = field(default_factory=dict)
    edges: List[PropagationEdge] = field(default_factory=list)

    @property
    def nodes(self) -> List[int]:
        return sorted(self.node_depth.keys(), key=lambda n: (self.node_depth[n], n))


def temporal_bfs(
    index: TemporalIndex,
    seed: PropagationEdge,
    max_hops: int = 5,
    max_duration_sec: int = 6 * 3600,
    min_nodes: int = 3,
) -> BFSResult | None:
    """
    Expand a propagation subgraph from `seed` using temporal BFS.

    Rules:
    - seed defines root-side parent and first infected child at seed.ts
    - only follow propagation edges parent->child with strictly increasing time
    - stop at max_hops or max_duration_sec from seed_time
    """
    t_end = seed.ts + max_duration_sec
    result = BFSResult(
        seed_parent=seed.parent,
        seed_child=seed.child,
        seed_time=seed.ts,
        node_depth={seed.parent: 0, seed.child: 1},
        node_time={seed.parent: seed.ts, seed.child: seed.ts},
        edges=[seed],
    )

    queue: deque[Tuple[int, int, int]] = deque()
    queue.append((seed.child, 1, seed.ts))

    seen_edges: Set[Tuple[int, int, int]] = {(seed.parent, seed.child, seed.ts)}

    while queue:
        node, hop, t_node = queue.popleft()
        if hop >= max_hops:
            continue

        for pe in index.children_in_window(node, t_node, t_end):
            key = (pe.parent, pe.child, pe.ts)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            result.edges.append(pe)

            if pe.child not in result.node_depth:
                result.node_depth[pe.child] = hop + 1
                result.node_time[pe.child] = pe.ts
                queue.append((pe.child, hop + 1, pe.ts))
            elif pe.ts < result.node_time[pe.child]:
                result.node_time[pe.child] = pe.ts
                result.node_depth[pe.child] = min(result.node_depth[pe.child], hop + 1)

    if len(result.nodes) < min_nodes:
        return None
    return result
