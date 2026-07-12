"""Assemble propagation subgraph tensors from BFS results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import torch

from temporal_bfs import BFSResult
from utils import KIND_TO_ID, remap_nodes


@dataclass
class PropagationGraph:
    sample: Dict[str, Any]

    @classmethod
    def from_bfs(
        cls,
        bfs: BFSResult,
        split: str,
    ) -> "PropagationGraph":
        global_to_local, node_ids = remap_nodes(bfs.nodes)

        src_list: List[int] = []
        dst_list: List[int] = []
        timestamps: List[int] = []
        kinds: List[str] = []

        for pe in bfs.edges:
            src_list.append(global_to_local[pe.parent])
            dst_list.append(global_to_local[pe.child])
            timestamps.append(pe.ts)
            kinds.append(pe.kind)

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        ts_tensor = torch.tensor(timestamps, dtype=torch.long)
        edge_attr = torch.tensor([KIND_TO_ID.get(k, 0) for k in kinds], dtype=torch.long)
        depth = torch.tensor([bfs.node_depth[nid] for nid in node_ids], dtype=torch.long)

        sample = {
            "seed_edge": (bfs.seed_parent, bfs.seed_child),
            "seed_time": bfs.seed_time,
            "edge_index": edge_index,
            "timestamps": ts_tensor,
            "edge_attr": edge_attr,
            "node_ids": node_ids,
            "depth": depth,
            "split": split,
        }
        return cls(sample=sample)

    def to_dict(self) -> Dict[str, Any]:
        return self.sample
