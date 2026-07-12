from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch


@dataclass
class WindowBatch:
    """
    One time window t (delta + cum context) in local node id space.

    All node indices are local [0..num_nodes-1] for the sequence.
    """

    # window time (unix seconds)
    t_start: int
    t_end: int

    # cumulative nodes mask (which nodes have appeared up to this window)
    cum_node_mask: torch.Tensor  # [N] bool

    # delta edges (directed) for this window
    delta_src: torch.Tensor  # [E]
    delta_dst: torch.Tensor  # [E]
    delta_kind: torch.Tensor  # [E] long (e.g. RT/RE/MT/... ids)

    # optional: split delta into skeleton vs other (for training/targets)
    delta_skel_mask: torch.Tensor  # [E] bool
    delta_other_mask: torch.Tensor  # [E] bool

    # propagation structure (path subgraph / DAG)
    # parent: child -> earliest parent (for compatibility / priors)
    parent: Dict[int, int]
    # parents_multi: child -> all path parents (full temporally-feasible RT DAG)
    parents_multi: Dict[int, List[int]]

    # node propagation depth if available (min hops on DAG)
    depth: torch.Tensor  # [N] long, depth/hop (0 for unknown/uninfected)

    # sequence metadata
    seq_id: str


@dataclass
class SequenceBatch:
    """
    A DTDG sequence = list of windows.
    """

    seq_id: str
    num_nodes: int
    global_node_ids: List[int]  # length N
    windows: List[WindowBatch]

