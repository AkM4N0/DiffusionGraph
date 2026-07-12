from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch


@dataclass(frozen=True)
class EdgeEvent:
    src: int
    dst: int
    ts: int
    kind: str  # RT, RE, MT


KIND_TO_ID: Dict[str, int] = {"RT": 0, "RE": 1, "MT": 2}
ID_TO_KIND: Dict[int, str] = {v: k for k, v in KIND_TO_ID.items()}


def time_encoding(dt: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Sin/cos time encoding over non-negative dt (seconds).
    dt: [*] float tensor
    returns: [*, dim]
    """
    if dim % 2 != 0:
        raise ValueError("time_encoding dim must be even")
    dt = dt.float().clamp_min(0.0)
    half = dim // 2
    # log scale for robustness across window sizes
    freq = torch.exp(
        torch.linspace(torch.log(torch.tensor(1e-4)), torch.log(torch.tensor(1.0)), half, device=dt.device)
    )
    angles = dt.unsqueeze(-1) * freq.unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def remap_ids(ids: Sequence[int]) -> Tuple[Dict[int, int], List[int]]:
    uniq = list(dict.fromkeys(ids))
    g2l = {gid: i for i, gid in enumerate(uniq)}
    return g2l, uniq


def degree_from_edges(num_nodes: int, src: torch.Tensor, dst: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute in/out degree from directed edges.
    """
    out_deg = torch.zeros(num_nodes, dtype=torch.long, device=src.device)
    in_deg = torch.zeros(num_nodes, dtype=torch.long, device=src.device)
    if src.numel() == 0:
        return in_deg, out_deg
    out_deg.index_add_(0, src, torch.ones_like(src, dtype=torch.long))
    in_deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.long))
    return in_deg, out_deg


def compute_propagation_roles(
    parent: Dict[int, int],
    num_nodes: int,
    device: torch.device | None = None,
    parents_multi: Dict[int, List[int]] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute propagation roles on a tree or DAG.

    Args:
      parent: child -> earliest parent (fallback / tree mode)
      parents_multi: child -> list of parents (path-subgraph / DAG mode)

    Returns:
      depth: [N] long, min hops from roots (0 = uninfected)
      is_infected: [N] float
      is_frontier: [N] float, infected with no outgoing path-children
    """
    device = device or torch.device("cpu")
    depth = torch.zeros(num_nodes, dtype=torch.long, device=device)
    is_infected = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    is_frontier = torch.zeros(num_nodes, dtype=torch.float32, device=device)

    children: Dict[int, List[int]] = defaultdict(list)
    nodes: set[int] = set()

    if parents_multi:
        for child, pars in parents_multi.items():
            for par in pars:
                children[par].append(child)
                nodes.add(child)
                nodes.add(par)
    elif parent:
        for child, par in parent.items():
            children[par].append(child)
            nodes.add(child)
            nodes.add(par)
    else:
        return depth, is_infected, is_frontier

    child_set = set(parents_multi.keys()) if parents_multi else set(parent.keys())
    roots = [n for n in nodes if n not in child_set]

    queue: List[Tuple[int, int]] = [(r, 0) for r in roots]
    best_depth: Dict[int, int] = {}
    while queue:
        node, d = queue.pop(0)
        if node >= num_nodes:
            continue
        if node in best_depth and best_depth[node] <= d:
            continue
        best_depth[node] = d
        depth[node] = d
        is_infected[node] = 1.0
        for ch in children.get(node, []):
            queue.append((ch, d + 1))

    for node in nodes:
        if node >= num_nodes:
            continue
        if is_infected[node] > 0 and len(children.get(node, [])) == 0:
            is_frontier[node] = 1.0

    return depth, is_infected, is_frontier

