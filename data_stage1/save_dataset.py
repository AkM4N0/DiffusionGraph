"""Save propagation subgraph samples as .pt files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from utils import ensure_dir


def save_sample(sample: Dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    torch.save(sample, path)


def save_split(
    samples: List[Dict[str, Any]],
    out_dir: Path,
    split: str,
) -> List[str]:
    split_dir = ensure_dir(out_dir / split)
    written: List[str] = []
    for i, sample in enumerate(samples):
        sample = dict(sample)
        sample["split"] = split
        fname = f"{i:06d}.pt"
        fpath = split_dir / fname
        save_sample(sample, fpath)
        written.append(str(fpath))
    return written


def save_manifest(
    out_dir: Path,
    meta: Dict[str, Any],
    paths: Dict[str, List[str]],
) -> Path:
    manifest = {**meta, "files": paths}
    manifest_path = out_dir / "dataset_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def load_sample(path: Path) -> Dict[str, Any]:
    return torch.load(path, weights_only=False)
