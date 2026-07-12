from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch

from model_dtdg.dataset_higgs_dtdg import HiggsDTDGDataset
from model_dtdg.model import DTDGFrameworkModel


@torch.no_grad()
def summarize_scores(scores: torch.Tensor) -> Dict[str, float]:
    if scores.numel() == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "p50": float("nan"), "p90": float("nan"), "max": float("nan")}
    s = scores.float().cpu()
    return {
        "n": int(s.numel()),
        "mean": float(s.mean()),
        "std": float(s.std(unbiased=False)),
        "min": float(s.min()),
        "p50": float(s.quantile(0.5)),
        "p90": float(s.quantile(0.9)),
        "max": float(s.max()),
    }


@torch.no_grad()
def directionality_check(model: DTDGFrameworkModel, e: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, max_edges: int = 2000) -> Dict[str, float]:
    """
    Compare score(u->v) vs score(v->u) for sampled edges.
    """
    device = e.device
    E = src.numel()
    if E == 0:
        return {"n": 0, "mean_abs_diff": float("nan"), "frac_diff_gt_1e-3": float("nan")}

    if E > max_edges:
        perm = torch.randperm(E, device=device)[:max_edges]
        src = src[perm]
        dst = dst[perm]

    s_uv = model.parent_decoder.score_edges(e[src], e[dst])
    s_vu = model.parent_decoder.score_edges(e[dst], e[src])
    diff = (s_uv - s_vu).abs()
    return {
        "n": int(diff.numel()),
        "mean_abs_diff": float(diff.mean().cpu()),
        "frac_diff_gt_1e-3": float((diff > 1e-3).float().mean().cpu()),
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    activity = root / "higgs-twitter" / "higgs-activity_time.txt"

    # Keep it small so O(E) checks are fast
    ds = HiggsDTDGDataset(
        activity_path=activity,
        split="daily",
        max_seqs=1,
        delta_t_sec=6 * 3600,
        max_nodes=512,
    )
    seq = ds[0]

    device = torch.device("cpu")
    model = DTDGFrameworkModel(mem_dim=64, head_dim=64, time_dim=16).to(device)
    model.eval()

    out = model.forward_sequence(seq, device=device)["windows"]
    print(f"seq={seq.seq_id} N={seq.num_nodes} windows={len(out)}")

    for wi, w in enumerate(out):
        skel = w["delta_skel_mask"]
        oth = w["delta_other_mask"]

        s_parent = w["s_delta_parent"]
        s_other = w["s_delta_other"]

        # 1) Score separation trend between skeleton vs other
        s_parent_skel = s_parent[skel] if skel.numel() else s_parent
        s_parent_oth = s_parent[oth] if oth.numel() else s_parent
        s_other_skel = s_other[skel] if skel.numel() else s_other
        s_other_oth = s_other[oth] if oth.numel() else s_other

        # 2) Directionality: score(u->v) vs score(v->u)
        dir_prop = directionality_check(model, w["e_prop"], w["delta_src"], w["delta_dst"])
        dir_bg = directionality_check(model, w["e_bg"], w["delta_src"], w["delta_dst"])

        print(f"\n[window {wi}] t={w['t_start']}..{w['t_end']}  deltaE={int(w['delta_src'].numel())}")
        print(" parent scores on skel:", summarize_scores(s_parent_skel))
        print(" parent scores on other:", summarize_scores(s_parent_oth))
        print(" other  scores on skel:", summarize_scores(s_other_skel))
        print(" other  scores on other:", summarize_scores(s_other_oth))
        print(" directionality (prop emb, parent scorer):", dir_prop)
        print(" directionality (bg   emb, parent scorer):", dir_bg)


if __name__ == "__main__":
    main()

