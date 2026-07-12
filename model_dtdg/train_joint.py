#!/usr/bin/env python3
"""
Merge prop + background checkpoints, then lightly joint-finetune:

  L = L_path + λ * L_background

Default: small lr, optional encoder freeze / lower encoder lr.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.optim as optim

from model_dtdg.dataset_higgs_dtdg import HiggsDTDGDataset
from model_dtdg.losses import (
    background_edge_loss,
    background_edge_metrics,
    path_edge_loss,
    path_edge_metrics,
)
from model_dtdg.model import DTDGFrameworkModel
from model_dtdg.window_encoder import _to_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge heads + light joint fine-tune")
    p.add_argument("--prop-ckpt", type=Path, default=Path("processed/prop_model.pt"))
    p.add_argument("--bg-ckpt", type=Path, default=Path("processed/bg_model.pt"))
    p.add_argument("--save", type=Path, default=Path("processed/full_model.pt"))
    p.add_argument("--merge-only", action="store_true", help="only merge and save, no fine-tune")

    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4, help="lr for heads/decoders")
    p.add_argument(
        "--encoder-lr",
        type=float,
        default=0.0,
        help="lr for shared encoder (0=freeze; recommended for light FT)",
    )
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--lambda-bg", type=float, default=0.5, help="weight on background loss")

    p.add_argument("--neg-ratio", type=float, default=1.0)
    p.add_argument("--max-pos-per-window", type=int, default=512)

    p.add_argument("--max-seqs", type=int, default=7)
    p.add_argument("--max-nodes", type=int, default=1024)
    p.add_argument("--delta-t-hours", type=float, default=6.0)
    p.add_argument("--node-cap-mode", choices=["propagation", "chronological"], default="propagation")
    p.add_argument("--skip-days", type=str, default="2012-07-04")
    p.add_argument("--val-days", type=str, default="2012-07-06,2012-07-07")
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "processed" / "dtdg_cache",
    )
    p.add_argument(
        "--activity",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "higgs-twitter" / "higgs-activity_time.txt",
    )
    p.add_argument("--balance-mode", choices=["off", "resample"], default="resample")
    p.add_argument("--day-draws", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-preload", action="store_true")
    return p.parse_args()


def _split_indices(ds: HiggsDTDGDataset, val_days: List[str]) -> tuple[List[int], List[int]]:
    val_set = set(val_days)
    train_idx, val_idx = [], []
    for i, (seq_id, _) in enumerate(ds._seq_defs):
        day = seq_id.replace("higgs_", "")
        (val_idx if day in val_set else train_idx).append(i)
    return train_idx, val_idx


def _build_model_from_prop(prop_ckpt: dict, device: torch.device) -> DTDGFrameworkModel:
    args = prop_ckpt.get("args") or {}
    model = DTDGFrameworkModel(
        mem_dim=int(args.get("mem_dim", 64)),
        head_dim=int(args.get("head_dim", 64)),
        ham_dim=int(args.get("ham_dim", 32)),
        dropout=float(args.get("dropout", 0.1)),
        use_struct_prior=bool(args.get("struct_prior", False)),
        init_tau_sec=float(args.get("prior_tau_hours", 6.0)) * 3600.0,
    ).to(device)
    model.load_state_dict(prop_ckpt.get("model", prop_ckpt), strict=False)
    return model


def merge_checkpoints(
    prop_path: Path,
    bg_path: Path,
    device: torch.device,
) -> tuple[DTDGFrameworkModel, dict]:
    """
    Encoder / prop_head / parent_decoder <- prop ckpt
    bg_head / edge_decoder <- bg ckpt
    """
    prop_ckpt = torch.load(prop_path, map_location=device, weights_only=False)
    bg_ckpt = torch.load(bg_path, map_location=device, weights_only=False)
    model = _build_model_from_prop(prop_ckpt, device)

    bg_state = bg_ckpt.get("model", bg_ckpt)
    overlay = {
        k: v
        for k, v in bg_state.items()
        if k.startswith("bg_head.") or k.startswith("edge_decoder.")
    }
    missing = [k for k in overlay if k not in model.state_dict()]
    model.load_state_dict(overlay, strict=False)
    prop_metric = prop_ckpt.get("best_val_auc", prop_ckpt.get("best_val_mrr"))
    meta = {
        "prop_ckpt": str(prop_path),
        "bg_ckpt": str(bg_path),
        "prop_val_auc": prop_metric,
        "bg_val_auc": bg_ckpt.get("best_val_auc"),
        "overlay_keys": sorted(overlay.keys()),
        "missing_overlay": missing,
    }
    print(
        f"merged: prop={prop_path.name} + bg={bg_path.name} "
        f"(overlay {len(overlay)} tensors, missing={len(missing)})"
    )
    if prop_metric is not None:
        print(f"  prop best val AUC/MRR={float(prop_metric):.3f}")
    if bg_ckpt.get("best_val_auc") is not None:
        print(f"  bg   best val AUC={float(bg_ckpt['best_val_auc']):.3f}")
    return model, meta


def _existing_bg_edge_set(cum_src: torch.Tensor, cum_dst: torch.Tensor) -> Set[Tuple[int, int]]:
    if cum_src.numel() == 0:
        return set()
    return {(int(u), int(v)) for u, v in zip(cum_src.tolist(), cum_dst.tolist())}


def _existing_path_edge_set(cum_src: torch.Tensor, cum_dst: torch.Tensor) -> Set[Tuple[int, int]]:
    if cum_src.numel() == 0:
        return set()
    return {(int(d), int(s)) for s, d in zip(cum_src.tolist(), cum_dst.tolist())}


def _run_sequence(
    model: DTDGFrameworkModel,
    seq,
    device: torch.device,
    *,
    train: bool,
    compute_loss: bool,
    neg_ratio: float,
    max_pos: int,
    lambda_bg: float,
) -> Dict[str, object]:
    if train and compute_loss:
        model.train()
    else:
        model.eval()

    state = model.encoder.init_state(seq.num_nodes, device=device)
    cum_src = torch.empty(0, dtype=torch.long, device=device)
    cum_dst = torch.empty(0, dtype=torch.long, device=device)

    total_loss = torch.tensor(0.0, device=device)
    n_loss_steps = 0

    prop_auc = prop_ap = prop_acc = 0.0
    n_prop = 0
    prop_n_pos = 0.0
    bg_auc = bg_ap = bg_acc = 0.0
    n_bg = 0
    n_pos = n_neg = 0.0

    ctx = torch.enable_grad() if train and compute_loss else torch.no_grad()
    with ctx:
        for i in range(len(seq.windows) - 1):
            w = seq.windows[i]
            w_next = seq.windows[i + 1]
            cum_src, cum_dst = model.append_cum_edges(cum_src, cum_dst, w, device)
            state, enc = model.encode_window(state, w, cum_src, cum_dst, device)

            w_t = _to_device(w, device)
            w_next_t = _to_device(w_next, device)
            existing_path = _existing_path_edge_set(cum_src, cum_dst)
            existing_bg = _existing_bg_edge_set(cum_src, cum_dst)

            step_loss = torch.tensor(0.0, device=device)
            has_term = False

            if train and compute_loss:
                loss_p, pm = path_edge_loss(
                    model.parent_decoder,
                    enc.e_prop,
                    w_next_t,
                    w_t.cum_node_mask,
                    neg_ratio=neg_ratio,
                    max_pos=max_pos,
                    existing_edges=existing_path,
                )
                if pm["n_pos"] > 0 and pm["n_neg"] > 0:
                    step_loss = step_loss + loss_p
                    has_term = True

                loss_b, bm = background_edge_loss(
                    model.edge_decoder,
                    enc.e_bg,
                    w_next_t,
                    w_t.cum_node_mask,
                    neg_ratio=neg_ratio,
                    max_pos=max_pos,
                    existing_edges=existing_bg,
                )
                if bm["n_pos"] > 0 and bm["n_neg"] > 0:
                    step_loss = step_loss + float(lambda_bg) * loss_b
                    has_term = True

                if has_term:
                    total_loss = total_loss + step_loss
                    n_loss_steps += 1

            with torch.no_grad():
                prm = path_edge_metrics(
                    model.parent_decoder,
                    enc.e_prop,
                    w_next_t,
                    w_t.cum_node_mask,
                    neg_ratio=neg_ratio,
                    max_pos=max_pos,
                    existing_edges=existing_path,
                )
                if prm["n_pos"] > 0 and prm["n_neg"] > 0:
                    prop_auc += prm["auc"]
                    prop_ap += prm["ap"]
                    prop_acc += prm["acc"]
                    prop_n_pos += prm["n_pos"]
                    n_prop += 1

                bgm = background_edge_metrics(
                    model.edge_decoder,
                    enc.e_bg,
                    w_next_t,
                    w_t.cum_node_mask,
                    neg_ratio=neg_ratio,
                    max_pos=max_pos,
                    existing_edges=existing_bg,
                )
                if bgm["n_pos"] > 0 and bgm["n_neg"] > 0:
                    bg_auc += bgm["auc"]
                    bg_ap += bgm["ap"]
                    bg_acc += bgm["acc"]
                    n_pos += bgm["n_pos"]
                    n_neg += bgm["n_neg"]
                    n_bg += 1

    metrics = {
        "prop_auc": prop_auc / max(n_prop, 1),
        "prop_ap": prop_ap / max(n_prop, 1),
        "prop_acc": prop_acc / max(n_prop, 1),
        "prop_n_pos": prop_n_pos,
        "prop_steps": float(n_prop),
        "bg_auc": bg_auc / max(n_bg, 1),
        "bg_ap": bg_ap / max(n_bg, 1),
        "bg_acc": bg_acc / max(n_bg, 1),
        "bg_n_pos": n_pos,
        "bg_n_neg": n_neg,
        "bg_steps": float(n_bg),
    }
    return {"loss": total_loss, "n_loss_steps": n_loss_steps, "metrics": metrics}


def _aggregate_metrics(per_seq: List[Dict[str, float]]) -> Dict[str, float]:
    if not per_seq:
        return {
            "prop_auc": 0.0,
            "prop_ap": 0.0,
            "prop_acc": 0.0,
            "prop_n_pos": 0.0,
            "bg_auc": 0.0,
            "bg_ap": 0.0,
            "bg_acc": 0.0,
            "bg_n_pos": 0.0,
            "bg_n_neg": 0.0,
        }
    prop_seqs = [m for m in per_seq if m["prop_steps"] > 0]
    bg_seqs = [m for m in per_seq if m["bg_steps"] > 0]
    if prop_seqs:
        k = float(len(prop_seqs))
        prop_auc = sum(m["prop_auc"] for m in prop_seqs) / k
        prop_ap = sum(m["prop_ap"] for m in prop_seqs) / k
        prop_acc = sum(m["prop_acc"] for m in prop_seqs) / k
        prop_n_pos = sum(m["prop_n_pos"] for m in prop_seqs)
    else:
        prop_auc = prop_ap = prop_acc = prop_n_pos = 0.0
    if bg_seqs:
        k = float(len(bg_seqs))
        bg_auc = sum(m["bg_auc"] for m in bg_seqs) / k
        bg_ap = sum(m["bg_ap"] for m in bg_seqs) / k
        bg_acc = sum(m["bg_acc"] for m in bg_seqs) / k
        bg_n_pos = sum(m["bg_n_pos"] for m in bg_seqs)
        bg_n_neg = sum(m["bg_n_neg"] for m in bg_seqs)
    else:
        bg_auc = bg_ap = bg_acc = bg_n_pos = bg_n_neg = 0.0
    return {
        "prop_auc": prop_auc,
        "prop_ap": prop_ap,
        "prop_acc": prop_acc,
        "prop_n_pos": prop_n_pos,
        "bg_auc": bg_auc,
        "bg_ap": bg_ap,
        "bg_acc": bg_acc,
        "bg_n_pos": bg_n_pos,
        "bg_n_neg": bg_n_neg,
    }


def train_epoch(
    model: DTDGFrameworkModel,
    ds: HiggsDTDGDataset,
    indices: List[int],
    device: torch.device,
    optimizer,
    args: argparse.Namespace,
) -> Dict[str, float]:
    if args.balance_mode == "resample":
        n_draws = args.day_draws if args.day_draws > 0 else max(2 * len(indices), len(indices))
        order = [random.choice(indices) for _ in range(n_draws)]
    else:
        order = list(indices)
        random.shuffle(order)

    loss_sum = 0.0
    n_seq = 0
    metrics_list: List[Dict[str, float]] = []
    for idx in order:
        optimizer.zero_grad(set_to_none=True)
        out = _run_sequence(
            model,
            ds[idx],
            device,
            train=True,
            compute_loss=True,
            neg_ratio=args.neg_ratio,
            max_pos=args.max_pos_per_window,
            lambda_bg=args.lambda_bg,
        )
        if out["n_loss_steps"] > 0:
            seq_loss = out["loss"] / float(out["n_loss_steps"])
            seq_loss.backward()
            optimizer.step()
            loss_sum += float(seq_loss.detach())
            n_seq += 1
        metrics_list.append(out["metrics"])  # type: ignore[arg-type]

    result = _aggregate_metrics(metrics_list)
    result["loss"] = loss_sum / max(n_seq, 1)
    return result


@torch.no_grad()
def eval_epoch(
    model: DTDGFrameworkModel,
    ds: HiggsDTDGDataset,
    indices: List[int],
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    metrics_list: List[Dict[str, float]] = []
    for idx in indices:
        out = _run_sequence(
            model,
            ds[idx],
            device,
            train=False,
            compute_loss=False,
            neg_ratio=args.neg_ratio,
            max_pos=args.max_pos_per_window,
            lambda_bg=args.lambda_bg,
        )
        metrics_list.append(out["metrics"])  # type: ignore[arg-type]
    return _aggregate_metrics(metrics_list)


def _fmt(m: Dict[str, float]) -> str:
    return (
        f"prop_auc={m['prop_auc']:.3f} prop_ap={m['prop_ap']:.3f} "
        f"n_pos={int(m['prop_n_pos'])} | "
        f"bg_auc={m['bg_auc']:.3f} bg_ap={m['bg_ap']:.3f} "
        f"n_pos={int(m['bg_n_pos'])}"
    )


def _combined_score(m: Dict[str, float], lambda_bg: float) -> float:
    """Early-stop score: path AUC + λ * background AUC."""
    return float(m["prop_auc"] + lambda_bg * m["bg_auc"])


def _build_optimizer(model: DTDGFrameworkModel, args: argparse.Namespace):
    head_params = list(model.prop_head.parameters()) + list(model.bg_head.parameters())
    head_params += list(model.parent_decoder.parameters()) + list(model.edge_decoder.parameters())
    if args.encoder_lr > 0:
        return optim.Adam(
            [
                {"params": model.encoder.parameters(), "lr": args.encoder_lr},
                {"params": head_params, "lr": args.lr},
            ],
            weight_decay=args.weight_decay,
        )
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    print("encoder frozen (encoder_lr=0)")
    return optim.Adam(head_params, lr=args.lr, weight_decay=args.weight_decay)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip_days = [d.strip() for d in args.skip_days.split(",") if d.strip()]
    val_days = [d.strip() for d in args.val_days.split(",") if d.strip()]

    model, meta = merge_checkpoints(args.prop_ckpt, args.bg_ckpt, device)

    if args.merge_only:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "args": vars(args),
                "merge_meta": meta,
                "task": "full_merged",
            },
            args.save,
        )
        print(f"saved merged checkpoint: {args.save}")
        return

    ds = HiggsDTDGDataset(
        activity_path=args.activity,
        split="daily",
        max_seqs=args.max_seqs,
        max_nodes=args.max_nodes,
        skip_days=skip_days,
        cache_dir=args.cache_dir,
        node_cap_mode=args.node_cap_mode,
        delta_t_sec=int(args.delta_t_hours * 3600),
    )
    train_idx, val_idx = _split_indices(ds, val_days) if val_days else (list(range(len(ds))), [])
    if not train_idx:
        train_idx = list(range(len(ds)))

    print(
        f"device={device} lambda_bg={args.lambda_bg} lr={args.lr} encoder_lr={args.encoder_lr} "
        f"balance={args.balance_mode}"
    )
    print(f"train={len(train_idx)} val={len(val_idx)}")
    if not args.no_preload:
        ds.preload()

    best_score = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    if val_idx:
        base = eval_epoch(model, ds, val_idx, device, args)
        best_score = _combined_score(base, args.lambda_bg)
        print(f"merged (before FT) val | {_fmt(base)} | score={best_score:.3f}")

    optimizer = _build_optimizer(model, args)
    bad = 0

    for epoch in range(1, args.epochs + 1):
        tr = train_epoch(model, ds, train_idx, device, optimizer, args)
        line = f"epoch {epoch:02d} | loss={tr['loss']:.4f} | train {_fmt(tr)}"
        if val_idx:
            ev = eval_epoch(model, ds, val_idx, device, args)
            score = _combined_score(ev, args.lambda_bg)
            line += f" || val {_fmt(ev)} | score={score:.3f}"
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
        print(line)
        if val_idx and args.patience > 0 and bad >= args.patience:
            print(f"early stop at epoch {epoch} (best score={best_score:.3f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"restored best joint checkpoint (score={best_score:.3f})")

    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": best_state if best_state is not None else model.state_dict(),
            "args": vars(args),
            "merge_meta": meta,
            "best_score": best_score,
            "task": "full_joint",
        },
        args.save,
    )
    print(f"saved checkpoint: {args.save}")


if __name__ == "__main__":
    main()
