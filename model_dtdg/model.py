from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .decoders import EdgeScoreDecoder, ParentDecoder
from .heads import BackgroundHead, PropagationHead
from .memory_encoder import WindowMemoryEncoder
from .dtdg_types import SequenceBatch, WindowBatch
from .window_encoder import WindowEncoderMixin, _to_device


class DTDGFrameworkModel(nn.Module, WindowEncoderMixin):
    """
    DTDG framework:
      - Shared Temporal Encoder (TGN / window memory)
      - Propagation Head  (temporal / cascade)
      - Background Head   (static directed topology via A_s + Theta local patch)
    """

    def __init__(
        self,
        mem_dim: int = 128,
        head_dim: int = 128,
        ham_dim: int = 32,
        time_dim: int = 16,
        kind_vocab: int = 3,
        dropout: float = 0.1,
        use_struct_prior: bool = True,
        init_tau_sec: float = 6.0 * 3600.0,
    ) -> None:
        super().__init__()
        self.encoder = WindowMemoryEncoder(
            mem_dim=mem_dim,
            msg_dim=mem_dim,
            time_dim=time_dim,
            kind_vocab=kind_vocab,
            kind_emb_dim=16,
            dropout=dropout,
        )
        self.prop_head = PropagationHead(
            in_dim=mem_dim, out_dim=head_dim, time_dim=time_dim, dropout=dropout
        )
        self.bg_head = BackgroundHead(
            in_dim=mem_dim, ham_dim=ham_dim, out_dim=head_dim, time_dim=time_dim, dropout=dropout
        )

        self.parent_decoder = ParentDecoder(
            emb_dim=head_dim,
            dropout=dropout,
            use_struct_prior=use_struct_prior,
            init_tau_sec=init_tau_sec,
        )
        self.edge_decoder = EdgeScoreDecoder(emb_dim=head_dim, cond_dim=0, dropout=dropout)

    def forward_sequence(self, seq: SequenceBatch, device: Optional[torch.device] = None) -> Dict[str, List[Dict]]:
        device = device or torch.device("cpu")
        N = seq.num_nodes
        state = self.encoder.init_state(N, device=device)

        cum_src = torch.empty(0, dtype=torch.long, device=device)
        cum_dst = torch.empty(0, dtype=torch.long, device=device)

        outputs: List[Dict] = []
        for w in seq.windows:
            cum_src, cum_dst = self.append_cum_edges(cum_src, cum_dst, w, device)
            state, enc = self.encode_window(state, w, cum_src, cum_dst, device)

            w = _to_device(w, device)
            if w.delta_src.numel() > 0:
                # Path edges: SNAP src retweets dst => parent=dst, child=src
                skel = w.delta_skel_mask
                if skel is not None and bool(skel.any()):
                    s_delta_parent = self.parent_decoder.score_edges(
                        enc.e_prop[w.delta_dst[skel]], enc.e_prop[w.delta_src[skel]]
                    )
                else:
                    s_delta_parent = torch.empty(0, device=device)
                other = w.delta_other_mask
                if other is not None and bool(other.any()):
                    s_delta_other = self.edge_decoder.score_edges(
                        enc.e_bg[w.delta_src[other]], enc.e_bg[w.delta_dst[other]]
                    )
                else:
                    s_delta_other = torch.empty(0, device=device)
            else:
                s_delta_parent = torch.empty(0, device=device)
                s_delta_other = torch.empty(0, device=device)

            outputs.append(
                {
                    "seq_id": w.seq_id,
                    "t_start": w.t_start,
                    "t_end": w.t_end,
                    "e_prop": enc.e_prop,
                    "e_bg": enc.e_bg,
                    "depth": enc.depth,
                    "is_infected": enc.is_infected,
                    "cum_edges": int(cum_src.numel()),
                    "s_delta_parent": s_delta_parent,
                    "s_delta_other": s_delta_other,
                    "delta_src": w.delta_src,
                    "delta_dst": w.delta_dst,
                    "delta_kind": w.delta_kind,
                    "delta_skel_mask": w.delta_skel_mask,
                    "delta_other_mask": w.delta_other_mask,
                }
            )

        return {"windows": outputs}
