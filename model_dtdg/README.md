## DTDG model framework (window-level memory)

This folder contains the **model-side framework** for your DTDG task:

- **Shared temporal encoder**: window-level memory update over `ΔE^(t)` (directed).
- **Two heads**:
  - `PropagationHead`: cascade/propagation semantics.
  - `BackgroundHead`: structural role + directed topology semantics.
- **Two decoders**:
  - `ParentDecoder`: predicts propagation skeleton edges (`ΔÂ_skel^(t+1)`).
  - `EdgeScoreDecoder`: predicts other/background edges (`ΔÂ_oth^(t+1)`), optionally conditioned on skeleton.

Naming note:
- `data_stage1/` is **data preprocessing** (subgraph extraction).
- This folder is **model**; it may contain Stage 1/2 diffusion later.

Architecture (current):
- `memory_encoder.py` — Shared Temporal Encoder (TGN / window-level memory)
- `heads.py` — PropagationHead (hop/Δt/roles) + BackgroundHead (local A_s/Θ)
- `hamiltonian_features.py` — amplitude-phase local patch for directed topology
- `decoders.py` — parent head (skel) + edge-score head (other)

