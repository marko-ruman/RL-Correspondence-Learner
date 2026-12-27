# 1-to-1 RL-CycleGAN Correspondence Learning (Paper E Defense Suite)

Clean, zero-hardcoded-symmetry, multi-seed re-implementation of **Ruman & Guy (IEEE Access 2024, 12:177204–177218)**, reusing pre-trained source checkpoints (`Q_S`, `F_S`, `M_S`) from `~/N-to-1` strictly **read-only**.

See [docs/LEGACY_AUDIT.md](docs/LEGACY_AUDIT.md) for the full bug audit of the original `RL-Correspondence-Learner` repository.

## Key Design Upgrades
- **Single generic unbiased generator (`SpatialMixerResNetGenerator`)**: `InstanceNorm2d` + `21×21` Spatial MLP-Mixer (Tolstikhin-style unconstrained token mixing, NO CoordConv static canvas leak) + nearest-upsample Conv decoder. **No rotation/flip layer, no raw-pixel skip.**
- **Per-frame GPU-batched translation**: `translate_transition()` maps all 5 unique frames of `(s_t, s_{t+1})` in one forward pass, preserving exact overlap across frames 1–3.
- **Stable GAN training**: Spectral-Normalized PatchGAN + LSGAN + GPU `ReplayPool` + `ModelEMA` + grad clipping + auto-AMP (`bf16` on Ampere+, `fp16 + GradScaler` on Turing, `fp32` loss math).
- **Strictly unsupervised checkpoint selection**: Chronological 10% held-out validation split of `(M_S, M_T)` after burn-in — never selects checkpoints by target reward.
- **Honest sample-efficiency accounting**: Fine-tuning curves and AUC include `|M_T|` target collection steps on the x-axis.

## Benchmarks
1. `configs/pong_flip_contrast.yaml` — Playfield vertical flip + luminance/contrast inversion (`L_M` breaks vertical symmetry).
2. `configs/breakout_clutter.yaml` — Moving sinusoidal/checker clutter + contrast shift (`L_Q` protects the 2×2 ball).
3. `configs/pong_flip_clutter.yaml` — Combined vertical flip + moving clutter + contrast shift (requires both `L_M` and `L_Q`).
4. `configs/pong_rot90.yaml` — Original Paper E 90° rotation task **without** a rotation layer.

## Quick Start (UTIA)
```bash
bash scripts/setup_utia.sh
bash scripts/utia_gate0_verify.sh
bash scripts/utia_gate1_pilot.sh
bash scripts/utia_gate2_full_sweeps.sh
```
See `scripts/05_analyze_and_report.py` to generate `reports/paper_e_defense_report.md` and publication figures.
