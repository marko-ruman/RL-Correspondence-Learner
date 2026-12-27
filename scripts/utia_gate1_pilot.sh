#!/usr/bin/env bash
set -euo pipefail

# Gate 1: 1-seed pilot across Benchmarks 1-4 (all 4 GAN methods + zero-shot + visual grids).
# Usage: bash scripts/utia_gate1_pilot.sh [GPU_ID] [BENCH_LIST]
# Example (parallel across 4 GPUs):
#   bash scripts/utia_gate1_pilot.sh 0 "pong_flip_contrast"
#   bash scripts/utia_gate1_pilot.sh 1 "pong_flip_clutter"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source .venv/bin/activate

GPU_ID="${1:-0}"
BENCH_STR="${2:-pong_flip_contrast breakout_clutter pong_flip_clutter pong_rot90}"
read -r -a BENCHES <<< "$BENCH_STR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
mkdir -p logs

SEED=0
METHODS=("cyclegan" "q_only" "m_only" "full")

echo "=== Gate 1 Pilot on GPU ${GPU_ID} | benchmarks: ${BENCHES[*]} ==="
for b in "${BENCHES[@]}"; do
    cfg="configs/${b}.yaml"
    echo "--- Collecting M_T for ${b} (seed=${SEED}) ---"
    python scripts/01_collect_target_data.py --config "$cfg" --seed "$SEED"

    if [ "$b" = "pong_flip_contrast" ] || [ "$b" = "pong_rot90" ]; then
        python scripts/03_eval_zeroshot.py --config "$cfg" --oracle --seed "$SEED" --device cuda
    fi
    python scripts/03_eval_zeroshot.py --config "$cfg" --direct-qs --seed "$SEED" --device cuda

    for m in "${METHODS[@]}"; do
        echo "--- Training ${b} / ${m} (seed=${SEED}) ---"
        python scripts/02_train_correspondence.py \
            --config "$cfg" --method "$m" --seed "$SEED" \
            --skip-if-done --resume --device cuda

        echo "--- Zero-shot eval ${b} / ${m} (seed=${SEED}) ---"
        python scripts/03_eval_zeroshot.py \
            --config "$cfg" \
            --ckpt "runs/corr/${b}/${m}/s${SEED}/best_unsup.pt" \
            --seed "$SEED" --device cuda
    done

    python scripts/03_eval_zeroshot.py --config "$cfg" --build-grid --seed "$SEED" --device cuda
done

python scripts/05_analyze_and_report.py
echo "Gate 1 pilot complete! Inspect reports/figures/*_grid_s0.png and reports/paper_e_defense_report.md"
