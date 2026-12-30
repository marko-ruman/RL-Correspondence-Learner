#!/usr/bin/env bash
set -euo pipefail

# Gate 5: Different-but-Similar Tasks (F_T != F_S AND S_T != S_S)
#   1. pendulum_diffphys_realcam : Cross-physics sim-to-real (g=11.0, m=1.10, l=0.95; +10% gravity,
#      +10% mass, -5% length -> +16% grav accel, ~5x higher 1-step F_S error) + uncalibrated real-photo camera, 5 seeds x 4 methods.
#   2. breakout_diff1_clutter    : Harder ALE Breakout (difficulty=1, half-width paddle -> F_T != F_S)
#      + drifting visual clutter -> full apples-to-apples comparison across direct_qs, scratch,
#      naive_finetune, cyclegan, q_only, m_only, and full.
#
# Usage:
#   bash scripts/utia_gate5_diff_tasks.sh diffphys GPU_ID "0 1 2 3 4"
#   bash scripts/utia_gate5_diff_tasks.sh breakout_diff1_clutter GPU_ID "0"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source .venv/bin/activate

MODE="${1:-diffphys}"
GPU_ID="${2:-0}"
SEED_STR="${3:-0}"
read -r -a SEEDS <<< "$SEED_STR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export SDL_VIDEODRIVER=dummy
mkdir -p logs

if [ "$MODE" = "diffphys" ]; then
    python scripts/08_fetch_real_backgrounds.py
    echo "=== Gate 5 | pendulum_diffphys_realcam | GPU ${GPU_ID} | seeds: ${SEEDS[*]} ==="
    python scripts/07_run_cross_modal.py \
        --task pendulum_diffphys_realcam --seeds "${SEEDS[@]}" \
        --methods cyclegan q_only m_only full \
        --steps 4000 --lambda-cyc-t 5.0 --lambda-coral 50.0 --lambda-m 50.0 \
        --device cuda --skip-if-done \
        --reuse-source-from runs/cross_modal/pendulum_rot90/source
    echo "Gate 5 pendulum_diffphys_realcam complete."
elif [ "$MODE" = "breakout_diff1_clutter" ]; then
    cfg="configs/breakout_diff1_clutter.yaml"
    b="breakout_diff1_clutter"
    echo "=== Gate 5 | ${b} | GPU ${GPU_ID} | seeds: ${SEEDS[*]} ==="
    for s in "${SEEDS[@]}"; do
        python scripts/01_collect_target_data.py --config "$cfg" --seed "$s"
        if [ ! -f "runs/zeroshot/${b}/direct_qs_s${s}.json" ]; then
            python scripts/03_eval_zeroshot.py --config "$cfg" --direct-qs --seed "$s" --device cuda
        fi
        # 1. All 4 GAN objectives + zero-shot evaluation (apples-to-apples)
        for m in cyclegan q_only m_only full; do
            python scripts/02_train_correspondence.py \
                --config "$cfg" --method "$m" --seed "$s" \
                --skip-if-done --resume --device cuda
            if [ ! -f "runs/corr/${b}/${m}/s${s}/zeroshot_eval.json" ]; then
                python scripts/03_eval_zeroshot.py \
                    --config "$cfg" --ckpt "runs/corr/${b}/${m}/s${s}/best_unsup.pt" \
                    --seed "$s" --device cuda
            fi
        done
        # 2. All 6 fine-tuning trajectories (scratch, naive_finetune, 4 GAN transfers)
        python scripts/04_train_target_dqn.py --config "$cfg" --mode scratch --seed "$s" --skip-if-done --device cuda
        python scripts/04_train_target_dqn.py --config "$cfg" --mode naive_finetune --seed "$s" --skip-if-done --device cuda
        for m in cyclegan q_only m_only full; do
            python scripts/04_train_target_dqn.py \
                --config "$cfg" --mode transfer_finetune --method "$m" \
                --seed "$s" --skip-if-done --device cuda
        done
    done
    echo "Gate 5 ${b} seeds [${SEEDS[*]}] complete."
else
    echo "Unknown MODE=${MODE}; expected 'diffphys' or 'breakout_diff1_clutter'" >&2
    exit 1
fi
