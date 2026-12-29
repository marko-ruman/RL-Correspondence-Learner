#!/usr/bin/env bash
set -euo pipefail

# Gate 3 Extras:
#   1. Cross-modality transfer: Raw 90-deg rotated Pixels -> Physics State Vector R^d
#      (CartPole-v1 & Pendulum-v1, 5 seeds, exact thesis L1/L2 norms, zero synthetic clutter)
#   2. ALE Higher-Difficulty Graceful Degradation (breakout_diff1 & pong_diff2, 3 seeds)
#
# Usage: bash scripts/utia_gate3_extras.sh [GPU_ID] [SEED_LIST]
# Example:
#   emu     GPU 0: bash scripts/utia_gate3_extras.sh 0 "0 1 2"
#   kasuar  GPU 1: bash scripts/utia_gate3_extras.sh 1 "3 4"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source .venv/bin/activate

GPU_ID="${1:-0}"
SEED_STR="${2:-0 1 2 3 4}"
read -r -a SEEDS <<< "$SEED_STR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export SDL_VIDEODRIVER=dummy
mkdir -p logs

echo "=== Gate 3 Extras on GPU ${GPU_ID} | seeds: ${SEEDS[*]} ==="

# 1. Cross-modality transfer (Pixels -> Vector with 90-deg camera rotation)
for task in cartpole_rot90 pendulum_rot90; do
    echo "--- [Cross-Modal] ${task} | seeds: ${SEEDS[*]} ---"
    python scripts/07_run_cross_modal.py \
        --task "$task" --seeds "${SEEDS[@]}" \
        --methods cyclegan q_only m_only full \
        --steps 4000 --device cuda --skip-if-done
done

# 2. ALE Higher-Difficulty Graceful Degradation (seeds 0,1,2)
for s in "${SEEDS[@]}"; do
    if [ "$s" -le 2 ]; then
        for b in breakout_diff1 pong_diff2; do
            cfg="configs/${b}.yaml"
            echo "--- [ALE Difficulty] ${b} | seed=${s} ---"
            python scripts/01_collect_target_data.py --config "$cfg" --seed "$s"
            if [ ! -f "runs/zeroshot/${b}/direct_qs_s${s}.json" ]; then
                python scripts/03_eval_zeroshot.py --config "$cfg" --direct-qs --seed "$s" --device cuda
            fi
            python scripts/04_train_target_dqn.py --config "$cfg" --mode scratch --seed "$s" --skip-if-done --device cuda
            python scripts/04_train_target_dqn.py --config "$cfg" --mode naive_finetune --seed "$s" --skip-if-done --device cuda
            python scripts/02_train_correspondence.py \
                --config "$cfg" --method full --seed "$s" \
                --skip-if-done --resume --device cuda
            if [ ! -f "runs/corr/${b}/full/s${s}/zeroshot_eval.json" ]; then
                python scripts/03_eval_zeroshot.py \
                    --config "$cfg" --ckpt "runs/corr/${b}/full/s${s}/best_unsup.pt" \
                    --seed "$s" --device cuda
            fi
            python scripts/04_train_target_dqn.py \
                --config "$cfg" --mode transfer_finetune --method full \
                --seed "$s" --skip-if-done --device cuda
        done
    fi
done

echo "Gate 3 complete for GPU ${GPU_ID} seeds [${SEEDS[*]}]."
