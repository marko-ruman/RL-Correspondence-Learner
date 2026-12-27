#!/usr/bin/env bash
set -euo pipefail

# Gate 2: Full 5-seed sweeps + Ablation A (L1 vs L2 vs SmoothL1) + Ablation B (expert vs mixed M_S).
# Usage: bash scripts/utia_gate2_full_sweeps.sh [GPU_ID] [SEED_LIST]
# Example (split across two GPUs on lachtan):
#   bash scripts/utia_gate2_full_sweeps.sh 0 "0 1 2"
#   bash scripts/utia_gate2_full_sweeps.sh 1 "3 4"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source .venv/bin/activate

GPU_ID="${1:-0}"
SEED_STR="${2:-0 1 2 3 4}"
read -r -a SEEDS <<< "$SEED_STR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
mkdir -p logs

MAIN_BENCHES=("pong_flip_contrast" "breakout_clutter" "pong_flip_clutter")
METHODS=("cyclegan" "q_only" "m_only" "full")

echo "=== Gate 2 Full Sweeps on GPU ${GPU_ID} | seeds: ${SEEDS[*]} ==="

# 1. Main 5-seed correspondence + zero-shot + target fine-tuning
for s in "${SEEDS[@]}"; do
    for b in "${MAIN_BENCHES[@]}"; do
        cfg="configs/${b}.yaml"
        python scripts/01_collect_target_data.py --config "$cfg" --seed "$s"

        python scripts/04_train_target_dqn.py --config "$cfg" --mode scratch --seed "$s" --skip-if-done --device cuda
        python scripts/04_train_target_dqn.py --config "$cfg" --mode naive_finetune --seed "$s" --skip-if-done --device cuda

        for m in "${METHODS[@]}"; do
            python scripts/02_train_correspondence.py \
                --config "$cfg" --method "$m" --seed "$s" \
                --skip-if-done --resume --device cuda
            python scripts/03_eval_zeroshot.py \
                --config "$cfg" \
                --ckpt "runs/corr/${b}/${m}/s${s}/best_unsup.pt" \
                --seed "$s" --device cuda
            python scripts/04_train_target_dqn.py \
                --config "$cfg" --mode transfer_finetune --method "$m" \
                --seed "$s" --skip-if-done --device cuda
        done
    done
done

# 2. Original Pong-Rot90 (NO rotation layer, up to 3 seeds: 0,1,2)
for s in "${SEEDS[@]}"; do
    if [ "$s" -le 2 ]; then
        cfg="configs/pong_rot90.yaml"
        python scripts/01_collect_target_data.py --config "$cfg" --seed "$s"
        for m in "${METHODS[@]}"; do
            python scripts/02_train_correspondence.py \
                --config "$cfg" --method "$m" --seed "$s" \
                --skip-if-done --resume --device cuda
            python scripts/03_eval_zeroshot.py \
                --config "$cfg" \
                --ckpt "runs/corr/pong_rot90/${m}/s${s}/best_unsup.pt" \
                --seed "$s" --device cuda
        done
    fi
done

# 3. Ablation A: L1 vs L2 vs SmoothL1 on L_M (Novotny Q2) on Pong-FlipClutter (3 seeds: 0,1,2)
for s in "${SEEDS[@]}"; do
    if [ "$s" -le 2 ]; then
        for norm in l1 l2 smooth_l1; do
            case "$norm" in
                l1) lm_w="200.0" ;;
                l2) lm_w="3000.0" ;;
                smooth_l1) lm_w="750.0" ;;
            esac
            out_dir="runs/ablation_a_norm/pong_flip_clutter/${norm}/s${s}"
            python scripts/02_train_correspondence.py \
                --config configs/pong_flip_clutter.yaml \
                --method full --seed "$s" --model-loss-norm "$norm" --lambda-m "$lm_w" \
                --out-dir "$out_dir" --skip-if-done --resume --device cuda
            python scripts/03_eval_zeroshot.py \
                --config configs/pong_flip_clutter.yaml \
                --ckpt "${out_dir}/best_unsup.pt" --seed "$s" --device cuda
        done
    fi
done

# 4. Ablation B: Expert vs Mixed M_S (Novotny Q3) on Breakout-Clutter (3 seeds: 0,1,2)
for s in "${SEEDS[@]}"; do
    if [ "$s" -le 2 ]; then
        for ep in 0.0 0.25 0.5; do
            out_dir="runs/ablation_b_replay/breakout_clutter/p_${ep}/s${s}"
            python scripts/02_train_correspondence.py \
                --config configs/breakout_clutter.yaml \
                --method full --seed "$s" --source-explore-prob "$ep" \
                --out-dir "$out_dir" --skip-if-done --resume --device cuda
            python scripts/03_eval_zeroshot.py \
                --config configs/breakout_clutter.yaml \
                --ckpt "${out_dir}/best_unsup.pt" --seed "$s" --device cuda
        done
    fi
done

python scripts/05_analyze_and_report.py
echo "Gate 2 complete for GPU ${GPU_ID} seeds [${SEEDS[*]}]."
