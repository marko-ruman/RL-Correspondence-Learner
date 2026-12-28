#!/usr/bin/env bash
set -euo pipefail

# Gate 2: Frozen 5-seed sweeps (breakout_clutter + pong_clutter_contrast)
#         + Ablation A (L1 vs L2 vs SmoothL1 on L_M, Novotny Q2)
#         + Ablation B (expert vs mixed M_S, Novotny Q3)
#         + Bonus pong_flip_clutter clutter-removal fine-tuning speedup.
#
# Usage: bash scripts/utia_gate2_full_sweeps.sh [GPU_ID] [SEED_LIST]
# Example (1 seed per GPU across all 5 UTIA GPUs):
#   lachtan GPU 0: bash scripts/utia_gate2_full_sweeps.sh 0 "0"
#   lachtan GPU 1: bash scripts/utia_gate2_full_sweeps.sh 1 "1"
#   kasuar  GPU 0: bash scripts/utia_gate2_full_sweeps.sh 0 "2"
#   kasuar  GPU 1: bash scripts/utia_gate2_full_sweeps.sh 1 "3"
#   emu     GPU 0: bash scripts/utia_gate2_full_sweeps.sh 0 "4"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source .venv/bin/activate

GPU_ID="${1:-0}"
SEED_STR="${2:-0 1 2 3 4}"
read -r -a SEEDS <<< "$SEED_STR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
mkdir -p logs

MAIN_BENCHES=("breakout_clutter" "pong_clutter_contrast")
METHODS=("cyclegan" "q_only" "m_only" "full")

eval_if_missing() {
    local cfg="$1"
    local ckpt="$2"
    local seed="$3"
    local out_json="$(dirname "$ckpt")/zeroshot_eval.json"
    if [ -f "$out_json" ]; then
        echo "[skip] Already evaluated: ${out_json}"
    else
        python scripts/03_eval_zeroshot.py --config "$cfg" --ckpt "$ckpt" --seed "$seed" --device cuda
    fi
}

echo "=== Gate 2 Full Sweeps on GPU ${GPU_ID} | seeds: ${SEEDS[*]} ==="

# 1A. Main 5-seed benchmarks: GAN training + zero-shot evaluation first
for s in "${SEEDS[@]}"; do
    for b in "${MAIN_BENCHES[@]}"; do
        cfg="configs/${b}.yaml"
        echo "--- [Main 1A: GANs + zero-shot] ${b} | seed=${s} ---"
        python scripts/01_collect_target_data.py --config "$cfg" --seed "$s"

        if [ ! -f "runs/zeroshot/${b}/direct_qs_s${s}.json" ]; then
            python scripts/03_eval_zeroshot.py --config "$cfg" --direct-qs --seed "$s" --device cuda
        fi

        for m in "${METHODS[@]}"; do
            python scripts/02_train_correspondence.py \
                --config "$cfg" --method "$m" --seed "$s" \
                --skip-if-done --resume --device cuda
            eval_if_missing "$cfg" "runs/corr/${b}/${m}/s${s}/best_unsup.pt" "$s"
        done

        if [ "$s" -eq 0 ]; then
            python scripts/03_eval_zeroshot.py --config "$cfg" --build-grid --seed 0 --device cuda
        fi
    done
done

# 1B. Main 5-seed benchmarks: DQN baselines + transfer fine-tuning (incl. |M_T| offset)
for s in "${SEEDS[@]}"; do
    for b in "${MAIN_BENCHES[@]}"; do
        cfg="configs/${b}.yaml"
        echo "--- [Main 1B: Target DQN + transfer fine-tune] ${b} | seed=${s} ---"
        python scripts/04_train_target_dqn.py --config "$cfg" --mode scratch --seed "$s" --skip-if-done --device cuda
        python scripts/04_train_target_dqn.py --config "$cfg" --mode naive_finetune --seed "$s" --skip-if-done --device cuda

        for m in "${METHODS[@]}"; do
            python scripts/04_train_target_dqn.py \
                --config "$cfg" --mode transfer_finetune --method "$m" \
                --seed "$s" --skip-if-done --device cuda
        done
    done
done

# 2. Ablation A: L1 vs L2 vs SmoothL1 on L_M (Novotny Q2) on breakout_clutter (seeds 0,1,2)
for s in "${SEEDS[@]}"; do
    if [ "$s" -le 2 ]; then
        for norm in l1 l2 smooth_l1; do
            case "$norm" in
                l1) lm_w="5.0" ;;
                l2) lm_w="100.0" ;;
                smooth_l1) lm_w="10.0" ;;
            esac
            out_dir="runs/ablation_a_norm/breakout_clutter/${norm}/s${s}"
            echo "--- [Ablation A] breakout_clutter | norm=${norm} (lambda_m=${lm_w}) | seed=${s} ---"
            python scripts/02_train_correspondence.py \
                --config configs/breakout_clutter.yaml \
                --method full --seed "$s" --model-loss-norm "$norm" --lambda-m "$lm_w" \
                --out-dir "$out_dir" --skip-if-done --resume --device cuda
            eval_if_missing configs/breakout_clutter.yaml "${out_dir}/best_unsup.pt" "$s"
        done
    fi
done

# 3. Ablation B: Expert vs Mixed M_S (Novotny Q3) on breakout_clutter (seeds 0,1,2)
for s in "${SEEDS[@]}"; do
    if [ "$s" -le 2 ]; then
        for ep in 0.0 0.25 0.5; do
            out_dir="runs/ablation_b_replay/breakout_clutter/p_${ep}/s${s}"
            echo "--- [Ablation B] breakout_clutter | explore_prob=${ep} | seed=${s} ---"
            python scripts/02_train_correspondence.py \
                --config configs/breakout_clutter.yaml \
                --method full --seed "$s" --source-explore-prob "$ep" \
                --out-dir "$out_dir" --skip-if-done --resume --device cuda
            eval_if_missing configs/breakout_clutter.yaml "${out_dir}/best_unsup.pt" "$s"
        done
    fi
done

# 4. Bonus: pong_flip_clutter clutter-removal fine-tuning speedup (seeds 0,1,2)
for s in "${SEEDS[@]}"; do
    if [ "$s" -le 2 ]; then
        cfg="configs/pong_flip_clutter.yaml"
        echo "--- [Bonus] pong_flip_clutter | seed=${s} ---"
        python scripts/01_collect_target_data.py --config "$cfg" --seed "$s"
        python scripts/04_train_target_dqn.py --config "$cfg" --mode scratch --seed "$s" --skip-if-done --device cuda
        python scripts/04_train_target_dqn.py --config "$cfg" --mode naive_finetune --seed "$s" --skip-if-done --device cuda
        python scripts/02_train_correspondence.py \
            --config "$cfg" --method full --seed "$s" \
            --skip-if-done --resume --device cuda
        eval_if_missing "$cfg" "runs/corr/pong_flip_clutter/full/s${s}/best_unsup.pt" "$s"
        python scripts/04_train_target_dqn.py \
            --config "$cfg" --mode transfer_finetune --method full \
            --seed "$s" --skip-if-done --device cuda
    fi
done

echo "Gate 2 complete for GPU ${GPU_ID} seeds [${SEEDS[*]}]."
echo "Once all 5 GPUs finish, run: python scripts/05_analyze_and_report.py"
