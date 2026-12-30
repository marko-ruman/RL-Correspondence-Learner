#!/usr/bin/env bash
set -euo pipefail

# Gate 5 Overnight 5-GPU Orchestrator (disjoint seeds -> zero NFS write conflicts)
#
# Finishes in ~7-8 hours overnight across 5 GPUs:
#   - pendulum_diffphys_realcam : 5 seeds (s0..s4) x 4 methods (Slot 0)
#   - breakout_diff1_clutter    : 5 seeds (s0..s4) x full apples-to-apples suite (Slots 0..4)
#   - breakout_clutter          : 5 extra seeds (s5..s9) -> brings main Atari benchmark to n=10!
#
# Usage: bash scripts/utia_gate5_overnight.sh <SLOT 0..4> <GPU_ID>
#   lachtan GPU 0 : bash scripts/utia_gate5_overnight.sh 0 0
#   lachtan GPU 1 : bash scripts/utia_gate5_overnight.sh 1 1
#   kasuar  GPU 0 : bash scripts/utia_gate5_overnight.sh 2 0
#   kasuar  GPU 1 : bash scripts/utia_gate5_overnight.sh 3 1
#   emu     GPU 0 : bash scripts/utia_gate5_overnight.sh 4 0
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source .venv/bin/activate

SLOT="${1:?Usage: bash scripts/utia_gate5_overnight.sh <SLOT 0..4> <GPU_ID>}"
GPU_ID="${2:-0}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export SDL_VIDEODRIVER=dummy
mkdir -p logs

run_atari_seed() {
    local b="$1"
    local s="$2"
    local cfg="configs/${b}.yaml"
    echo "============================================================"
    echo "[Slot ${SLOT} | GPU ${GPU_ID}] Starting ${b} seed=${s} ($(date))"
    echo "============================================================"

    python scripts/01_collect_target_data.py --config "$cfg" --seed "$s"
    if [ ! -f "runs/zeroshot/${b}/direct_qs_s${s}.json" ]; then
        python scripts/03_eval_zeroshot.py --config "$cfg" --direct-qs --seed "$s" --device cuda
    fi

    # Phase A: All 4 GAN objectives + strictly unsupervised zero-shot evaluation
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

    # Phase B: All 6 fine-tuning trajectories (honest |M_T| offset)
    python scripts/04_train_target_dqn.py --config "$cfg" --mode scratch --seed "$s" --skip-if-done --device cuda
    python scripts/04_train_target_dqn.py --config "$cfg" --mode naive_finetune --seed "$s" --skip-if-done --device cuda
    for m in cyclegan q_only m_only full; do
        python scripts/04_train_target_dqn.py \
            --config "$cfg" --mode transfer_finetune --method "$m" \
            --seed "$s" --skip-if-done --device cuda
    done

    echo "[Slot ${SLOT} | GPU ${GPU_ID}] Finished ${b} seed=${s} ($(date))"
}

case "$SLOT" in
    0)
        # 1. Cross-physics real-photo Pendulum (all 5 seeds, ~50 min on A5000)
        python scripts/08_fetch_real_backgrounds.py
        echo "=== [Slot 0 | GPU ${GPU_ID}] pendulum_diffphys_realcam (s0..s4) ==="
        python scripts/07_run_cross_modal.py \
            --task pendulum_diffphys_realcam --seeds 0 1 2 3 4 \
            --methods cyclegan q_only m_only full \
            --steps 4000 --lambda-cyc-t 5.0 --lambda-coral 50.0 --lambda-m 50.0 \
            --device cuda --skip-if-done \
            --reuse-source-from runs/cross_modal/pendulum_rot90/source
        # 2. Harder ALE Breakout + clutter (seed 0) & Breakout-Clutter expansion (seed 5)
        run_atari_seed breakout_diff1_clutter 0
        run_atari_seed breakout_clutter 5
        ;;
    1)
        run_atari_seed breakout_diff1_clutter 1
        run_atari_seed breakout_clutter 6
        ;;
    2)
        run_atari_seed breakout_diff1_clutter 2
        run_atari_seed breakout_clutter 7
        ;;
    3)
        run_atari_seed breakout_diff1_clutter 3
        run_atari_seed breakout_clutter 8
        ;;
    4)
        run_atari_seed breakout_diff1_clutter 4
        run_atari_seed breakout_clutter 9
        ;;
    *)
        echo "Invalid SLOT=${SLOT}; expected 0, 1, 2, 3, or 4" >&2
        exit 1
        ;;
esac

echo "=== GATE 5 OVERNIGHT SLOT ${SLOT} COMPLETE ($(date)) ==="
