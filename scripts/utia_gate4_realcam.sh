#!/usr/bin/env bash
set -euo pipefail

# Gate 4: "Real camera" sim-to-real.
#   Source : frozen vector Q_S / F_S of Pendulum-v1 (IDENTICAL bundle as pendulum_rot90)
#   Target : raw pixels from an uncalibrated camera looking at the pendulum in front of a REAL
#            natural photograph (camera roll 90 deg +- tilt, zoom, shift, defocus, sensor noise;
#            "hard" additionally changes the exposure every episode). Seed == different photo + pose.
#
# Usage: bash scripts/utia_gate4_realcam.sh GPU_ID "SEEDS" TASK
# Example:
#   emu    : bash scripts/utia_gate4_realcam.sh 0 "0 1 2 3 4" pendulum_realcam
#   kasuar : bash scripts/utia_gate4_realcam.sh 1 "0 1 2 3 4" pendulum_realcam_hard
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source .venv/bin/activate

GPU_ID="${1:-0}"
SEED_STR="${2:-0 1 2 3 4}"
TASK="${3:-pendulum_realcam}"
read -r -a SEEDS <<< "$SEED_STR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export SDL_VIDEODRIVER=dummy
mkdir -p logs

python scripts/08_fetch_real_backgrounds.py

echo "=== Gate 4 | ${TASK} | GPU ${GPU_ID} | seeds: ${SEEDS[*]} ==="
python scripts/07_run_cross_modal.py \
    --task "$TASK" --seeds "${SEEDS[@]}" \
    --methods cyclegan q_only m_only full \
    --steps 4000 --lambda-cyc-t 5.0 --lambda-coral 50.0 --lambda-m 50.0 \
    --device cuda --skip-if-done \
    --reuse-source-from runs/cross_modal/pendulum_rot90/source
echo "Gate 4 ${TASK} complete."
