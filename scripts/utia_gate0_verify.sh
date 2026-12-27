#!/usr/bin/env bash
set -euo pipefail

# Gate 0 verification on UTIA using real read-only ~/N-to-1 checkpoints.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
source .venv/bin/activate

GPU_ID="${1:-0}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

echo "=== Running Gate 0 on GPU ${GPU_ID} ==="
pytest -v
python scripts/00_verify_gate0.py --real-checkpoints --out-dir reports/gate0 --device cuda
echo "Gate 0 complete. Inspect reports/gate0/gate0_results.json and reports/gate0/shift_sanity_strips.png"
