#!/usr/bin/env bash
set -euo pipefail

# Setup script for UTIA servers (lachtan, kasuar, emu, panda, kajman).
# Creates a dedicated ~/1-to-1/.venv and NEVER modifies ~/N-to-1/.venv.

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if ! command -v uv >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    elif [ -x "$HOME/.cargo/bin/uv" ]; then
        export PATH="$HOME/.cargo/bin:$PATH"
    else
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
fi

if [ -n "${PYTHON_BIN:-}" ] && "$PYTHON_BIN" -c "import ssl" >/dev/null 2>&1; then
    uv venv --python "$PYTHON_BIN" .venv
else
    uv python install 3.12
    uv venv --python 3.12 .venv
fi

source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e ".[dev]"

pytest -v

python -c "
import torch, ale_py, gymnasium as gym
gym.register_envs(ale_py)
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability(0)
    print(f'CUDA: True | {torch.cuda.get_device_name(0)} | cc={cc[0]}.{cc[1]}')
else:
    print('CUDA: False (CPU mode)')
"

echo "Checking read-only ~/N-to-1 source checkpoints:"
for f in \
    "../N-to-1/runs/atari_sources/pong/q_best.pt" \
    "../N-to-1/runs/atari_sources/pong/replay.npz" \
    "../N-to-1/runs/atari_wms/pong/world_model.pt" \
    "../N-to-1/runs/atari_sources/breakout/q_best.pt" \
    "../N-to-1/runs/atari_sources/breakout/replay.npz" \
    "../N-to-1/runs/atari_sources/breakout/replay_explore.npz" \
    "../N-to-1/runs/atari_wms/breakout/world_model.pt"; do
    if [ -f "$f" ]; then
        echo "  [OK] $f"
    else
        echo "  [MISSING] $f"
    fi
done
