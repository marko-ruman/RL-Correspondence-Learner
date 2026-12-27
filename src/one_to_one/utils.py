"""Shared seeding, device, AMP precision, and config helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_amp_dtype(device: torch.device, requested: str = "auto") -> tuple[torch.dtype | None, bool]:
    """Select AMP autocast dtype and whether GradScaler is needed.

    - Ampere+ (cc >= 8.0, e.g. RTX 4070 / A5000 / L40S): bf16, no GradScaler.
    - Turing (cc == 7.5, e.g. RTX 2080 Ti): fp16 + GradScaler.
    - CPU or explicit fp32: disabled.
    """
    req = requested.lower()
    if req in ("fp32", "none", "off") or device.type != "cuda":
        return None, False
    if req == "bf16":
        return torch.bfloat16, False
    if req == "fp16":
        return torch.float16, True
    major, minor = torch.cuda.get_device_capability(device)
    if major >= 8:
        return torch.bfloat16, False
    if (major, minor) >= (7, 5):
        return torch.float16, True
    return None, False


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_git_commit() -> str:
    import subprocess

    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"
