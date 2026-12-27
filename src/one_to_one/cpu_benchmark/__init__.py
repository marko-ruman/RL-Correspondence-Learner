"""CPU-only exact-oracle low-dimensional verification suite for Paper E / Thesis Pillar 2."""

from .mlp_cyclegan import (
    ABLATION_PRESETS,
    BottleneckMLPGenerator,
    MLPTrainConfig,
    MLPRLCycleGANTrainer,
    SNMLPDiscriminator,
)
from .planar_mdp import PlanarSymClutterMDP

__all__ = [
    "ABLATION_PRESETS",
    "BottleneckMLPGenerator",
    "MLPTrainConfig",
    "MLPRLCycleGANTrainer",
    "PlanarSymClutterMDP",
    "SNMLPDiscriminator",
]
