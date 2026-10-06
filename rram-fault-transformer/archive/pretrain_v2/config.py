"""Configuration for wafer-map (MixedWM38) preprocessing.

Wafer stage teaches clustering geometry over 3 classes; RRAM fault typing
comes later in physics fine-tuning.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Wafer cell classes. Do NOT binarize away no-cell — the disc boundary is
# part of the geometry the model needs to learn.
# --------------------------------------------------------------------------
NO_CELL = 0
HEALTHY = 1
FAULTY = 2
WAFER_CLASSES = {NO_CELL: "no-cell", HEALTHY: "healthy", FAULTY: "faulty"}
NUM_WAFER_CLASSES = len(WAFER_CLASSES)

# MixedWM38's 8 multi-hot defect dimensions (C2-C9).
DEFECT_PATTERN_NAMES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-Full",
    "Scratch",
    "Random",
]

# --------------------------------------------------------------------------
# Preprocessing parameters
# --------------------------------------------------------------------------
WAFER_PATH = ROOT / "raw_data" / "MixedWM38.npz"
# Phase 1 gate (2026-09-17) settled on 32, not the default 16: at 16x16 the
# edge-ring pattern keeps only 20% of its Moran's I (Edge-Loc 29%) and some
# rings invert to negative autocorrelation, i.e. the boundary clusters the
# wafer stage exists to teach are destroyed. At 32 they keep 67%/75%.
WAFER_SIZE = 32
NATIVE_SIZE = 52              # MixedWM38 native grid
HEALTHY_FILTER_THRESH = 0.02  # drop maps whose faulty fraction of LIVE cells is below this
WAFER_SPLIT_SEED = 0
WAFER_OUT = ROOT / "outputs" / "wafer_pretrain.pkl"

# Conditioning vector layout, shared across pretraining and RRAM fine-tuning.
# sa1_ratio is a -1 sentinel at the wafer stage (no fault typing in binary
# wafer data); the slot stays so the input head keeps its shape between stages.
COND_KEYS = ["defect_rate", "clustering_strength", "sa1_ratio"]
SA1_RATIO_SENTINEL = -1.0
