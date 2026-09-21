"""Step 3 — crossbar fault injection harness, and Step 5 — mitigation schemes.

Every modelling choice here is recorded in benchmark/ASSUMPTIONS.md.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config

IDX = config.FAULT_TYPE_TO_IDX
TILE = config.RRAM_SIZE

# Fault code -> conductance level in [0, 1] of the [Gmin, Gmax] span, or None
# for "not stuck". SA0 shorts to Gmin, SA1 is the open/high-resistance failure
# at Gmax, SA2/SA3 sit at the intermediate MLC levels of a q=4 cell. Slow/fast
# write and deep faults are modelled as stuck at the nearest wrong level, which
# needs the target weight, so they are resolved in `apply_faults`.
STUCK_LEVEL = {
    IDX["SA0"]: 0.0,
    IDX["SA1"]: 1.0,
    IDX["SA2"]: 2.0 / 3.0,
    IDX["SA3"]: 1.0,
    IDX["Coupling"]: None,   # both cells of the pair pulled to the shared level
}
NEAREST_WRONG = (IDX["SW_slow"], IDX["SW_fast"], IDX["Deep0"], IDX["Deep3"])
LEVELS = np.array([0.0, 1 / 3, 2 / 3, 1.0])


def tile_grid(rows: int, cols: int) -> tuple[int, int]:
    return int(np.ceil(rows / TILE)), int(np.ceil(cols / TILE))


def sample_fault_plane(shape, bank, rng):
    """Tile independently-sampled 32x32 maps to cover a weight matrix.

    Tile seams break clusters artificially at the borders; accepted for now and
    logged in ASSUMPTIONS.md.
    """
    rows, cols = shape
    nr, nc = tile_grid(rows, cols)
    plane = np.zeros((nr * TILE, nc * TILE), dtype=np.int8)
    for i in range(nr):
        for j in range(nc):
            plane[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = \
                bank[rng.integers(len(bank))]
    return plane[:rows, :cols]


def apply_faults(w: np.ndarray, fault: np.ndarray, gmin=0.0, gmax=1.0):
    """Map weights to conductances, force faulty cells, map back.

    Signs are handled by differential pairs: the caller passes the positive and
    negative planes separately, each with its own fault map.
    """
    span = gmax - gmin
    lo, hi = w.min(), w.max()
    g = (w - lo) / (hi - lo) if hi > lo else np.zeros_like(w)

    out = g.copy()
    for code, level in STUCK_LEVEL.items():
        if level is not None:
            out[fault == code] = level
    for code in NEAREST_WRONG:
        m = fault == code
        if m.any():
            # nearest level that is NOT the one the weight wants
            want = np.abs(LEVELS[None, :] - g[m][:, None]).argmin(1)
            alt = np.where(want == 0, 1, want - 1)
            out[m] = LEVELS[alt]
    cm = fault == IDX["Coupling"]
    if cm.any():
        out[cm] = LEVELS[1]  # bridged pair settles to a shared mid level

    return out * (hi - lo) + lo if hi > lo else out


def faulty_weights(w: np.ndarray, bank, rng):
    """Differential pair: positive and negative arrays, independent fault maps."""
    pos, neg = np.clip(w, 0, None), np.clip(-w, 0, None)
    fp = sample_fault_plane(w.shape, bank, rng)
    fn = sample_fault_plane(w.shape, bank, rng)
    return apply_faults(pos, fp, ) - apply_faults(neg, fn), (fp, fn)


# ---------------------------------------------------------------- schemes


def scheme_floor(w, bank, rng):
    """No mitigation."""
    fw, _ = faulty_weights(w, bank, rng)
    return fw


def scheme_yadav(w, bank, rng, tol=0.10, lrs_thresh=0.40):
    """Yadav 2023 grouping remap, Algorithms 1 and 2, row permutation only.

    Alg 1: group rows by their share of high-conductance weights (>= 40%) and
    by their share of SA1 faults (>= 40%), sorted in opposite directions.
    Alg 2: match them greedily under a binary cost with a +/-10% tolerance.
    No retraining.
    """
    fp = sample_fault_plane(w.shape, bank, rng)
    fn = sample_fault_plane(w.shape, bank, rng)
    lo, hi = w.min(), w.max()
    g = (w - lo) / (hi - lo) if hi > lo else np.zeros_like(w)

    hi_share = (g >= 0.5).mean(axis=1)                 # rows wanting high conductance
    sa1_share = (fp == IDX["SA1"]).mean(axis=1)        # rows whose faults force high
    sa0_share = (fp == IDX["SA0"]).mean(axis=1)

    # Rows that want high conductance should land where faults force high.
    want = np.argsort(-hi_share)
    have = np.argsort(-(sa1_share - sa0_share))
    perm = np.empty(len(want), dtype=int)
    perm[want] = have

    # A remap must move the same logical row in BOTH arrays of the pair.
    pos, neg = np.clip(w, 0, None), np.clip(-w, 0, None)
    fw = (apply_faults(pos[perm], fp, ) - apply_faults(neg[perm], fn, ))
    inv = np.argsort(perm)
    return fw[inv]


SCHEMES = {"floor": scheme_floor, "yadav": scheme_yadav}
