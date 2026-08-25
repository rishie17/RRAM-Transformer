"""PyTorch Dataset for the fault distribution transformer."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

import config
from data.generator import FaultDistribution


# Conditioning vector normalization. rows/cols are normalized by a nominal
# max crossbar size; the physical parameters are normalized by their
# configured sampling ranges.
_ROWS_COLS_NORM = 128.0


def normalize_conditioning(vec: np.ndarray) -> np.ndarray:
    """Normalize a raw [rows, cols, defect_rate, length_var, area_var,
    doping_var, bridge_prob] vector to roughly [0, 1] scale."""
    rows, cols, defect_rate, length_var, area_var, doping_var, bridge_prob = vec
    dr_lo, dr_hi = config.DEFECT_RATE_RANGE
    pv_lo, pv_hi = config.PARAM_VAR_RANGE
    bp_lo, bp_hi = config.BRIDGE_PROB_RANGE
    return np.array(
        [
            rows / _ROWS_COLS_NORM,
            cols / _ROWS_COLS_NORM,
            (defect_rate - dr_lo) / (dr_hi - dr_lo),
            (length_var - pv_lo) / (pv_hi - pv_lo),
            (area_var - pv_lo) / (pv_hi - pv_lo),
            (doping_var - pv_lo) / (pv_hi - pv_lo),
            (bridge_prob - bp_lo) / max(bp_hi - bp_lo, 1e-8),
        ],
        dtype=np.float32,
    )


def _rot90_map(fault_map: np.ndarray, k: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(fault_map, k=k))


def _flip_map(fault_map: np.ndarray, axis: int) -> np.ndarray:
    return np.ascontiguousarray(np.flip(fault_map, axis=axis))


class FaultDistributionDataset(Dataset):
    """Wraps a list of FaultDistribution samples for autoregressive
    fault-map generation.

    Each item is:
        conditioning: FloatTensor (config.NUM_COND_PARAMS,) normalized
        target: LongTensor (rows*cols,) flattened fault-type codes, row-major

    Faults are spatially symmetric under rotation/reflection of the
    crossbar, so when `augment=True` a random dihedral transform (0/90/
    180/270 rotation, optional flip) is applied per __getitem__ call.
    Requires square crossbars to keep the flattened target length constant.
    """

    def __init__(
        self,
        samples: Sequence[FaultDistribution],
        augment: bool = False,
        rng_seed: Optional[int] = None,
    ):
        self.samples = list(samples)
        self.augment = augment
        self._rng = np.random.default_rng(rng_seed)
        if augment:
            rows = {s.rows for s in self.samples}
            cols = {s.cols for s in self.samples}
            if len(rows | cols) > 1:
                raise ValueError(
                    "augment=True requires all samples to share one square "
                    "crossbar shape (rotation would otherwise change the "
                    "flattened sequence length)"
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        fault_map = sample.fault_map

        if self.augment:
            k = int(self._rng.integers(0, 4))
            fault_map = _rot90_map(fault_map, k)
            if self._rng.random() < 0.5:
                fault_map = _flip_map(fault_map, axis=1)

        conditioning = normalize_conditioning(sample.conditioning_vector())
        target = fault_map.reshape(-1).astype(np.int64)

        return {
            "conditioning": torch.from_numpy(conditioning),
            "target": torch.from_numpy(target),
            "rows": sample.rows,
            "cols": sample.cols,
        }


def split_dataset(
    samples: Sequence[FaultDistribution],
    split: tuple[float, float, float] = config.TRAIN_VAL_TEST_SPLIT,
    seed: int = config.RANDOM_SEED,
) -> tuple[list[FaultDistribution], list[FaultDistribution], list[FaultDistribution]]:
    """Shuffle and split samples into train/val/test lists per `split`
    fractions (must sum to 1.0)."""
    if abs(sum(split) - 1.0) > 1e-6:
        raise ValueError(f"split fractions must sum to 1.0, got {split}")

    samples = list(samples)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))

    n = len(samples)
    n_train = int(round(split[0] * n))
    n_val = int(round(split[1] * n))

    train_idx = order[:n_train]
    val_idx = order[n_train : n_train + n_val]
    test_idx = order[n_train + n_val :]

    train = [samples[i] for i in train_idx]
    val = [samples[i] for i in val_idx]
    test = [samples[i] for i in test_idx]
    return train, val, test
