"""Compare model-generated fault distributions against baselines."""

from __future__ import annotations

from typing import Sequence

import numpy as np

import config


def fault_type_distribution(fault_maps: Sequence[np.ndarray]) -> np.ndarray:
    """Normalized fault-type frequency vector (config.NUM_FAULT_TYPES,)
    pooled across a set of fault maps."""
    stacked = np.concatenate([m.reshape(-1) for m in fault_maps])
    counts = np.bincount(stacked, minlength=config.NUM_FAULT_TYPES).astype(np.float64)
    return counts / counts.sum()


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
    """KL(p || q), both normalized distributions over fault types."""
    p = p + eps
    q = q + eps
    return float(np.sum(p * np.log(p / q)))


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def spatial_autocorrelation(fault_map: np.ndarray) -> float:
    """Moran's I-style spatial autocorrelation of the faulty/healthy binary
    mask, using 4-connected adjacency. Positive = faults cluster spatially,
    ~0 = spatially random, negative = faults spread apart (checkerboard-like).
    """
    faulty = (fault_map != config.FAULT_TYPE_TO_IDX["none"]).astype(np.float64)
    n = faulty.size
    mean = faulty.mean()
    deviations = faulty - mean

    numerator = 0.0
    weight_sum = 0
    rows, cols = faulty.shape
    for i in range(rows):
        for j in range(cols):
            for di, dj in ((0, 1), (1, 0)):
                ni, nj = i + di, j + dj
                if ni < rows and nj < cols:
                    numerator += deviations[i, j] * deviations[ni, nj]
                    weight_sum += 1

    denominator = (deviations ** 2).sum()
    if denominator == 0 or weight_sum == 0:
        return float("nan")

    return float((n / weight_sum) * (numerator / denominator))


def compare_distributions(
    generated_maps: Sequence[np.ndarray],
    baseline_maps: Sequence[np.ndarray],
    reference_maps: Sequence[np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compare `generated_maps` (model output) against a `baseline_maps`
    (e.g. random uniform injection) and `reference_maps` (physics-based
    synthetic ground truth from data/generator.py), on fault-type
    distribution divergence and spatial clustering.

    Returns a dict of {'vs_baseline': {...}, 'vs_reference': {...}}.
    """
    gen_dist = fault_type_distribution(generated_maps)
    base_dist = fault_type_distribution(baseline_maps)
    ref_dist = fault_type_distribution(reference_maps)

    gen_autocorr = np.mean([spatial_autocorrelation(m) for m in generated_maps])
    base_autocorr = np.mean([spatial_autocorrelation(m) for m in baseline_maps])
    ref_autocorr = np.mean([spatial_autocorrelation(m) for m in reference_maps])

    return {
        "vs_baseline": {
            "kl_divergence": kl_divergence(gen_dist, base_dist),
            "total_variation": total_variation_distance(gen_dist, base_dist),
            "generated_spatial_autocorr": float(gen_autocorr),
            "baseline_spatial_autocorr": float(base_autocorr),
        },
        "vs_reference": {
            "kl_divergence": kl_divergence(gen_dist, ref_dist),
            "total_variation": total_variation_distance(gen_dist, ref_dist),
            "generated_spatial_autocorr": float(gen_autocorr),
            "reference_spatial_autocorr": float(ref_autocorr),
        },
    }
