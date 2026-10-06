"""Synthetic fault distribution generator.

Core of the data pipeline: turns a physical-parameter conditioning vector
into a spatially-correlated fault map, using the per-cell fault-type model
in data/fault_models.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

import config
from data.crossbar import Crossbar
from data.fault_models import sample_fault_type


@dataclass
class FaultDistribution:
    """A generated fault map plus the parameters that produced it."""

    fault_map: np.ndarray  # (rows, cols) int64 fault-type codes
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def rows(self) -> int:
        return self.fault_map.shape[0]

    @property
    def cols(self) -> int:
        return self.fault_map.shape[1]

    def conditioning_vector(self) -> np.ndarray:
        """[rows, cols, defect_rate, length_var, area_var, doping_var,
        bridge_prob], matching config.NUM_COND_PARAMS ordering."""
        m = self.metadata
        return np.array(
            [
                self.rows,
                self.cols,
                m["defect_rate"],
                m["length_var"],
                m["area_var"],
                m["doping_var"],
                m["bridge_prob"],
            ],
            dtype=np.float32,
        )


def _spatial_defect_probability_map(
    rows: int,
    cols: int,
    rng: np.random.Generator,
    num_clusters_range: tuple[int, int] = config.NUM_DEFECT_CLUSTERS_RANGE,
    sigma_range: tuple[float, float] = config.CLUSTER_SIGMA_RANGE,
    cluster_mix_weight: float = config.CLUSTER_MIX_WEIGHT,
    edge_multiplier: float = config.EDGE_DEFECT_MULTIPLIER,
) -> np.ndarray:
    """Relative (unnormalized) per-cell defect likelihood.

    Fabrication defects cluster spatially rather than landing i.i.d., so
    this mixes a uniform background with a small number of 2D Gaussian
    "hotspots", then boosts edge/corner cells (die-edge effects).
    """

    ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")

    uniform_component = np.ones((rows, cols), dtype=np.float64)

    num_clusters = rng.integers(num_clusters_range[0], num_clusters_range[1] + 1)
    cluster_component = np.zeros((rows, cols), dtype=np.float64)
    for _ in range(num_clusters):
        center_i = rng.uniform(0, rows - 1)
        center_j = rng.uniform(0, cols - 1)
        sigma = rng.uniform(*sigma_range)
        cluster_component += np.exp(
            -((ii - center_i) ** 2 + (jj - center_j) ** 2) / (2 * sigma ** 2)
        )
    if num_clusters > 0 and cluster_component.max() > 0:
        cluster_component /= cluster_component.max()

    weight_map = (
        (1 - cluster_mix_weight) * uniform_component
        + cluster_mix_weight * cluster_component
    )

    is_edge = (ii == 0) | (ii == rows - 1) | (jj == 0) | (jj == cols - 1)
    weight_map = np.where(is_edge, weight_map * edge_multiplier, weight_map)

    return weight_map


def generate_fault_distribution(
    rows: int,
    cols: int,
    defect_rate: float,
    length_var: float,
    area_var: float,
    doping_var: float,
    bridge_prob: float,
    seed: Optional[int] = None,
) -> FaultDistribution:
    """Generate one physically-plausible fault distribution.

    Args:
        rows, cols: crossbar dimensions.
        defect_rate: target overall fraction of defective cells (0.01-0.20).
        length_var, area_var, doping_var: magnitude of physical parameter
            variation (0-0.10) driving fault-type selection.
        bridge_prob: probability of a coupling (bridge) defect per
            adjacent cell pair.
        seed: RNG seed for reproducibility. If None, generation is
            nondeterministic.

    Returns:
        FaultDistribution with the (rows, cols) fault-type-code map and
        the generating metadata attached.
    """

    rng = np.random.default_rng(seed)
    crossbar = Crossbar(rows, cols)

    # 1. Spatially-correlated per-cell defect probability, rescaled so the
    #    expected number of defective cells matches defect_rate.
    weight_map = _spatial_defect_probability_map(rows, cols, rng)
    target_count = defect_rate * rows * cols
    scale = target_count / weight_map.sum() if weight_map.sum() > 0 else 0.0
    prob_map = np.clip(weight_map * scale, 0.0, 1.0)

    defect_mask = rng.random((rows, cols)) < prob_map

    # 2. Per-cell fault type, driven by signed length/doping variation
    #    sampled around the requested magnitudes. area_var biases the
    #    open-vs-short character of SA faults but SA0 vs SA1-3 is already
    #    handled inside sample_fault_type via config.SA_LEVEL_WEIGHTS, so
    #    it's folded into the direction noise here.
    for i in range(rows):
        for j in range(cols):
            if not defect_mask[i, j]:
                continue
            local_length = rng.normal(0.0, max(length_var, 1e-6))
            local_doping = rng.normal(0.0, max(doping_var, 1e-6))
            local_length += rng.normal(0.0, max(area_var, 1e-6)) * 0.5
            fault_name = sample_fault_type(rng, local_length, local_doping)
            crossbar.inject_fault(i, j, fault_name)

    # 3. Structure-level coupling (bridge) faults between adjacent cells.
    for aggressor, victim in crossbar.adjacent_pairs():
        if rng.random() < bridge_prob:
            crossbar.inject_coupling(aggressor, victim)

    fault_map = crossbar.fault_matrix()
    metadata = {
        "defect_rate": defect_rate,
        "length_var": length_var,
        "area_var": area_var,
        "doping_var": doping_var,
        "bridge_prob": bridge_prob,
        "seed": seed,
        "actual_defect_rate": crossbar.defect_rate(),
    }
    return FaultDistribution(fault_map=fault_map, metadata=metadata)


def generate_dataset(
    num_samples: int,
    rows: int = config.CROSSBAR_ROWS,
    cols: int = config.CROSSBAR_COLS,
    defect_rate_range: tuple[float, float] = config.DEFECT_RATE_RANGE,
    param_var_range: tuple[float, float] = config.PARAM_VAR_RANGE,
    bridge_prob_range: tuple[float, float] = config.BRIDGE_PROB_RANGE,
    seed: int = config.RANDOM_SEED,
) -> list[FaultDistribution]:
    """Generate `num_samples` fault distributions with randomly sampled
    physical parameters (within the given ranges), deterministic given
    `seed`."""

    rng = np.random.default_rng(seed)
    dataset = []
    for k in range(num_samples):
        sample_seed = int(rng.integers(0, 2 ** 31 - 1))
        params = dict(
            defect_rate=rng.uniform(*defect_rate_range),
            length_var=rng.uniform(*param_var_range),
            area_var=rng.uniform(*param_var_range),
            doping_var=rng.uniform(*param_var_range),
            bridge_prob=rng.uniform(*bridge_prob_range),
        )
        dataset.append(
            generate_fault_distribution(
                rows=rows, cols=cols, seed=sample_seed, **params
            )
        )
    return dataset
