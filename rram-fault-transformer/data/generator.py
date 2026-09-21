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


def _morans_i(faulty: np.ndarray) -> float:
    """Moran's I of the faulty mask — same formula as the wafer stage.

    Every crossbar cell is live, so there is no mask term here; keeping the
    formula identical is what makes wafer-stage and RRAM-stage clustering
    numbers directly comparable.
    """
    f = faulty.astype(np.float64)
    dev = f - f.mean()
    den = (dev ** 2).sum()
    if den == 0:
        return 0.0
    num = (dev[:, :-1] * dev[:, 1:]).sum() + (dev[:-1, :] * dev[1:, :]).sum()
    rows, cols = f.shape
    return float((f.size / (rows * (cols - 1) + (rows - 1) * cols)) * (num / den))


def _sample_cell_types(rng: np.random.Generator, n: int) -> np.ndarray:
    """Bulk version of fault_models.sample_fault_type — same probability model.

    Per-cell Python calls cost ~10M iterations over a 10k-map set, so the same
    direction-then-family draw is done vectorised here.
    """
    w = config.FAULT_FAMILY_WEIGHTS
    positive = rng.random(n) < 0.5
    out = np.empty(n, dtype=np.int64)

    pos_fams = np.array([w["SA"], w["SW"], w["Deep"] * 0.5])
    neg_fams = np.array([w["FW"], w["Deep"] * 0.5])
    pos_pick = rng.choice(3, size=n, p=pos_fams / pos_fams.sum())
    neg_pick = rng.choice(2, size=n, p=neg_fams / neg_fams.sum())

    lv = np.array(list(config.SA_LEVEL_WEIGHTS.values()), dtype=np.float64)
    sa_level = rng.choice(len(lv), size=n, p=lv / lv.sum())
    idx = config.FAULT_TYPE_TO_IDX
    sa_codes = np.array([idx[f"SA{k}"] for k in config.SA_LEVEL_WEIGHTS])

    out[positive & (pos_pick == 0)] = 0  # placeholder, filled below
    sa_mask = positive & (pos_pick == 0)
    out[sa_mask] = sa_codes[sa_level[sa_mask]]
    out[positive & (pos_pick == 1)] = idx["SW_slow"]
    out[positive & (pos_pick == 2)] = idx["Deep0"]
    out[~positive & (neg_pick == 0)] = idx["SW_fast"]
    out[~positive & (neg_pick == 1)] = idx["Deep3"]
    return out


def generate_rram_map(size: int, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """One typed RRAM fault map with an honest defect rate.

    The fault budget is drawn once from the requested defect_rate and then
    *spent* on line defects, coupling pairs and single cells. The previous
    generator added coupling on top of an already-placed defect mask, so the
    produced rate overshot the requested one; here coupling is a type within
    the budget, not extra faults.
    """
    idx = config.FAULT_TYPE_TO_IDX
    n_cells = size * size
    rate = rng.uniform(*config.RRAM_DEFECT_RATE_RANGE)
    budget = int(round(rate * n_cells))

    fault_map = np.zeros((size, size), dtype=np.int64)
    taken = np.zeros((size, size), dtype=bool)
    n_line = 0

    # Whole-line opens/shorts: a failed wordline or bitline takes out its
    # entire row or column, which is the case remapping schemes struggle with.
    if rng.random() < config.RRAM_LINE_PROB and budget >= 2 * size:
        for _ in range(int(rng.integers(1, config.RRAM_MAX_LINES + 1))):
            if budget - n_line < size:
                break
            # Line opens vs shorts follow the same calibrated ratio as cell
            # faults; a different split here quietly drags the global SA1:SA0
            # away from the target, since one line contributes `size` cells.
            p_sa1 = config.SA1_SA0_TARGET_RATIO / (config.SA1_SA0_TARGET_RATIO + 1)
            code = idx["SA1"] if rng.random() < p_sa1 else idx["SA0"]
            if rng.random() < 0.5:
                r = int(rng.integers(0, size))
                fault_map[r, :], taken[r, :] = code, True
            else:
                c = int(rng.integers(0, size))
                fault_map[:, c], taken[:, c] = code, True
            n_line = int(taken.sum())

    # Sampled per map rather than fixed, so the set spans near-random through
    # strongly clustered instead of piling up around Moran's I 0.1.
    weights = _spatial_defect_probability_map(
        size, size, rng,
        num_clusters_range=config.RRAM_NUM_CLUSTERS_RANGE,
        sigma_range=(rng.uniform(*config.RRAM_CLUSTER_SIGMA_RANGE),) * 2,
        cluster_mix_weight=rng.uniform(*config.RRAM_CLUSTER_MIX_RANGE),
    ).ravel()
    weights[taken.ravel()] = 0.0
    remaining = max(budget - int(taken.sum()), 0)

    coupling_frac = rng.uniform(*config.RRAM_COUPLING_FRAC_RANGE)
    n_couple = min(int(round(coupling_frac * remaining)) // 2 * 2, remaining)
    n_single = remaining - n_couple

    # Coupling faults are bridges, so they are placed as adjacent pairs; a
    # probe later checks that they really do land next to each other.
    placed_couple = 0
    if n_couple >= 2 and weights.sum() > 0:
        # Only cells still free carry weight, so the shuffle is over those;
        # sampling over the whole grid would ask for more non-zero entries
        # than remain once line defects have claimed their rows and columns.
        candidates = np.flatnonzero(weights > 0)
        cw = weights[candidates]
        order = rng.choice(candidates, size=len(candidates), replace=False,
                           p=cw / cw.sum())
        for flat in order:
            if placed_couple >= n_couple:
                break
            i, j = divmod(int(flat), size)
            if taken[i, j]:
                continue
            nbrs = [(i + di, j + dj) for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0))
                    if 0 <= i + di < size and 0 <= j + dj < size
                    and not taken[i + di, j + dj]]
            if not nbrs:
                continue
            ni, nj = nbrs[int(rng.integers(0, len(nbrs)))]
            fault_map[i, j] = fault_map[ni, nj] = idx["Coupling"]
            taken[i, j] = taken[ni, nj] = True
            placed_couple += 2

    n_single += n_couple - placed_couple
    free = np.flatnonzero(~taken.ravel())
    n_single = min(n_single, len(free))
    if n_single > 0:
        # Weighted sampling alone cannot make a map strongly clustered: once
        # the budget exceeds the hotspot's area the picks necessarily spread,
        # which is why widening sigma/mix left Moran's I stuck near 0.1.
        # Taking the top-weighted cells instead fills a contiguous region, so
        # this fraction is a direct clustering knob.
        cluster_frac = rng.uniform(*config.RRAM_CLUSTER_FRAC_RANGE)
        n_clustered = int(round(cluster_frac * n_single))
        order = free[np.argsort(-weights[free], kind="stable")]
        clustered, pool = order[:n_clustered], order[n_clustered:]
        n_rand = min(n_single - n_clustered, len(pool))
        scattered = rng.choice(pool, size=n_rand, replace=False) if n_rand > 0 \
            else np.empty(0, dtype=int)
        pick = np.concatenate([clustered, scattered]).astype(int)
        fault_map.ravel()[pick] = _sample_cell_types(rng, len(pick))
        taken.ravel()[pick] = True

    faulty = fault_map != idx["none"]
    n_faulty = int(faulty.sum())
    share = (lambda *names: sum((fault_map == idx[n]).sum() for n in names) / n_faulty
             if n_faulty else 0.0)
    cond = np.array([
        n_faulty / n_cells,
        _morans_i(faulty),
        share("SA1"),
        share("Coupling"),
        n_line / n_faulty if n_faulty else 0.0,
        share("SW_slow", "SW_fast"),
        share("Deep0", "Deep3"),
    ], dtype=np.float32)
    return fault_map, {"requested_defect_rate": rate, "conditioning": cond}


def generate_rram_dataset(num_samples: int, size: int = config.RRAM_SIZE,
                          seed: int = config.RANDOM_SEED):
    """`num_samples` typed maps as (tokens (N, size*size) int8, cond (N, 7))."""
    rng = np.random.default_rng(seed)
    maps, conds, requested = [], [], []
    for _ in range(num_samples):
        m, meta = generate_rram_map(size, rng)
        maps.append(m.ravel().astype(np.int8))
        conds.append(meta["conditioning"])
        requested.append(meta["requested_defect_rate"])
    return (np.stack(maps), np.stack(conds).astype(np.float32),
            np.array(requested, dtype=np.float32))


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
