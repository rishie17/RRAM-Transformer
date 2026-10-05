"""Strengthen E4 — can the parametric simulator be steered like the generator?

Pre-registered (written before any result existed):
  Simulator = data/generator.py:generate_rram_map with defect rate pinned to 0.10.
  Grid: the two parameters that set its spatial structure,
    cluster_frac (share of single-cell faults placed contiguously) in linspace(0, 1, 6)
    sigma        (hotspot Gaussian width, cells)                  in linspace(1, 7, 6)
  every other parameter left at its default sampled range. 100 maps per setting.
  (a) max |produced dr - 0.10| over settings, and the produced Moran's I range.
  (b) per target I in {0.0, 0.1, 0.2, 0.3, 0.4}: number of the 36 grid settings
      whose mean I is within +-0.02 and within +-0.002.
  1-D lookup test: take the sigma row whose mean I is monotone non-decreasing in
  cluster_frac and spans all five targets (widest span if several). Invert it by
  linear interpolation, generate one fresh 100-map batch per target at the
  interpolated setting, and report hit/miss at +-0.02 and +-0.002. If no row is
  monotone and spanning, report the unreachable targets instead.

python -m benchmark.sim_controllability
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark.sampling import NONE_IDX, morans_i
from data.generator import generate_rram_map
from paper.numbers import put

FRACS = np.linspace(0.0, 1.0, 6)
SIGMAS = np.linspace(1.0, 7.0, 6)
TARGETS = [0.0, 0.1, 0.2, 0.3, 0.4]
N, DR, SIZE = 100, 0.10, config.RRAM_SIZE


def run(frac, sigma, seed):
    saved = (config.RRAM_DEFECT_RATE_RANGE, config.RRAM_CLUSTER_FRAC_RANGE,
             config.RRAM_CLUSTER_SIGMA_RANGE)
    config.RRAM_DEFECT_RATE_RANGE = (DR, DR)
    config.RRAM_CLUSTER_FRAC_RANGE = (frac, frac)
    config.RRAM_CLUSTER_SIGMA_RANGE = (sigma, sigma)
    try:
        rng = np.random.default_rng(seed)
        f = np.stack([generate_rram_map(SIZE, rng)[0] for _ in range(N)]) != NONE_IDX
    finally:
        (config.RRAM_DEFECT_RATE_RANGE, config.RRAM_CLUSTER_FRAC_RANGE,
         config.RRAM_CLUSTER_SIGMA_RANGE) = saved
    I = np.array([morans_i(m) for m in f])
    return float(f.mean()), float(np.nanmean(I)), float(np.nanstd(I, ddof=1))


def main() -> None:
    dr = np.zeros((len(SIGMAS), len(FRACS)))
    mi, sd = np.zeros_like(dr), np.zeros_like(dr)
    for i, s in enumerate(SIGMAS):
        for j, fr in enumerate(FRACS):
            dr[i, j], mi[i, j], sd[i, j] = run(fr, s, seed=1000 * i + j)
        print(f"sigma {s:.1f}: I " + " ".join(f"{v:.3f}" for v in mi[i]), flush=True)

    print("\nproduced defect rate: " + f"{dr.min():.5f} .. {dr.max():.5f}; "
          f"max |dr - 0.10| = {np.abs(dr - DR).max():.5f}")
    print(f"produced I over grid: {mi.min():.4f} .. {mi.max():.4f}")
    counts = {t: {"within_0.02": int((np.abs(mi - t) <= 0.02).sum()),
                  "within_0.002": int((np.abs(mi - t) <= 0.002).sum())} for t in TARGETS}
    for t, c in counts.items():
        print(f"target I {t:.1f}: {c['within_0.02']}/36 settings within 0.02, "
              f"{c['within_0.002']}/36 within 0.002")

    ok = [i for i in range(len(SIGMAS)) if np.all(np.diff(mi[i]) >= 0)
          and mi[i, 0] <= min(TARGETS) and mi[i, -1] >= max(TARGETS)]
    lookup = None
    if ok:
        i = max(ok, key=lambda k: mi[k, -1] - mi[k, 0])
        lookup = {"sigma": float(SIGMAS[i]), "targets": {}}
        print(f"\n1-D lookup on sigma {SIGMAS[i]:.1f} row")
        for n, t in enumerate(TARGETS):
            fr = float(np.interp(t, mi[i], FRACS))
            d, m, s_ = run(fr, SIGMAS[i], seed=99_000 + n)
            lookup["targets"][str(t)] = {"cluster_frac": fr, "produced_I": m, "sd_I": s_,
                                         "produced_dr": d, "hit_0.02": abs(m - t) <= 0.02,
                                         "hit_0.002": abs(m - t) <= 0.002}
            print(f"  target {t:.1f}: frac {fr:.3f} -> I {m:.4f} (sd {s_:.3f}), dr {d:.5f}  "
                  f"hit +-0.02 {abs(m - t) <= 0.02}, +-0.002 {abs(m - t) <= 0.002}")
    else:
        mono = [float(SIGMAS[i]) for i in range(len(SIGMAS)) if np.all(np.diff(mi[i]) >= 0)]
        print(f"\nno monotone row spans all targets; monotone rows: {mono}")

    put("sim_control.grid", {"fracs": FRACS.tolist(), "sigmas": SIGMAS.tolist(),
                             "defect_rate": dr.tolist(), "morans_i": mi.tolist(),
                             "morans_i_sd": sd.tolist()},
        maps_per_setting=N, requested_dr=DR)
    put("sim_control.max_dr_dev", float(np.abs(dr - DR).max()))
    put("sim_control.I_range", [float(mi.min()), float(mi.max())])
    put("sim_control.settings_within_tol", counts)
    put("sim_control.lookup_1d", lookup)


if __name__ == "__main__":
    main()
