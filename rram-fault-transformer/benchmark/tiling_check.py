"""Task 1 — effective Moran's I at the layer level, after tiling and the pair.

Clustering is controlled on a 32x32 map, but the harness tiles ~175
independently sampled maps across a weight matrix, cutting clusters at every
seam. The layer therefore never experiences the clustering that was requested,
and that had never been measured.

python -m benchmark.tiling_check
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.inject import TILE, tile_grid
from benchmark.sampling import NONE_IDX, morans_i
from paper.numbers import put

REPORT = "sprint/REVIEW_FIXES.md"
CL = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
SHAPE = (200, 784)          # MLP layer 1 — the one with 175 tiles
N_ASSEMBLY = 20


def say(*lines):
    text = "\n".join(str(x) for x in lines)
    print(text, flush=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "a") as f:
        f.write(text + "\n")


def assemble(bank, rng):
    """Exactly how inject.sample_fault_plane tiles a weight matrix."""
    nr, nc = tile_grid(*SHAPE)
    plane = np.zeros((nr * TILE, nc * TILE), dtype=np.int8)
    for i in range(nr):
        for j in range(nc):
            plane[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = \
                bank[rng.integers(len(bank))]
    return plane[:SHAPE[0], :SHAPE[1]]


def main() -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()[:10]
    with open("benchmark/banks/banks.pkl", "rb") as f:
        banks = pickle.load(f)
    nr, nc = tile_grid(*SHAPE)

    say(f"\n# Review fixes — {time.strftime('%Y-%m-%d %H:%M')} · commit {commit}\n")
    say("## Task 1 — effective Moran's I after tiling\n")
    say(f"Layer 1 is {SHAPE[0]}x{SHAPE[1]}, tiled as **{nr}x{nc} = {nr*nc} maps**, "
        f"doubled to {2*nr*nc} for the differential pair. {N_ASSEMBLY} assemblies "
        f"per condition.\n")

    out = {}
    for dr in (0.05, 0.10):
        keys = [(c, f"gen_dr{dr}_cl{c}") for c in CL if f"gen_dr{dr}_cl{c}" in banks]
        if not keys:
            continue
        say(f"### defect rate {dr}\n")
        say("| requested | per-map produced | effective (tiled layer) | effective (after pair) |",
            "|---|---|---|---|")
        rows = []
        for c, k in keys:
            bank = banks[k]
            per_map = float(np.nanmean([morans_i(m != NONE_IDX) for m in bank[:200]]))
            eff, eff_pair = [], []
            for r in range(N_ASSEMBLY):
                rng = np.random.default_rng(500 + r)
                a = assemble(bank, rng)
                b = assemble(bank, rng)
                eff.append(morans_i(a != NONE_IDX))
                # The effective weight is faulty if EITHER array of the pair is.
                eff_pair.append(morans_i((a != NONE_IDX) | (b != NONE_IDX)))
            rows.append((c, per_map, float(np.nanmean(eff)), float(np.nanmean(eff_pair))))
            say(f"| {c:.2f} | {per_map:.4f} | **{rows[-1][2]:.4f}** | {rows[-1][3]:.4f} |")

        map_rng = rows[-1][1] - rows[0][1]
        eff_rng = rows[-1][2] - rows[0][2]
        pair_rng = rows[-1][3] - rows[0][3]
        say(f"\nRange swept — requested **{rows[-1][0]-rows[0][0]:.3f}** · "
            f"per-map **{map_rng:.3f}** · tiled layer **{eff_rng:.3f}** · "
            f"after pair **{pair_rng:.3f}**")
        say(f"Tiling retains **{100*eff_rng/map_rng:.1f}%** of the per-map clustering "
            f"range; after the differential pair, **{100*pair_rng/map_rng:.1f}%**.")
        out[f"dr{dr}"] = {
            "requested": [r[0] for r in rows], "per_map": [r[1] for r in rows],
            "effective_tiled": [r[2] for r in rows],
            "effective_pair": [r[3] for r in rows],
            "range_retained_tiled_pct": 100 * eff_rng / map_rng,
            "range_retained_pair_pct": 100 * pair_rng / map_rng}

    put("tiling.effective_morans", out, tiles=nr * nc, shape=list(SHAPE),
        assemblies=N_ASSEMBLY,
        note="layer-level Moran's I as the harness assembles it, not per-map")
    say("")


if __name__ == "__main__":
    main()
