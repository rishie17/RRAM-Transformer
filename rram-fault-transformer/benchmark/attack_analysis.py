"""Part 0 analyses A11-A14 and the X1 perm-bank checks. Pre-registered in paper/attack/PREREG.md.

A11 bank composition (all 500 maps per bank): defect rate mean/sd, class shares, line-cell share,
    Moran's I mean/sd, per-column and per-row index of dispersion (sample variance / mean of the 32
    fault counts, ddof=1; maps with zero faults excluded), mean/sd.
A12 joint (defect_rate, Moran's I) histogram of the fine-tune set's conditioning, plus two counts.
A13 OLS of 9 per-level means on produced I: slope per 0.1 I with t(7) 95% CI; Pearson r of the two
    schemes' residuals.
A14 EXPLORATORY: loss = clean - per-level mean; OLS on I, and on I + A11 per-column dispersion; R^2.
X1 checks: per-class counts identical (asserted in perm_map), line/coupling cells affected, perm I,
    perm per-column dispersion.

python -m benchmark.attack_analysis
"""

from __future__ import annotations

import os
import pickle
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark.attack import COUP, NONE, line_mask, perm_bank
from benchmark.pilot import CLUSTERINGS
from benchmark.sampling import morans_i
from paper.numbers import put

NAMES = config.FAULT_TYPES


def dispersion(counts):
    m = counts.mean()
    return counts.var(ddof=1) / m if m > 0 else np.nan


def composition(maps):
    f = maps != NONE
    cls = np.bincount(maps[f].ravel().astype(np.int64), minlength=len(NAMES)).astype(float)
    lines = np.array([line_mask(m).sum() for m in maps])
    I = np.array([morans_i(x) for x in f])
    col = np.array([dispersion(x.sum(0)) for x in f])
    row = np.array([dispersion(x.sum(1)) for x in f])
    dr = f.mean((1, 2))
    return {"defect_rate": [float(dr.mean()), float(dr.std(ddof=1))],
            "class_share": {n: float(cls[i] / cls.sum()) for i, n in enumerate(NAMES) if i},
            "line_cell_share": float(lines.sum() / f.sum()),
            "maps_with_lines": int((lines > 0).sum()),
            "morans_i": [float(np.nanmean(I)), float(np.nanstd(I, ddof=1))],
            "col_dispersion": [float(np.nanmean(col)), float(np.nanstd(col, ddof=1))],
            "row_dispersion": [float(np.nanmean(row)), float(np.nanstd(row, ddof=1))],
            "coupling_cells": int((maps == COUP).sum()), "line_cells": int(lines.sum()),
            "n_maps": int(len(maps))}


def ols(x, y):
    r = stats.linregress(x, y)
    t = stats.t.ppf(0.975, len(x) - 2)
    resid = y - (r.intercept + r.slope * x)
    return r.slope, r.stderr, t, resid


def main() -> None:
    with open("benchmark/banks/banks.pkl", "rb") as f:
        banks = pickle.load(f)

    # ---- A11 + X1 perm checks
    a11, x1 = {}, {}
    for dr in (0.05, 0.1):
        for c in CLUSTERINGS:
            k = f"gen_dr{dr}_cl{c}"
            a11[k] = composition(banks[k])
            pc = composition(perm_bank(k, banks[k]))
            x1[k] = {"line_cells_scattered": a11[k]["line_cells"],
                     "coupling_cells_replaced": a11[k]["coupling_cells"],
                     "perm_morans_i": pc["morans_i"], "perm_col_dispersion": pc["col_dispersion"],
                     "perm_row_dispersion": pc["row_dispersion"],
                     "class_counts_identical": True}  # asserted map by map in perm_map
            print(f"{k}: dr {a11[k]['defect_rate'][0]:.4f}  I {a11[k]['morans_i'][0]:.3f}  "
                  f"lines {a11[k]['line_cell_share']:.3f}  colD {a11[k]['col_dispersion'][0]:.2f}  "
                  f"| perm I {pc['morans_i'][0]:.3f} colD {pc['col_dispersion'][0]:.2f}", flush=True)
        a11[f"iid_dr{dr}"] = composition(banks[f"iid_dr{dr}"])
        print(f"iid_dr{dr}: {a11[f'iid_dr{dr}']['defect_rate']}  colD {a11[f'iid_dr{dr}']['col_dispersion']}")
    put("attack.a11_bank_composition", a11, note="dispersion = var(ddof=1)/mean of 32 counts per map")
    put("attack.x1_perm_banks", x1)

    # ---- A12
    with open("data_generated/rram_finetune_v2.pkl", "rb") as f:
        cache = pickle.load(f)
    a12 = {}
    dr_edges, i_edges = np.arange(0, 0.305, 0.01), np.arange(-0.2, 1.0001, 0.05)
    pooled = []
    for split in ("train", "val"):
        c = cache[split]["conditioning"]
        pooled.append(c)
        d, I = c[:, 0], c[:, 1]
        a12[split] = {"n": int(len(c)),
                      "dr_0.09_0.11_I_lt_0.106": int(((d >= 0.09) & (d <= 0.11) & (I < 0.106)).sum()),
                      "dr_0.04_0.06_I_lt_0.05": int(((d >= 0.04) & (d <= 0.06) & (I < 0.05)).sum()),
                      "dr_0.09_0.11": int(((d >= 0.09) & (d <= 0.11)).sum()),
                      "dr_0.04_0.06": int(((d >= 0.04) & (d <= 0.06)).sum())}
    c = np.concatenate(pooled)
    d, I = c[:, 0], c[:, 1]
    h, _, _ = np.histogram2d(d, I, bins=[dr_edges, i_edges])
    a12["pooled"] = {"n": int(len(c)),
                     "dr_0.09_0.11_I_lt_0.106": int(((d >= 0.09) & (d <= 0.11) & (I < 0.106)).sum()),
                     "dr_0.04_0.06_I_lt_0.05": int(((d >= 0.04) & (d <= 0.06) & (I < 0.05)).sum()),
                     "hist2d": h.astype(int).tolist(), "dr_edges": dr_edges.round(3).tolist(),
                     "I_edges": i_edges.round(3).tolist()}
    print("A12", {k: {kk: vv for kk, vv in v.items() if kk != "hist2d" and "edges" not in kk} for k, v in a12.items()})
    put("attack.a12_training_support", a12)

    # ---- A13
    runs = {"mnist_dr0.05": ("benchmark/pilot_raw.npz", "floor", "fault_aware"),
            "mnist_dr0.1": ("benchmark/pilot_raw_dr0.1_rerun.npz", "floor", "fault_aware"),
            "fmnist_dr0.05": ("benchmark/pilot_raw_fmnist_dr0.05.npz", "floor", "fault_aware"),
            "fmnist_dr0.1": ("benchmark/pilot_raw_fmnist_dr0.1.npz", "floor", "fault_aware")}
    a13 = {}
    for name, (path, *schemes) in runs.items():
        r = np.load(path)
        x = r["produced_I"]
        a13[name] = {}
        res = []
        for s in schemes:
            sl, se, t, resid = ols(x, r[s].mean(0))
            a13[name][s] = {"slope_per_0.1I": 0.1 * sl, "ci": [0.1 * (sl - t * se), 0.1 * (sl + t * se)]}
            res.append(resid)
        a13[name]["residual_r"] = float(stats.pearsonr(*res)[0])
        print(f"A13 {name}: " + " | ".join(f"{s} {a13[name][s]['slope_per_0.1I']:+.2f} "
              f"[{a13[name][s]['ci'][0]:+.2f}, {a13[name][s]['ci'][1]:+.2f}]" for s in schemes)
              + f" | resid r {a13[name]['residual_r']:+.2f}")
    put("attack.a13_level_trends", a13, note="OLS on 9 per-level means, t(7) CI, slope per 0.1 I")

    # ---- A14 (exploratory)
    # Clean accuracies: dr 0.05 original run predates stored clean values -> report text
    # (sprint/PILOT_REPORT.md line 64 run: clean 97.88, fault-aware 97.31); dr 0.10 re-run from its npz.
    clean = {("mnist_dr0.05", "floor"): 97.88, ("mnist_dr0.05", "fault_aware"): 97.31}
    rr = np.load("benchmark/pilot_raw_dr0.1_rerun.npz")
    clean[("mnist_dr0.1", "floor")] = float(rr["clean"])
    clean[("mnist_dr0.1", "fault_aware")] = float(rr["fa_clean"])
    a14 = {}
    for s in ("floor", "fault_aware"):
        X1, X2, Y = [], [], []
        for name, dr in (("mnist_dr0.05", 0.05), ("mnist_dr0.1", 0.1)):
            r = np.load(runs[name][0])
            Y += (clean[(name, s)] - r[s].mean(0)).tolist()
            X1 += r["produced_I"].tolist()
            X2 += [a11[f"gen_dr{dr}_cl{c}"]["col_dispersion"][0] for c in CLUSTERINGS]
        Y, A = np.array(Y), np.column_stack([np.ones(len(Y)), X1])
        B = np.column_stack([A, X2])
        r2 = lambda M: 1 - ((Y - M @ np.linalg.lstsq(M, Y, rcond=None)[0]) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
        a14[s] = {"r2_I": float(r2(A)), "r2_I_plus_coldisp": float(r2(B)), "n": int(len(Y))}
        print(f"A14 (exploratory) {s}: R2 I {a14[s]['r2_I']:.3f}  I+dispersion {a14[s]['r2_I_plus_coldisp']:.3f}")
    put("attack.a14_exploratory", a14, note="EXPLORATORY; 18 level points (MNIST dr 0.05 orig + dr 0.10 re-run)")


if __name__ == "__main__":
    main()
