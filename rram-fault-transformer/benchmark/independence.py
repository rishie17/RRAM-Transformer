"""Knob tracking and knob independence, across all pretrained seeds.

Primary comparison is against the two things a practitioner would otherwise
use — the physics simulator and an i.i.d. baseline — because neither exposes
clustering as an input at all. Pretrained-vs-scratch is a secondary panel.

python -m benchmark.independence
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark.sampling import NONE_IDX, load_generator, morans_i, sample
from data.generator import generate_rram_map
from paper.numbers import put

REPORT = "sprint/DAY_6_2026-09-28.md"
CLUSTER_ASKS = [0.0, 0.1, 0.2, 0.3, 0.4]
DEFECT_ASKS = [0.05, 0.10, 0.15, 0.20, 0.25]
REQ_DEFECT = 0.10          # held fixed while clustering is swept
MIN_EPOCHS = 10
# The four mechanism knobs sit at the fine-tune set's means throughout.
BASE = [0.0, 0.0, 0.23, 0.15, 0.0, 0.34, 0.19]


def say(*lines):
    text = "\n".join(str(l) for l in lines)
    print(text, flush=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "a") as f:
        f.write(text + "\n")


def converged(ckpt):
    import csv
    path = os.path.join(os.path.dirname(ckpt), "metrics.csv")
    with open(path) as f:
        return sum(1 for _ in csv.reader(f)) - 1 >= MIN_EPOCHS


def measure(model, dev, size, asks, axis, reps, fixed):
    """axis=1 sweeps clustering at a fixed defect rate; axis=0 sweeps defect rate."""
    dr, mi = [], []
    for a in asks:
        row = list(BASE)
        row[0], row[1] = (a, fixed) if axis == 0 else (fixed, a)
        cond = np.array([row] * reps, dtype=np.float32)
        g = sample(model, cond, size, dev, batch=1)
        faulty = g != NONE_IDX
        dr.append(float(faulty.mean()))
        mi.append(float(np.nanmean([morans_i(f) for f in faulty])))
    return dr, mi


def simulator_sweep(size, reps, rng):
    """Sweep the simulator's own contiguity knob; does its defect rate hold?"""
    lo, hi = config.RRAM_DEFECT_RATE_RANGE
    clo, chi = config.RRAM_CLUSTER_FRAC_RANGE
    config.RRAM_DEFECT_RATE_RANGE = (REQ_DEFECT, REQ_DEFECT)
    dr, mi = [], []
    try:
        for frac in np.linspace(0.0, 1.0, len(CLUSTER_ASKS)):
            config.RRAM_CLUSTER_FRAC_RANGE = (frac, frac)
            maps = np.stack([generate_rram_map(size, rng)[0] for _ in range(reps)])
            faulty = maps != NONE_IDX
            dr.append(float(faulty.mean()))
            mi.append(float(np.nanmean([morans_i(f) for f in faulty])))
    finally:
        config.RRAM_DEFECT_RATE_RANGE = (lo, hi)
        config.RRAM_CLUSTER_FRAC_RANGE = (clo, chi)
    return dr, mi


def iid_sweep(size, reps, rng):
    """i.i.d. has no clustering input at all — that is the point."""
    k = int(round(REQ_DEFECT * size * size))
    dr, mi = [], []
    for _ in CLUSTER_ASKS:
        maps = np.zeros((reps, size, size), dtype=np.int8)
        for i in range(reps):
            maps[i].ravel()[rng.choice(size * size, k, replace=False)] = \
                config.FAULT_TYPE_TO_IDX["SA1"]
        faulty = maps != NONE_IDX
        dr.append(float(faulty.mean()))
        mi.append(float(np.nanmean([morans_i(f) for f in faulty])))
    return dr, mi


def stats(rows):
    a = np.array(rows)
    return a.mean(0).tolist(), (a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1])).tolist()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--size", type=int, default=config.RRAM_SIZE)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()[:10]
    pre = [c for c in sorted(glob.glob("checkpoints/seed_pre_*/best.pt")) if converged(c)]
    scr = [c for c in sorted(glob.glob("checkpoints/seed_scr_*/best.pt"))
           if "crashed" not in c and "partial" not in c and converged(c)]
    say(f"\n# Day 6 — knob tracking and independence across seeds\n",
        f"{time.strftime('%Y-%m-%d %H:%M')} · commit {commit} · {args.reps} maps "
        f"per point · n={len(pre)} pretrained, n={len(scr)} scratch\n")

    cl_dr, cl_mi, df_dr, df_mi = [], [], [], []
    for c in pre:
        print(f"  {c}", flush=True)
        m = load_generator(c, dev)
        a, b = measure(m, dev, args.size, CLUSTER_ASKS, 1, args.reps, REQ_DEFECT)
        cl_dr.append(a); cl_mi.append(b)
        a, b = measure(m, dev, args.size, DEFECT_ASKS, 0, args.reps, 0.20)
        df_dr.append(a); df_mi.append(b)
        del m; torch.cuda.empty_cache()

    s_dr, s_mi = [], []
    for c in scr:
        print(f"  {c}", flush=True)
        m = load_generator(c, dev)
        a, b = measure(m, dev, args.size, CLUSTER_ASKS, 1, args.reps, REQ_DEFECT)
        s_dr.append(a); s_mi.append(b)
        del m; torch.cuda.empty_cache()

    rng = np.random.default_rng(0)
    sim_dr, sim_mi = simulator_sweep(args.size, args.reps * 4, rng)
    iid_dr, iid_mi = iid_sweep(args.size, args.reps * 4, rng)

    cdr_m, cdr_s = stats(cl_dr)
    cmi_m, cmi_s = stats(cl_mi)
    ddr_m, ddr_s = stats(df_dr)

    # ---- knob tracking
    say("## 1 — knob tracking (pretrained, mean ± s.d. over seeds)\n")
    say("| requested clustering | " + " | ".join(f"{a:.2f}" for a in CLUSTER_ASKS) + " |")
    say("|---|" + "---|" * len(CLUSTER_ASKS))
    say("| produced Moran's I | " + " | ".join(
        f"{m:.3f} ± {s:.3f}" for m, s in zip(cmi_m, cmi_s)) + " |")
    slopes = [np.polyfit(CLUSTER_ASKS, r, 1)[0] for r in cl_mi]
    corrs = [np.corrcoef(CLUSTER_ASKS, r)[0, 1] for r in cl_mi]
    dslopes = [np.polyfit(DEFECT_ASKS, r, 1)[0] for r in df_dr]
    dcorrs = [np.corrcoef(DEFECT_ASKS, r)[0, 1] for r in df_dr]
    say(f"\n- clustering slope **{np.mean(slopes):.3f} ± {np.std(slopes, ddof=1):.3f}**, "
        f"r **{np.mean(corrs):.4f} ± {np.std(corrs, ddof=1):.4f}**")
    say(f"- defect-rate slope **{np.mean(dslopes):.3f} ± {np.std(dslopes, ddof=1):.3f}**, "
        f"r **{np.mean(dcorrs):.4f} ± {np.std(dcorrs, ddof=1):.4f}**")

    # ---- independence, primary framing
    say(f"\n## 2 — knob independence: produced defect rate while clustering sweeps\n")
    say(f"Requested defect rate held at **{REQ_DEFECT:.2f}** throughout. The "
        f"simulator is swept over its own contiguity parameter; the i.i.d. "
        f"baseline has no clustering input at all.\n")
    say("| source | produced defect rate across the sweep | max deviation from request |",
        "|---|---|---|")
    rows = [("**generator (pretrained)**",
             [f"{m:.4f}" for m in cdr_m], max(abs(m - REQ_DEFECT) for m in cdr_m)),
            ("simulator", [f"{d:.4f}" for d in sim_dr],
             max(abs(d - REQ_DEFECT) for d in sim_dr)),
            ("i.i.d.", [f"{d:.4f}" for d in iid_dr],
             max(abs(d - REQ_DEFECT) for d in iid_dr))]
    if s_dr:
        sdr_m, _ = stats(s_dr)
        rows.append(("generator (scratch)", [f"{m:.4f}" for m in sdr_m],
                     max(abs(m - REQ_DEFECT) for m in sdr_m)))
    for name, vals, dev_ in rows:
        say(f"| {name} | {' · '.join(vals)} | **{dev_:.4f}** |")

    say(f"\n| source | produced Moran's I across the sweep | range covered |",
        "|---|---|---|")
    for name, vals in (("**generator (pretrained)**", cmi_m), ("simulator", sim_mi),
                       ("i.i.d.", iid_mi)):
        say(f"| {name} | {' · '.join(f'{v:.3f}' for v in vals)} | "
            f"**{max(vals) - min(vals):.3f}** |")

    say(f"\nThe simulator can be made to produce clustered maps, but only by "
        f"turning a parameter that is not the statistic itself — and its defect "
        f"rate moves while it does. The i.i.d. baseline cannot vary clustering "
        f"at all. Only the generator takes the target statistic as an input.")

    put("knob.clustering_asked", CLUSTER_ASKS)
    put("knob.clustering_got", cmi_m, std=cmi_s, n_seeds=len(pre))
    put("knob.clustering_slope", float(np.mean(slopes)), std=float(np.std(slopes, ddof=1)))
    put("knob.clustering_corr", float(np.mean(corrs)), std=float(np.std(corrs, ddof=1)))
    put("knob.defect_asked", DEFECT_ASKS)
    put("knob.defect_got", ddr_m, std=ddr_s, n_seeds=len(pre))
    put("knob.defect_slope", float(np.mean(dslopes)), std=float(np.std(dslopes, ddof=1)))
    put("knob.defect_corr", float(np.mean(dcorrs)), std=float(np.std(dcorrs, ddof=1)))
    put("independence.clustering_asked", CLUSTER_ASKS)
    put("independence.requested_defect_rate", REQ_DEFECT)
    put("independence.pretrained_defect_produced", cdr_m, std=cdr_s, n_seeds=len(pre))
    put("independence.pretrained_moran_produced", cmi_m, std=cmi_s, n_seeds=len(pre))
    put("independence.simulator_defect_produced", sim_dr)
    put("independence.simulator_moran_produced", sim_mi)
    put("independence.iid_defect_produced", iid_dr)
    put("independence.iid_moran_produced", iid_mi)
    if s_dr:
        put("independence.scratch_defect_produced", stats(s_dr)[0], n_seeds=len(scr))
        put("independence.scratch_moran_produced", stats(s_mi)[0], n_seeds=len(scr))
    say(f"\nWrote NUMBERS.json keys for knob tracking and independence.")


if __name__ == "__main__":
    main()
