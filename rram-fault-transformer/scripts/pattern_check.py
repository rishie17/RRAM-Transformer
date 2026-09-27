"""Does the model reproduce each MixedWM38 wafer pattern's spatial signature?

The model is conditioned only on [defect_rate, clustering, sa1], never on the
pattern label, so this asks whether those three numbers are enough to recover a
Center vs an Edge-Ring. Radial profile is the discriminating statistic.

python scripts/pattern_check.py --per-pattern 8
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data.dataset import load_wafer_pretrain
from model.transformer import FaultDistributionTransformer

NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-Full",
         "Scratch", "Random"]
REAL, GEN = "#6b7280", "#3b7dd8"
NBANDS = 5


def radial(faulty, live, nbands=NBANDS):
    """Defect rate in `nbands` rings from wafer centre to rim."""
    n = faulty.shape[0]
    c = (n - 1) / 2
    ii, jj = np.mgrid[0:n, 0:n]
    r = np.sqrt((ii - c) ** 2 + (jj - c) ** 2)
    rmax = r[live].max() if live.any() else 1.0
    out = []
    for b in range(nbands):
        band = live & (r >= b / nbands * rmax) & (r < (b + 1) / nbands * rmax + 1e-9)
        out.append(float(faulty[band].mean()) if band.any() else np.nan)
    return np.array(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-pattern", type=int, default=8)
    p.add_argument("--checkpoint", default="checkpoints/pretrain_v2/best.pt")
    p.add_argument("--data", default=os.environ.get("RRAM_WAFER_CACHE", os.path.expanduser(
        "~/memrooster/Preprocessing-wafer/outputs/wafer_pretrain_v2.pkl")))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", default="figures/pattern_check.png")
    args = p.parse_args()

    import pickle
    with open(args.data, "rb") as f:
        cache = pickle.load(f)
    size = cache["meta"]["size"]
    sigs = cache["meta"]["pattern_signatures"]
    test = cache["test"]
    ds, _ = load_wafer_pretrain(args.data)
    tds = ds["test"]

    # Each signature is an 8-bit multi-hot over NAMES; keep the pure
    # single-pattern maps so a group means one thing.
    pure = {}
    for pid, s in enumerate(sigs):
        bits = [i for i, ch in enumerate(s) if ch == "1"]
        if len(bits) == 1:
            pure[pid] = NAMES[bits[0]]
    print(f"pure single-pattern classes: {sorted(set(pure.values()))}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load(args.checkpoint, map_location="cpu",
                    weights_only=False)["model_state_dict"]
    model = FaultDistributionTransformer(
        num_fault_types=config.WAFER_NUM_CLASSES,
        num_cond_params=config.WAFER_NUM_COND_PARAMS,
        d_model=sd["ln_f.weight"].shape[0], n_layers=8, n_heads=8).to(dev)
    model.load_state_dict(sd)
    model.eval()

    rng = np.random.default_rng(0)
    results = {}
    for pid, name in sorted(pure.items(), key=lambda kv: NAMES.index(kv[1])):
        rows = np.flatnonzero(test["pattern_id"] == pid)
        if len(rows) < args.per_pattern:
            continue
        pick = rng.choice(rows, args.per_pattern, replace=False)
        real_r, gen_r, conds, lives, reals = [], [], [], [], []
        for i in pick:
            m = test["tokens"][i].reshape(size, size).astype(np.int64)
            lives.append(m != 0)
            reals.append(m == 2)
            conds.append(test["conditioning"][i])
        conds = np.stack(conds)
        gens = []
        for s in range(0, len(pick), args.batch):
            c = torch.tensor(conds[s:s + args.batch], dtype=torch.float32, device=dev)
            g = model.generate(c, size, size, greedy=False, temperature=1.0)
            gens += list(g.cpu().numpy().reshape(-1, size, size) == 2)
        for fm, gm, lv in zip(reals, gens, lives):
            real_r.append(radial(fm, lv))
            gen_r.append(radial(gm, lv))
        results[name] = (np.nanmean(real_r, 0), np.nanmean(gen_r, 0))
        print(f"  {name:<11} n={len(pick)}")

    print(f"\nradial defect rate, centre -> rim ({NBANDS} bands)")
    print(f"{'pattern':<12}{'source':<7}" + "".join(f"{i+1:>8}" for i in range(NBANDS))
          + "   rim-centre")
    print("-" * 74)
    for name, (r, g) in results.items():
        for lab, v in (("real", r), ("model", g)):
            print(f"{name if lab=='real' else '':<12}{lab:<7}"
                  + "".join(f"{x:>8.3f}" for x in v) + f"{v[-1]-v[0]:>13.3f}")
        sign = "OK" if np.sign(r[-1]-r[0]) == np.sign(g[-1]-g[0]) else "WRONG SIGN"
        print(f"{'':<12}{'':<7}" + " " * (8*NBANDS) + f"{sign:>13}")
    print("-" * 74)

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.2), squeeze=False)
    x = np.arange(1, NBANDS + 1)
    for ax, (name, (r, g)) in zip(axes[0], results.items()):
        ax.plot(x, r, "o-", color=REAL, lw=2, label="real")
        ax.plot(x, g, "o-", color=GEN, lw=2, label="model")
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("centre → rim")
        ax.set_xticks(x)
        ax.grid(color="#eceff2"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("defect rate")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Radial defect profile by wafer pattern — model is conditioned "
                 "only on defect rate, clustering and sa1",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
