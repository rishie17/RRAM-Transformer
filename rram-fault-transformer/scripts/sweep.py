"""Conditioning sweep — does the model follow the knobs it is given?

python scripts/sweep.py --checkpoint checkpoints/pretrain_v2/best.pt --out figures/sweep_v2.png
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
from model.transformer import FaultDistributionTransformer
from paper.numbers import put

ASK, GOT, INK, MUTED = "#3b7dd8", "#c8553d", "#22262b", "#6b7280"


def morans_i(m: np.ndarray) -> float:
    """Moran's I over live cells — identical to Preprocessing-wafer/wafer.py.

    Generated maps are fully dense, so every cell is live and this reduces to
    the plain form; keeping the mask means real and generated maps are scored
    by the same function.
    """
    live = m != 0
    n = int(live.sum())
    if n == 0:
        return float("nan")
    f = (m == 2).astype(np.float64)
    dev = (f - f[live].mean()) * live
    den = (dev ** 2).sum()
    w = (live[:, :-1] & live[:, 1:]).sum() + (live[:-1, :] & live[1:, :]).sum()
    if den == 0 or w == 0:
        return float("nan")
    num = (dev[:, :-1] * dev[:, 1:]).sum() + (dev[:-1, :] * dev[1:, :]).sum()
    return float((n / w) * (num / den))


def load(path: str, device: torch.device):
    sd = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    d = sd["ln_f.weight"].shape[0]
    L = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("blocks.layers."))
    model = FaultDistributionTransformer(
        num_fault_types=config.WAFER_NUM_CLASSES,
        num_cond_params=config.WAFER_NUM_COND_PARAMS,
        d_model=d, n_layers=L, n_heads=8 if d >= 256 else 4,
    ).to(device)
    model.load_state_dict(sd)
    return model, d, L


def run(model, device, size, asks, reps, fixed, axis):
    """axis=1 sweeps clustering (defect fixed); axis=0 sweeps defect rate."""
    rows = []
    for a in asks:
        cond = [fixed, fixed]
        vec = [[a, fixed, -1.0] if axis == 0 else [fixed, a, -1.0]] * reps
        c = torch.tensor(vec, dtype=torch.float32, device=device)
        g = model.generate(c, size, size, greedy=False, temperature=1.0)
        g = g.cpu().numpy().reshape(reps, size, size)
        rows.append((a, np.mean([(x == 2).mean() for x in g]),
                     np.nanmean([morans_i(x) for x in g])))
    return rows


def report(name, rows, col, unit):
    asks = [r[0] for r in rows]
    got = [r[col] for r in rows]
    slope, _ = np.polyfit(asks, got, 1)
    corr = np.corrcoef(asks, got)[0, 1]
    print(f"\n{name}  (asked -> got {unit})")
    for a, g in zip(asks, got):
        print(f"  {a:.2f}  ->  {g:.3f}")
    print(f"  correlation {corr:.3f}   slope {slope:.3f}  (1.0 = perfect tracking)")
    return asks, got, slope, corr


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/pretrain_v2/best.pt")
    p.add_argument("--out", default="figures/sweep_v2.png")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--size", type=int, default=config.WAFER_SIZE)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, d, L = load(args.checkpoint, dev)
    print(f"{args.checkpoint}: d_model={d} n_layers={L}, {args.reps} samples per point")

    cl_asks = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    dr_asks = [0.1, 0.2, 0.3, 0.5, 0.6]
    cl = run(model, dev, args.size, cl_asks, args.reps, 0.30, axis=1)
    dr = run(model, dev, args.size, dr_asks, args.reps, 0.30, axis=0)

    ca, cg, cs, cc = report("CLUSTERING (defect_rate fixed 0.30)", cl, 2, "Moran's I")
    da, dg, dsl, dc = report("DEFECT RATE (clustering fixed 0.30)", dr, 1, "faulty fraction")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (a, g, s, c, t) in zip(axes, [
        (ca, cg, cs, cc, "Clustering (Moran's I)"),
        (da, dg, dsl, dc, "Defect rate (faulty fraction)"),
    ]):
        lim = [0, max(max(a), max(g)) * 1.1]
        ax.plot(lim, lim, ls="--", lw=1.2, color=MUTED, label="perfect tracking")
        ax.plot(a, g, "o-", lw=2, ms=7, color=ASK, label="model")
        ax.set_xlabel("asked"); ax.set_ylabel("got"); ax.set_title(t)
        ax.set_title(f"{t}\nslope {s:.2f}, r {c:.3f}", fontsize=11, fontweight="bold")
        ax.legend(frameon=False, fontsize=9)
        ax.grid(color="#eceff2"); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    put("knob.clustering_asked", ca); put("knob.clustering_got", cg)
    put("knob.clustering_slope", cs); put("knob.clustering_corr", cc)
    put("knob.defect_asked", da); put("knob.defect_got", dg)
    put("knob.defect_slope", dsl); put("knob.defect_corr", dc)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
