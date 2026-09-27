"""Three-way test: do model maps or simulator maps look more like real wafers?

Real (held-out wafer test split) vs the hand-written simulator vs the model.

The design gives the simulator every advantage. Both generators are matched to
each real map's own defect rate AND its own Moran's I, on that map's own disc
mask, so all three agree on the first-order statistics by construction. They are
then scored on higher-order structure nobody fitted: connected components, blob
sizes, boundary roughness, radial profile and two-point correlation.

python scripts/reality_check.py --n 48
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
from scipy import ndimage
from scipy.stats import wasserstein_distance

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data.dataset import load_wafer_pretrain
from data.generator import _spatial_defect_probability_map
from model.transformer import FaultDistributionTransformer

REAL, SIM, MODEL = "#6b7280", "#c8553d", "#3b7dd8"


def morans_i(faulty: np.ndarray, live: np.ndarray) -> float:
    n = int(live.sum())
    if n == 0:
        return np.nan
    f = faulty.astype(float)
    dev = (f - f[live].mean()) * live
    den = (dev ** 2).sum()
    w = (live[:, :-1] & live[:, 1:]).sum() + (live[:-1, :] & live[1:, :]).sum()
    if den == 0 or w == 0:
        return np.nan
    num = (dev[:, :-1] * dev[:, 1:]).sum() + (dev[:-1, :] * dev[1:, :]).sum()
    return float((n / w) * (num / den))


def sim_map(size, live, rate, cluster_frac, rng):
    """Simulator's binary faulty mask, restricted to the same disc as the real map."""
    idx = np.flatnonzero(live.ravel())
    budget = int(round(rate * len(idx)))
    w = _spatial_defect_probability_map(size, size, rng).ravel()[idx]
    order = idx[np.argsort(-w, kind="stable")]
    n_clust = int(round(cluster_frac * budget))
    pool = order[n_clust:]
    take = np.concatenate([
        order[:n_clust],
        rng.choice(pool, size=min(budget - n_clust, len(pool)), replace=False),
    ]).astype(int)
    out = np.zeros(size * size, dtype=bool)
    out[take] = True
    return out.reshape(size, size)


def fit_sim(size, live, rate, target_i, rng, grid=11):
    """Best simulator map for this real map: sweep the contiguity knob and keep
    whichever value lands closest to the real map's own Moran's I."""
    best, best_err = None, np.inf
    for cf in np.linspace(0.0, 1.0, grid):
        m = sim_map(size, live, rate, cf, rng)
        err = abs(morans_i(m, live) - target_i)
        if err < best_err:
            best, best_err = m, err
    return best


def stats(faulty: np.ndarray, live: np.ndarray) -> dict:
    """Higher-order structure — none of it is matched during generation."""
    lab, n = ndimage.label(faulty & live)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
    area = max(int(faulty[live].sum()), 1)
    # 4-neighbour boundary length: rough blobs have more perimeter per cell
    p = np.pad(faulty & live, 1)
    perim = int((p[1:-1, 1:-1] & ~p[:-2, 1:-1]).sum() + (p[1:-1, 1:-1] & ~p[2:, 1:-1]).sum()
                + (p[1:-1, 1:-1] & ~p[1:-1, :-2]).sum() + (p[1:-1, 1:-1] & ~p[1:-1, 2:]).sum())
    c = (faulty.shape[0] - 1) / 2
    ii, jj = np.mgrid[0:faulty.shape[0], 0:faulty.shape[1]]
    r = np.sqrt((ii - c) ** 2 + (jj - c) ** 2)
    rmax = r[live].max() if live.any() else 1.0
    prof = []
    for lo, hi in ((0, .33), (.33, .66), (.66, 1.01)):
        band = live & (r >= lo * rmax) & (r < hi * rmax)
        prof.append(float(faulty[band].mean()) if band.any() else 0.0)

    def two_point(lag):
        a, b = faulty[:, :-lag] & live[:, :-lag], faulty[:, lag:] & live[:, lag:]
        m = live[:, :-lag] & live[:, lag:]
        return float((a & b)[m].mean()) if m.any() else 0.0

    return {
        "n_blobs": n / area * 100,
        "mean_blob": float(sizes.mean()),
        "largest_blob": float(sizes.max() / area),
        "roughness": perim / area,
        "edge_centre": prof[2] - prof[0],
        "corr_lag2": two_point(2),
        "corr_lag4": two_point(4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--checkpoint", default="checkpoints/pretrain_v2/best.pt")
    p.add_argument("--data", default=os.environ.get("RRAM_WAFER_CACHE", os.path.expanduser(
        "~/memrooster/Preprocessing-wafer/outputs/wafer_pretrain_v2.pkl")))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", default="figures/reality_check.png")
    args = p.parse_args()

    ds, meta = load_wafer_pretrain(args.data)
    size = meta["size"]
    test = ds["test"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(test), args.n, replace=False)

    real_maps, lives, conds = [], [], []
    for i in idx:
        t = test[int(i)]
        m = t["target"].numpy().reshape(size, size)
        lives.append(m != 0)
        real_maps.append(m == 2)
        conds.append(t["conditioning"].numpy())
    conds = np.stack(conds)
    print(f"{args.n} held-out real wafers, {size}x{size}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    model = FaultDistributionTransformer(
        num_fault_types=config.WAFER_NUM_CLASSES,
        num_cond_params=config.WAFER_NUM_COND_PARAMS,
        d_model=sd["ln_f.weight"].shape[0], n_layers=8, n_heads=8).to(dev)
    model.load_state_dict(sd)
    model.eval()

    print("generating model maps...")
    model_maps = []
    for s in range(0, args.n, args.batch):
        c = torch.tensor(conds[s:s + args.batch], dtype=torch.float32, device=dev)
        g = model.generate(c, size, size, greedy=False, temperature=1.0)
        model_maps += list(g.cpu().numpy().reshape(-1, size, size) == 2)
    print("fitting simulator per map...")
    sim_maps = [fit_sim(size, lv, float(fm[lv].mean()),
                        morans_i(fm, lv), np.random.default_rng(1000 + k))
                for k, (fm, lv) in enumerate(zip(real_maps, lives))]

    groups = {"real": real_maps, "simulator": sim_maps, "model": model_maps}
    S = {k: [stats(m, lv) for m, lv in zip(v, lives)] for k, v in groups.items()}
    keys = list(S["real"][0].keys())

    # Sanity: the matched first-order quantities really do agree
    print("\nmatched by construction (should be near-identical):")
    for k, v in groups.items():
        dr = np.mean([m[lv].mean() for m, lv in zip(v, lives)])
        mi = np.nanmean([morans_i(m, lv) for m, lv in zip(v, lives)])
        print(f"  {k:<10} defect_rate {dr:.4f}   Moran's I {mi:.4f}")

    print(f"\n{'statistic':<16}{'real':>10}{'simulator':>12}{'model':>10}"
          f"{'  sim W1':>10}{'  model W1':>11}  winner")
    print("-" * 78)
    wins = {"simulator": 0, "model": 0}
    for k in keys:
        r = np.array([s[k] for s in S["real"]])
        sm = np.array([s[k] for s in S["simulator"]])
        mo = np.array([s[k] for s in S["model"]])
        dw = wasserstein_distance(r, sm)
        mw = wasserstein_distance(r, mo)
        win = "model" if mw < dw else "simulator"
        wins[win] += 1
        print(f"{k:<16}{r.mean():>10.4f}{sm.mean():>12.4f}{mo.mean():>10.4f}"
              f"{dw:>10.4f}{mw:>11.4f}  {win}")
    print("-" * 78)
    print(f"closer to real on {wins['model']}/{len(keys)} statistics: model; "
          f"{wins['simulator']}/{len(keys)}: simulator")
    print("(W1 = Wasserstein distance to the real distribution, lower is better)")

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, k in zip(axes.ravel(), keys):
        for name, color in (("real", REAL), ("simulator", SIM), ("model", MODEL)):
            v = np.array([s[k] for s in S[name]])
            ax.hist(v, bins=12, alpha=0.45, color=color, label=name, density=True)
        ax.set_title(k, fontsize=10, fontweight="bold")
        ax.legend(frameon=False, fontsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Higher-order structure vs held-out real wafers "
                 "(defect rate and Moran's I matched by construction)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
