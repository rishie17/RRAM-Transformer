"""Head-to-head: wafer-pretrained vs from-scratch on the same RRAM data.

python scripts/compare_arms.py
"""

from __future__ import annotations

import argparse
import os
import pickle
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
from scripts.finetune_rram import morans_i

NONE = config.FAULT_TYPE_TO_IDX["none"]
PRE, SCR, INK, MUTED = "#3b7dd8", "#c8553d", "#22262b", "#6b7280"


def load(path, device):
    sd = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    m = FaultDistributionTransformer(
        num_fault_types=config.NUM_FAULT_TYPES,
        num_cond_params=config.RRAM_NUM_COND_PARAMS,
        d_model=256, n_layers=8, n_heads=8,
    ).to(device)
    m.load_state_dict(sd)
    m.eval()
    return m


def coupling_adjacency(m: np.ndarray) -> float:
    """Share of Coupling cells that actually touch another Coupling cell.

    Coupling is a bridge between two neighbours, so isolated Coupling cells
    mean the model learned the label but not the mechanism.
    """
    c = m == config.FAULT_TYPE_TO_IDX["Coupling"]
    if c.sum() == 0:
        return float("nan")
    p = np.pad(c, 1)
    nb = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return float((nb & c).sum() / c.sum())


def type_distribution(maps: np.ndarray) -> np.ndarray:
    counts = np.bincount(maps[maps != NONE].ravel().astype(np.int64),
                         minlength=config.NUM_FAULT_TYPES).astype(float)
    return counts / max(counts.sum(), 1)


def evaluate(model, device, size, cond_rows, asks, reps):
    cond = torch.tensor(np.repeat(cond_rows, reps, axis=0),
                        dtype=torch.float32, device=device)
    g = model.generate(cond, size, size, greedy=False, temperature=1.0)
    g = g.cpu().numpy().reshape(len(asks), reps, size, size)
    out = {"defect": [], "moran": [], "coupling_adj": [], "maps": g}
    for maps in g:
        faulty = maps != NONE
        out["defect"].append(float(faulty.mean()))
        out["moran"].append(float(np.mean([morans_i(f) for f in faulty])))
        out["coupling_adj"].append(float(np.nanmean([coupling_adjacency(x) for x in maps])))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrained", default="checkpoints/finetune_pretrained/best.pt")
    p.add_argument("--scratch", default="checkpoints/scratch/best.pt")
    p.add_argument("--data", default="data_generated/rram_finetune.pkl")
    p.add_argument("--out", default="figures/compare_pretrained_vs_scratch.png")
    p.add_argument("--reps", type=int, default=4)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.data, "rb") as f:
        cache = pickle.load(f)
    size = cache["meta"]["size"]
    real = cache["val"]["tokens"].reshape(-1, size, size).astype(np.int64)
    real_dist = type_distribution(real)
    real_moran = float(np.mean([morans_i(r != NONE) for r in real[:300]]))
    real_coup = float(np.nanmean([coupling_adjacency(r) for r in real[:300]]))

    # Sweep clustering at a fixed mid defect rate; all other knobs held at the
    # dataset mean so only the swept axis moves.
    asks = [0.0, 0.1, 0.2, 0.3, 0.4]
    base = [0.14, 0.0, 0.23, 0.15, 0.0, 0.34, 0.19]
    rows = []
    for a in asks:
        r = list(base)
        r[1] = a
        rows.append(r)
    rows = np.array(rows, dtype=np.float32)

    results = {}
    for name, path in (("pretrained", args.pretrained), ("scratch", args.scratch)):
        if not os.path.exists(path):
            print(f"MISSING {path} — skipping {name}")
            continue
        results[name] = evaluate(load(path, dev), dev, size, rows, asks, args.reps)
        print(f"evaluated {name}")

    print(f"\n{'metric':<34}{'pretrained':>12}{'scratch':>12}{'real':>12}")
    print("-" * 70)
    table = []

    def row(label, get, real_val=None, fmt="{:.4f}"):
        vals = {k: get(v) for k, v in results.items()}
        line = f"{label:<34}"
        for k in ("pretrained", "scratch"):
            line += f"{fmt.format(vals[k]):>12}" if k in vals else f"{'-':>12}"
        line += f"{fmt.format(real_val):>12}" if real_val is not None else f"{'-':>12}"
        print(line)
        table.append((label, vals, real_val))

    row("defect_rate error (asked 0.14)",
        lambda v: float(np.mean(np.abs(np.array(v["defect"]) - 0.14))))
    row("clustering slope (1.0 = perfect)",
        lambda v: float(np.polyfit(asks, v["moran"], 1)[0]), 1.0)
    row("clustering correlation",
        lambda v: float(np.corrcoef(asks, v["moran"])[0, 1]), 1.0)
    row("coupling adjacency", lambda v: float(np.nanmean(v["coupling_adj"])), real_coup)
    row("fault-type TV distance",
        lambda v: float(0.5 * np.abs(type_distribution(v["maps"]) - real_dist).sum()), 0.0)
    row("SA1:SA0 ratio", lambda v: float(
        (v["maps"] == config.FAULT_TYPE_TO_IDX["SA1"]).sum()
        / max((v["maps"] == config.FAULT_TYPE_TO_IDX["SA0"]).sum(), 1)),
        config.SA1_SA0_TARGET_RATIO, "{:.2f}")
    print(f"\nretention: real wafer-stage clustering reference, real RRAM "
          f"Moran's I {real_moran:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for name, color in (("pretrained", PRE), ("scratch", SCR)):
        if name not in results:
            continue
        v = results[name]
        axes[0].plot(asks, v["moran"], "o-", lw=2, ms=6, color=color, label=name)
        axes[1].plot(asks, v["defect"], "o-", lw=2, ms=6, color=color, label=name)
    axes[0].plot([0, max(asks)], [0, max(asks)], ls="--", lw=1.2, color=MUTED,
                 label="perfect")
    axes[0].set_title("Clustering control\n(asked vs got Moran's I)")
    axes[0].set_xlabel("asked"); axes[0].set_ylabel("got")
    axes[1].axhline(0.14, ls="--", lw=1.2, color=MUTED, label="requested 0.14")
    axes[1].set_title("Defect-rate fidelity")
    axes[1].set_xlabel("clustering asked"); axes[1].set_ylabel("produced defect rate")

    names = [n for n in config.FAULT_TYPES if n != "none"]
    x = np.arange(len(names))
    w = 0.27
    axes[2].bar(x - w, [real_dist[config.FAULT_TYPE_TO_IDX[n]] for n in names], w,
                label="real", color=MUTED)
    for off, (name, color) in zip((0, w), (("pretrained", PRE), ("scratch", SCR))):
        if name not in results:
            continue
        d = type_distribution(results[name]["maps"])
        axes[2].bar(x + off, [d[config.FAULT_TYPE_TO_IDX[n]] for n in names], w,
                    label=name, color=color)
    axes[2].set_xticks(x); axes[2].set_xticklabels(names, rotation=45, ha="right")
    axes[2].set_title("Fault-type distribution")

    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        ax.grid(color="#eceff2"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    put("independence.clustering_asked", asks)
    for nm in results:
        put(f"independence.{nm}_defect_produced", results[nm]["defect"])
        put(f"independence.{nm}_moran_produced", results[nm]["moran"])
    put("independence.requested_defect_rate", 0.14)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
