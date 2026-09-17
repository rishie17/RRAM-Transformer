"""Report figures for the wafer pretraining stage.

python scripts/make_figures.py --checkpoint checkpoints/wafer/best.pt
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data.dataset import load_wafer_pretrain
from model.transformer import FaultDistributionTransformer

NO_CELL, HEALTHY, FAULTY = "#eef1f4", "#3b7dd8", "#c8553d"
TRAIN, VAL = "#3b7dd8", "#d9773d"
INK, MUTED = "#22262b", "#6b7280"
CMAP = ListedColormap([NO_CELL, HEALTHY, FAULTY])

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#d4d8dd", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": "#eceff2", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "figure.dpi": 150,
})


def _despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def curves(metrics_csv: str, out: str) -> None:
    with open(metrics_csv) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("  metrics.csv is empty — skipping curves")
        return
    ep = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    axes[0].plot(ep, [float(r["train_loss"]) for r in rows], color=TRAIN, lw=2, label="train")
    axes[0].plot(ep, [float(r["val_loss"]) for r in rows], color=VAL, lw=2, label="validation")
    axes[0].set_title("Loss")
    axes[0].legend(frameon=False)

    acc = [float(r["val_acc"]) for r in rows]
    axes[1].plot(ep, acc, color=TRAIN, lw=2)
    # The model is only useful above the majority-class rate; show that floor.
    axes[1].axhline(0.68, color=MUTED, ls="--", lw=1.2)
    axes[1].annotate("healthy base rate 68%", (ep[0], 0.68), textcoords="offset points",
                     xytext=(4, 5), fontsize=8, color=MUTED)
    axes[1].set_title("Validation accuracy (real cells only)")

    axes[2].plot(ep, [float(r["defect_rate_err"]) for r in rows], color=TRAIN, lw=2)
    axes[2].set_title("Defect-rate error (lower better)")

    for ax in axes:
        ax.set_xlabel("epoch")
        _despine(ax)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"  wrote {out}")


def _grid(fig, maps, titles, row, nrows, ncols, label):
    for i, (m, t) in enumerate(zip(maps, titles)):
        ax = fig.add_subplot(nrows, ncols, row * ncols + i + 1)
        ax.imshow(m, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(t, fontsize=8, fontweight="normal", color=MUTED)
        if i == 0:
            ax.set_ylabel(label, fontsize=10, fontweight="bold")


def maps(ckpt_path: str, ds, size: int, out: str, n: int = 6) -> None:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    d_model = sd["ln_f.weight"].shape[0]
    n_layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("blocks.layers."))
    n_heads = 8 if d_model >= 256 else 4
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FaultDistributionTransformer(
        num_fault_types=config.WAFER_NUM_CLASSES,
        num_cond_params=config.WAFER_NUM_COND_PARAMS,
        d_model=d_model, n_layers=n_layers, n_heads=n_heads,
    ).to(dev)
    model.load_state_dict(sd)
    print(f"  loaded d_model={d_model} n_layers={n_layers}")

    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    items = [ds[int(i)] for i in idx]
    cond = torch.stack([it["conditioning"] for it in items]).to(dev)
    real = [it["target"].numpy().reshape(size, size) for it in items]

    print(f"  generating {n} maps ({size * size} sequential steps, no KV cache)...")
    gen = model.generate(cond, size, size, greedy=False, temperature=1.0)
    gen = gen.cpu().numpy().reshape(n, size, size)

    # The disc boundary is geometry, not something the model is trained to draw,
    # so paste it back from the real map rather than scoring the model on it.
    for i in range(n):
        gen[i][real[i] == config.WAFER_IGNORE_INDEX] = config.WAFER_IGNORE_INDEX

    fig = plt.figure(figsize=(2.0 * n, 4.6))
    rt = [f"defect {c[0]:.2f}  clust {c[1]:.2f}" for c in cond.cpu().numpy()]
    _grid(fig, real, rt, 0, 2, n, "Real")
    gt = [f"faulty {(g[r != 0] == 2).mean():.2f}" for g, r in zip(gen, real)]
    _grid(fig, gen, gt, 1, 2, n, "Generated")
    fig.suptitle("Wafer defect maps: ground truth vs. model samples",
                 fontsize=12, fontweight="bold", y=1.0)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in (NO_CELL, HEALTHY, FAULTY)]
    fig.legend(handles, ["no-cell (off-disc)", "healthy", "faulty"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"  wrote {out}")


def dataset(ds, size: int, meta: dict, out: str) -> None:
    fig = plt.figure(figsize=(13, 3.6))
    ax = fig.add_subplot(1, 3, 1)
    counts = np.bincount(ds.tokens.reshape(-1), minlength=3) / ds.tokens.size
    bars = ax.bar(["no-cell", "healthy", "faulty"], counts,
                  color=[NO_CELL, HEALTHY, FAULTY], edgecolor="#d4d8dd", width=0.6)
    for b, v in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.1%}",
                ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, max(counts) * 1.2)
    ax.set_title("Token class balance")
    ax.set_ylabel("fraction of all tokens")
    _despine(ax)

    for j, i in enumerate(np.linspace(0, len(ds) - 1, 2).astype(int)):
        a = fig.add_subplot(1, 3, j + 2)
        a.imshow(ds[int(i)]["target"].numpy().reshape(size, size),
                 cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"MixedWM38 example (map {i})")
    fig.suptitle(f"Wafer pretraining data — {meta['source_maps']:,} maps at {size}x{size}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"  wrote {out}")


def summary(ds_all, meta, ckpt_path, out):
    n = "n/a"
    if os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        d = sd["model_state_dict"]["ln_f.weight"].shape[0]
        L = 1 + max(int(k.split(".")[2]) for k in sd["model_state_dict"]
                    if k.startswith("blocks.layers."))
        m = FaultDistributionTransformer(num_fault_types=3, num_cond_params=3,
                                         d_model=d, n_layers=L,
                                         n_heads=8 if d >= 256 else 4)
        n = f"{sum(p.numel() for p in m.parameters()):,} (d_model={d}, layers={L})"
    lines = [
        "# Wafer pretraining — summary\n",
        "| Item | Value |", "|---|---|",
        f"| Source | MixedWM38, {meta['source_maps']:,} wafer maps |",
        f"| Resolution | {meta['size']}x{meta['size']} ({meta['size']**2} tokens/map) |",
        f"| Classes | {meta['classes']} |",
        f"| Conditioning | {meta['cond_keys']} |",
        f"| Dead conditioning | {meta['dead_cond_columns']} (constant sentinel) |",
        f"| Train / val / test | {len(ds_all['train']):,} / {len(ds_all['val']):,} / "
        f"{len(ds_all['test']):,} (8x dihedral, split by source wafer) |",
        f"| Parameters | {n} |",
        "| Loss | class-weighted CE, no-cell masked via ignore_index |",
        "",
        "Splits are grouped by source wafer, so no rotation of a training map "
        "appears in validation.",
    ]
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=os.path.expanduser(
        "~/memrooster/Preprocessing-wafer/outputs/wafer_pretrain.pkl"))
    p.add_argument("--checkpoint", default="checkpoints/wafer/best.pt")
    p.add_argument("--metrics", default="checkpoints/wafer/metrics.csv")
    p.add_argument("--out", default="figures")
    p.add_argument("--samples", type=int, default=6)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds, meta = load_wafer_pretrain(args.data)
    size = meta["size"]

    dataset(ds["val"], size, meta, os.path.join(args.out, "dataset.png"))
    summary(ds, meta, args.checkpoint, os.path.join(args.out, "summary.md"))
    if os.path.exists(args.metrics):
        curves(args.metrics, os.path.join(args.out, "curves.png"))
    else:
        print(f"  no {args.metrics} yet — skipping curves")
    if os.path.exists(args.checkpoint):
        maps(args.checkpoint, ds["val"], size,
             os.path.join(args.out, "wafer_maps.png"), args.samples)
    else:
        print(f"  no {args.checkpoint} yet — skipping generated maps")


if __name__ == "__main__":
    main()
