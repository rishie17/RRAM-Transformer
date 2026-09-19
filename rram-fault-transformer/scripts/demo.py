"""Generate a defect map from the pretrained model, for live demos.

python scripts/demo.py --defect-rate 0.30 --clustering 0.45
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from model.transformer import FaultDistributionTransformer


def load(ckpt_path: str, device: torch.device):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    d_model = sd["ln_f.weight"].shape[0]
    n_layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("blocks.layers."))
    model = FaultDistributionTransformer(
        num_fault_types=config.WAFER_NUM_CLASSES,
        num_cond_params=config.WAFER_NUM_COND_PARAMS,
        d_model=d_model, n_layers=n_layers, n_heads=8 if d_model >= 256 else 4,
    ).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, d_model, n_layers


def ascii_map(grid: np.ndarray) -> str:
    """Terminal rendering — red block = faulty, dim block = healthy."""
    out = []
    for row in grid:
        out.append("".join("\033[31m██\033[0m" if c == 2 else "\033[38;5;252m██\033[0m"
                           for c in row))
    return "\n".join(out)


def moran(grid: np.ndarray) -> float:
    x = (grid == 2).astype(float)
    d = x - x.mean()
    num = sum((d * np.roll(np.roll(d, dy, 0), dx, 1)).sum()
              for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)))
    den = (d * d).sum()
    return float(num / (4 * den)) if den > 0 else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/pretrain_v2/best.pt")
    p.add_argument("--defect-rate", type=float, default=0.30,
                   help="fraction of cells that should be faulty, 0-1")
    p.add_argument("--clustering", type=float, default=0.30,
                   help="how clumped the defects should be, 0-1")
    p.add_argument("--n", type=int, default=1, help="maps to generate")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--size", type=int, default=config.WAFER_SIZE)
    p.add_argument("--save", default=None, help="optional PNG path")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, d_model, n_layers = load(args.checkpoint, dev)
    print(f"model: d_model={d_model} n_layers={n_layers} on {dev}")

    # sa1_ratio is a constant -1 sentinel in the wafer cache; keep it to match.
    cond = torch.tensor(
        [[args.defect_rate, args.clustering, -1.0]] * args.n,
        dtype=torch.float32, device=dev,
    )
    print(f"conditioning: defect_rate={args.defect_rate} clustering={args.clustering}")
    print(f"generating {args.n}x {args.size}x{args.size} "
          f"({args.size ** 2} sequential steps)...")

    t0 = time.time()
    grids = model.generate(cond, args.size, args.size, greedy=False,
                           temperature=args.temperature)
    grids = grids.cpu().numpy().reshape(args.n, args.size, args.size)
    elapsed = time.time() - t0

    for i, g in enumerate(grids):
        print(f"\n--- sample {i} ---")
        print(ascii_map(g))
        print(f"faulty {(g == 2).mean():.3f} (asked {args.defect_rate})  "
              f"Moran's I {moran(g):.3f} (asked {args.clustering})")
    print(f"\n{elapsed:.1f}s total, {elapsed / args.size ** 2 * 1000:.1f} ms/token")

    if args.save:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(["#eef1f4", "#3b7dd8", "#c8553d"])
        fig, axes = plt.subplots(1, args.n, figsize=(2.4 * args.n, 2.8), squeeze=False)
        for ax, g in zip(axes[0], grids):
            ax.imshow(g, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"faulty {(g == 2).mean():.2f}", fontsize=9)
        fig.suptitle(f"defect_rate={args.defect_rate}  clustering={args.clustering}",
                     fontweight="bold")
        fig.tight_layout()
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"wrote {args.save}")


if __name__ == "__main__":
    main()
