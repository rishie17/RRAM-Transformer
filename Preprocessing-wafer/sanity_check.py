"""Phase 1 — human sanity gate.

Renders native 52x52 maps against their nearest-neighbour 32x32 and 16x16
resizes so a human can confirm that clusters and the disc boundary survive
downsampling before any pipeline gets built.

Maps are picked across distinct defect patterns rather than taken from the
front of the array (which is one pattern block), and thin-structure patterns
(Scratch, Edge-Ring, Donut) are prioritized because they are the ones
downsampling is most likely to destroy.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

import config
import wafer

CMAP = ListedColormap(["#f0f0f0", "#3d6fb0", "#e03c31"])
NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], CMAP.N)

# Patterns whose geometry is most at risk from downsampling, in priority order.
PRIORITY = ["Scratch", "Edge-Ring", "Donut", "Loc", "Edge-Loc", "Center", "Near-Full", "Random"]


def pick_samples(labels, n=10, seed=0):
    """One map per priority pattern (single-defect maps first), then mixed ones."""
    rng = np.random.default_rng(seed)
    picked, used_sigs = [], set()

    for name in PRIORITY:
        dim = config.DEFECT_PATTERN_NAMES.index(name)
        single = np.where((labels[:, dim] == 1) & (labels.sum(axis=1) == 1))[0]
        if single.size:
            picked.append((int(rng.choice(single)), name))

    mixed = np.where(labels.sum(axis=1) >= 2)[0]
    rng.shuffle(mixed)
    for idx in mixed:
        sig = tuple(labels[idx])
        if sig in used_sigs:
            continue
        used_sigs.add(sig)
        names = "+".join(config.DEFECT_PATTERN_NAMES[i] for i in np.where(labels[idx])[0])
        picked.append((int(idx), names))
        if len(picked) >= n:
            break

    return picked[:n]


def edge_figure(maps, labels, seed=0):
    """Focused panel on the boundary patterns, which the numbers flag as the
    ones downsampling actually hurts."""
    rng = np.random.default_rng(seed)
    sizes = [config.NATIVE_SIZE, 32, 16]
    picks = []
    for name in ("Edge-Ring", "Edge-Loc"):
        dim = config.DEFECT_PATTERN_NAMES.index(name)
        single = np.where((labels[:, dim] == 1) & (labels.sum(axis=1) == 1))[0]
        picks += [(int(i), name) for i in rng.choice(single, 4, replace=False)]

    fig, axes = plt.subplots(len(sizes), len(picks), figsize=(17, 7.2))
    for col, (idx, name) in enumerate(picks):
        m = wafer.sanitize(maps[idx])
        for row, size in enumerate(sizes):
            img = m if size == config.NATIVE_SIZE else wafer.resize_nn(m, size)
            ax = axes[row, col]
            ax.imshow(img, cmap=CMAP, norm=NORM, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"I = {wafer.morans_i(img):.3f}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{size}x{size}", fontsize=11, fontweight="bold")
        axes[0, col].set_title(f"#{idx}\n{name}", fontsize=9)

    fig.suptitle(
        "Phase 1 — boundary patterns under downsampling "
        "(does the edge ring stay a ring?)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.94])
    out = config.ROOT / "outputs" / "sanity_edge.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def main():
    data = np.load(config.WAFER_PATH)
    maps, labels = data["arr_0"], data["arr_1"]
    samples = pick_samples(labels, n=10, seed=config.WAFER_SPLIT_SEED)

    sizes = [config.NATIVE_SIZE, 32, 16]
    fig, axes = plt.subplots(len(sizes), len(samples), figsize=(22, 7.2))

    for col, (idx, name) in enumerate(samples):
        m = wafer.sanitize(maps[idx])
        for row, size in enumerate(sizes):
            img = m if size == config.NATIVE_SIZE else wafer.resize_nn(m, size)
            ax = axes[row, col]
            ax.imshow(img, cmap=CMAP, norm=NORM, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            live = int((img != config.NO_CELL).sum())
            faulty = int((img == config.FAULTY).sum())
            rate = faulty / live if live else 0.0
            ax.set_xlabel(f"{faulty}/{live} live = {rate:.1%}", fontsize=7)
            if col == 0:
                ax.set_ylabel(f"{size}x{size}", fontsize=11, fontweight="bold")
        label = name if len(name) <= 22 else name[:20] + "..."
        axes[0, col].set_title(f"#{idx}\n{label}", fontsize=8)

    handles = [
        Patch(facecolor="#f0f0f0", edgecolor="#999", label="0 no-cell"),
        Patch(facecolor="#3d6fb0", label="1 healthy"),
        Patch(facecolor="#e03c31", label="2 faulty"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(
        "Phase 1 sanity gate — nearest-neighbour downsampling of MixedWM38 "
        "(do clusters and the disc boundary survive?)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])

    out = config.ROOT / "outputs" / "sanity.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")

    print("\nfaulty-fraction of live cells, per sample and size:")
    header = "  ".join(f"{s}x{s}".rjust(7) for s in sizes)
    print(f"{'sample':<26}{header}")
    for idx, name in samples:
        m = wafer.sanitize(maps[idx])
        cells = []
        for size in sizes:
            img = m if size == config.NATIVE_SIZE else wafer.resize_nn(m, size)
            live = int((img != config.NO_CELL).sum())
            cells.append(f"{(img == config.FAULTY).sum() / live:.3f}".rjust(7))
        label = f"#{idx} {name}"
        print(f"{label[:25]:<26}{'  '.join(cells)}")

    edge_figure(maps, labels, seed=config.WAFER_SPLIT_SEED)


if __name__ == "__main__":
    main()
