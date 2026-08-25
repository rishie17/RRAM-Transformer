"""Fault map visualization."""

from __future__ import annotations

from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import config

# Distinct color per fault type; index 0 ("none") is near-white so healthy
# cells recede visually and faults pop out.
_FAULT_COLORS = [
    "#f2f2f2",  # none
    "#e6194b",  # SA0
    "#3cb44b",  # SA1
    "#4363d8",  # SA2
    "#f58231",  # SA3
    "#911eb4",  # SW_slow
    "#46f0f0",  # SW_fast
    "#f032e6",  # Deep0
    "#bcf60c",  # Deep3
    "#008080",  # Coupling
]
_CMAP = ListedColormap(_FAULT_COLORS[: config.NUM_FAULT_TYPES])


def plot_fault_map(fault_map: np.ndarray, ax: Optional[plt.Axes] = None, title: str = "") -> plt.Axes:
    """Heatmap of a single (rows, cols) fault-type-code matrix, color-coded
    by fault type."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    ax.imshow(fault_map, cmap=_CMAP, vmin=0, vmax=config.NUM_FAULT_TYPES - 1)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def _legend_handles() -> list[Patch]:
    return [
        Patch(facecolor=_FAULT_COLORS[i], label=name)
        for i, name in enumerate(config.FAULT_TYPES)
    ]


def compare_fault_maps(
    maps: Sequence[np.ndarray], titles: Sequence[str], suptitle: str = ""
) -> plt.Figure:
    """Side-by-side heatmaps, e.g. random vs generated vs ground truth."""
    n = len(maps)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, fault_map, title in zip(axes, maps, titles):
        plot_fault_map(fault_map, ax=ax, title=title)

    fig.legend(handles=_legend_handles(), loc="lower center", ncol=min(len(config.FAULT_TYPES), 5))
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def plot_fault_type_histogram(
    fault_maps: Sequence[Sequence[np.ndarray]], labels: Sequence[str], ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """Grouped bar chart of fault-type frequency across one or more sets of
    fault maps (e.g. random baseline vs model-generated vs ground truth).

    `fault_maps` is a sequence of groups, one per label — each group is a
    sequence of (rows, cols) fault-map arrays.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    num_types = config.NUM_FAULT_TYPES
    x = np.arange(num_types)
    width = 0.8 / len(fault_maps)

    for i, (maps, label) in enumerate(zip(fault_maps, labels)):
        stacked = np.stack([m.reshape(-1) for m in maps])
        counts = np.bincount(stacked.reshape(-1), minlength=num_types)
        freqs = counts / counts.sum()
        ax.bar(x + i * width, freqs, width=width, label=label)

    ax.set_xticks(x + width * (len(fault_maps) - 1) / 2)
    ax.set_xticklabels(config.FAULT_TYPES, rotation=45, ha="right")
    ax.set_ylabel("frequency")
    ax.legend()
    return ax
