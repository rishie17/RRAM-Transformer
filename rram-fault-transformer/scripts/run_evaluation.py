"""Full evaluation pipeline: generate a comparison figure + distribution
stats for random vs model-generated vs physics-based-reference fault maps.

Does NOT run evaluation/validate.py's TCAS-II comparison — that requires an
implementation of the FaultToleranceFramework adapter (see validate.py's
docstring), which is lab-framework-specific and not wired up here.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import config
from data.generator import generate_fault_distribution
from evaluation.compare import compare_distributions
from evaluation.visualize import compare_fault_maps, plot_fault_type_histogram


def _random_baseline_map(rows: int, cols: int, defect_rate: float, rng: np.random.Generator) -> np.ndarray:
    """Uniform random fault injection baseline: each cell independently
    defective with probability defect_rate, fault type picked uniformly
    at random from the non-'none' types."""
    mat = np.zeros((rows, cols), dtype=np.int64)
    mask = rng.random((rows, cols)) < defect_rate
    fault_codes = rng.integers(1, config.NUM_FAULT_TYPES, size=mask.sum())
    mat[mask] = fault_codes
    return mat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=str, help="pickle of model-generated fault maps (from generate_faults.py)")
    parser.add_argument("--num-reference", type=int, default=100)
    parser.add_argument("--rows", type=int, default=config.CROSSBAR_ROWS)
    parser.add_argument("--cols", type=int, default=config.CROSSBAR_COLS)
    parser.add_argument("--defect-rate", type=float, default=0.05)
    parser.add_argument("--out-dir", type=str, default="eval_results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(config.RANDOM_SEED)

    reference_maps = [
        generate_fault_distribution(
            rows=args.rows,
            cols=args.cols,
            defect_rate=args.defect_rate,
            length_var=0.05,
            area_var=0.05,
            doping_var=0.05,
            bridge_prob=0.02,
            seed=int(rng.integers(0, 2 ** 31 - 1)),
        ).fault_map
        for _ in range(args.num_reference)
    ]
    baseline_maps = [
        _random_baseline_map(args.rows, args.cols, args.defect_rate, rng)
        for _ in range(args.num_reference)
    ]

    if args.generated:
        with open(args.generated, "rb") as f:
            generated_maps = list(pickle.load(f))
    else:
        print("--generated not provided; using the physics-based reference "
              "generator's output as a stand-in for 'generated' so the "
              "comparison pipeline can be smoke-tested end to end.")
        generated_maps = reference_maps

    stats = compare_distributions(generated_maps, baseline_maps, reference_maps)
    print("Comparison stats:")
    for group, metrics in stats.items():
        print(f"  {group}:")
        for k, v in metrics.items():
            print(f"    {k}: {v:.4f}")

    fig = compare_fault_maps(
        [baseline_maps[0], generated_maps[0], reference_maps[0]],
        ["random baseline", "generated", "physics-based reference"],
        suptitle="Fault distribution comparison (single sample)",
    )
    fig.savefig(os.path.join(args.out_dir, "fault_map_comparison.png"), dpi=150)

    hist_ax = plot_fault_type_histogram(
        [baseline_maps, generated_maps, reference_maps],
        ["random baseline", "generated", "physics-based reference"],
    )
    hist_ax.figure.savefig(os.path.join(args.out_dir, "fault_type_histogram.png"), dpi=150)

    print(f"Saved figures to {args.out_dir}/")


if __name__ == "__main__":
    main()
