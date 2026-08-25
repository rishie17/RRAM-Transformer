"""CLI to generate a synthetic fault-distribution dataset and save it to disk."""

from __future__ import annotations

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data.generator import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=config.NUM_SAMPLES)
    parser.add_argument("--rows", type=int, default=config.CROSSBAR_ROWS)
    parser.add_argument("--cols", type=int, default=config.CROSSBAR_COLS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(config.DATA_DIR, "fault_distributions.pkl"),
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print(
        f"Generating {args.num_samples} samples "
        f"({args.rows}x{args.cols}, seed={args.seed})..."
    )
    dataset = generate_dataset(
        num_samples=args.num_samples,
        rows=args.rows,
        cols=args.cols,
        seed=args.seed,
    )

    with open(args.out, "wb") as f:
        pickle.dump(dataset, f)

    rates = [s.metadata["actual_defect_rate"] for s in dataset]
    print(f"Saved {len(dataset)} samples to {args.out}")
    print(
        f"Actual defect rate: mean={sum(rates) / len(rates):.4f}, "
        f"min={min(rates):.4f}, max={max(rates):.4f}"
    )


if __name__ == "__main__":
    main()
