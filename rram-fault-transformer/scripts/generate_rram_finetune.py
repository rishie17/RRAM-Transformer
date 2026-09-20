"""Build the RRAM fine-tuning set (typed 32x32 maps, 7-dim conditioning).

python scripts/generate_rram_finetune.py --n 10000
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data.generator import generate_rram_dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--size", type=int, default=config.RRAM_SIZE)
    p.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    p.add_argument("--out", default="data_generated/rram_finetune.pkl")
    args = p.parse_args()

    tokens, cond, requested = generate_rram_dataset(args.n, args.size, args.seed)
    print(f"{len(tokens)} maps of {args.size}x{args.size}")

    # Additivity check: coupling is a type inside the defect budget, not extra
    # faults on top of it, so produced rate must track the requested one.
    produced = cond[:, 0]
    err = np.abs(produced - requested)
    print(f"\ndefect_rate requested vs produced: mean abs err {err.mean():.4f}, "
          f"max {err.max():.4f}")
    print(f"  {'PASS' if err.mean() <= 0.02 else 'FAIL'} (additivity, tolerance 0.02)")

    counts = np.bincount(tokens.ravel().astype(np.int64),
                         minlength=config.NUM_FAULT_TYPES)
    faulty_total = counts[1:].sum()
    print("\nfault-type distribution (share of faulty cells):")
    for name, i in config.FAULT_TYPE_TO_IDX.items():
        if i == 0:
            continue
        print(f"  {name:<9} {counts[i] / faulty_total:.4f}")
    ratio = counts[config.FAULT_TYPE_TO_IDX['SA1']] / max(
        counts[config.FAULT_TYPE_TO_IDX['SA0']], 1)
    print(f"\nSA1:SA0 = {ratio:.2f}  (target {config.SA1_SA0_TARGET_RATIO:.2f})")
    print(f"overall faulty fraction: {faulty_total / tokens.size:.4f}")

    print("\nconditioning ranges:")
    for k, i in zip(config.RRAM_COND_KEYS, range(cond.shape[1])):
        print(f"  {k:<20} {cond[:, i].min():+.3f} .. {cond[:, i].max():+.3f}  "
              f"mean {cond[:, i].mean():+.3f}")

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(tokens))
    n_val = max(int(0.1 * len(tokens)), 1)
    splits = {"val": order[:n_val], "train": order[n_val:]}
    payload = {"meta": {
        "size": args.size,
        "cond_keys": config.RRAM_COND_KEYS,
        "classes": {i: n for n, i in config.FAULT_TYPE_TO_IDX.items()},
        "sa1_sa0_ratio": float(ratio),
        "n": int(len(tokens)),
    }}
    for name, sel in splits.items():
        payload[name] = {"tokens": tokens[sel], "conditioning": cond[sel],
                         "requested_defect_rate": requested[sel]}
        print(f"  {name}: {len(sel)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nwrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
