"""Step 2 — build the three map banks.

python -m benchmark.banks --per-condition 500
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark.sampling import NONE_IDX, bank_stats, load_generator, morans_i, sample
from data.generator import generate_rram_map

DEFECT_RATES = (0.05, 0.10)
CLUSTERINGS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
OUT = "benchmark/banks"


def iid_bank(n, size, rate, type_mix, rng):
    """Uniform random faults — the field-standard baseline.

    The fault-type mix is copied from what the generator actually produced at
    this condition, not from the target mix, so any recovery difference is
    attributable to spatial arrangement rather than to a harsher type mix.
    """
    maps = np.zeros((n, size, size), dtype=np.int8)
    k = int(round(rate * size * size))
    mix = np.asarray(type_mix, dtype=np.float64)
    mix = mix / mix.sum() if mix.sum() > 0 else None
    for i in range(n):
        idx = rng.choice(size * size, size=k, replace=False)
        types = (rng.choice(config.NUM_FAULT_TYPES, size=k, p=mix) if mix is not None
                 else np.full(k, config.FAULT_TYPE_TO_IDX["SA1"]))
        maps[i].ravel()[idx] = types
    return maps


def simulator_bank(n, size, rate, rng):
    """generator.py at default params, defect rate pinned to `rate`."""
    maps = np.zeros((n, size, size), dtype=np.int8)
    lo, hi = config.RRAM_DEFECT_RATE_RANGE
    config.RRAM_DEFECT_RATE_RANGE = (rate, rate)
    try:
        for i in range(n):
            m, _ = generate_rram_map(size, rng)
            maps[i] = m.astype(np.int8)
    finally:
        config.RRAM_DEFECT_RATE_RANGE = (lo, hi)
    return maps


def main() -> None:
    global DEFECT_RATES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-condition", type=int, default=500)
    p.add_argument("--checkpoint", default="checkpoints/ft_lrbody_1e4/best.pt")
    p.add_argument("--size", type=int, default=config.RRAM_SIZE)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--defect-rates", type=float, nargs="+", default=list(DEFECT_RATES),
                   help="override the defect rates to build")
    args = p.parse_args()

    DEFECT_RATES = tuple(args.defect_rates)

    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_generator(args.checkpoint, dev)
    rng = np.random.default_rng(args.seed)
    # The four mechanism knobs are held at the fine-tune set's means so that
    # only defect rate and clustering vary across the sweep.
    base = [0.0, 0.0, 0.23, 0.15, 0.0, 0.34, 0.19]

    stats, banks = {}, {}
    # Each condition is written to its own .npy as it completes, and an existing
    # file is loaded instead of regenerated. A 15h build does not survive a
    # Kaggle session cap or a crash otherwise, and a partial bank stays usable.
    parts = os.path.join(OUT, "parts")
    os.makedirs(parts, exist_ok=True)
    print("=== generator bank ===", flush=True)
    for dr in DEFECT_RATES:
        for cl in CLUSTERINGS:
            key = f"gen_dr{dr}_cl{cl}"
            part = os.path.join(parts, f"{key}.npy")
            if os.path.exists(part):
                maps = np.load(part)
                print(f"  {key}: resumed from {part}", flush=True)
            else:
                cond = np.array([[dr, cl] + base[2:]] * args.per_condition,
                                dtype=np.float32)
                maps = sample(model, cond, args.size, dev, batch=args.batch,
                              verbose=True)
                np.save(part, maps)
            banks[key] = maps
            stats[key] = bank_stats(maps)
            print(f"  {key}: dr {stats[key]['defect_rate']:.4f} "
                  f"I {stats[key]['morans_i']:.4f}", flush=True)

    print("=== iid + simulator banks ===", flush=True)
    mid = CLUSTERINGS[len(CLUSTERINGS) // 2]
    for dr in DEFECT_RATES:
        # Match the iid type mix to the generator's mix at the mid clustering.
        mix = stats[f"gen_dr{dr}_cl{mid}"]["type_mix"]
        for name, maps in (
            (f"iid_dr{dr}", iid_bank(args.per_condition, args.size, dr, mix, rng)),
            (f"sim_dr{dr}", simulator_bank(args.per_condition, args.size, dr, rng)),
        ):
            banks[name] = maps
            stats[name] = bank_stats(maps)
            print(f"  {name}: dr {stats[name]['defect_rate']:.4f} "
                  f"I {stats[name]['morans_i']:.4f}", flush=True)

    with open(f"{OUT}/banks.pkl", "wb") as f:
        pickle.dump(banks, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(f"{OUT}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("\n=== Step 2 acceptance ===")
    ok = True
    for dr in DEFECT_RATES:
        produced = [stats[f"gen_dr{dr}_cl{c}"]["defect_rate"] for c in CLUSTERINGS]
        mis = [stats[f"gen_dr{dr}_cl{c}"]["morans_i"] for c in CLUSTERINGS]
        drift = max(abs(np.array(produced) - dr))
        mono = all(b >= a - 1e-3 for a, b in zip(mis, mis[1:]))
        print(f"  dr={dr}: max |produced-target| {drift:.4f} (<=0.01? "
              f"{'PASS' if drift <= 0.01 else 'FAIL'}); "
              f"Moran's I monotonic? {'PASS' if mono else 'FAIL'}")
        print(f"    produced dr {np.round(produced,4).tolist()}")
        print(f"    produced I  {np.round(mis,4).tolist()}")
        ok = ok and drift <= 0.01 and mono
    print(f"  OVERALL: {'PASS' if ok else 'FAIL — benchmark rests on this, stop'}")
    with open(f"{OUT}/acceptance.txt", "w") as f:
        f.write("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
