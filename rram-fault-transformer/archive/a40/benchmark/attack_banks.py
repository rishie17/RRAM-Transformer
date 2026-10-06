"""A15 throughput, and the X3 replication banks / X4 training pool (pre-registered in paper/attack/PREREG.md).

A15: one timed sample() call per batch size (4 maps at batch 1, else `batch` maps); OOM reported as OOM.
X3:  B1 = ft_lrbody_1e4, torch seed 101; B2 = seed_pre_2, torch seed 202; dr 0.05, requested I {0.0, 0.4}.
X4:  pool = ft_lrbody_1e4, torch seed 303, dr 0.05, requested I {0.0, 0.1, 0.2, 0.3, 0.4} x 200 maps.
Conditioning row as benchmark/banks.py: [dr, cl, 0.23, 0.15, 0.0, 0.34, 0.19].
Each condition is saved to benchmark/attack_banks/<name>.npy and never regenerated if present.

python -m benchmark.attack_banks --throughput
python -m benchmark.attack_banks --job x3b1 --n 500 --batch 128
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.sampling import load_generator, sample

OUT = "benchmark/attack_banks"
BANK_MODEL = "checkpoints/ft_lrbody_1e4/best.pt"
JOBS = {  # name -> (checkpoint, torch seed, levels, maps per level or None = --n)
    "x3b1": (BANK_MODEL, 101, [0.0, 0.4], None),
    "x3b2": ("checkpoints/seed_pre_2/best.pt", 202, [0.0, 0.4], None),
    "x4pool": (BANK_MODEL, 303, [0.0, 0.1, 0.2, 0.3, 0.4], 200),
}


def row(dr, cl):
    return [dr, cl, 0.23, 0.15, 0.0, 0.34, 0.19]


def throughput(dev):
    model = load_generator(BANK_MODEL, dev)
    out = {}
    for b in (1, 32, 128):
        n = 4 if b == 1 else b
        cond = np.array([row(0.05, 0.2)] * n, dtype=np.float32)
        try:
            torch.cuda.synchronize(); t0 = time.time()
            sample(model, cond, 32, dev, batch=b)
            torch.cuda.synchronize(); el = time.time() - t0
            out[str(b)] = {"maps_per_s": n / el, "seconds": el, "maps": n,
                           "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            out[str(b)] = {"error": type(e).__name__}
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        print(b, out[str(b)], flush=True)
    return {"device": torch.cuda.get_device_name(0), "batches": out}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--throughput", action="store_true")
    p.add_argument("--job", choices=list(JOBS))
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--dr", type=float, default=0.05)
    args = p.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    if args.throughput:
        res = throughput(dev)
        name = res["device"].replace(" ", "_")
        with open(f"{OUT}/throughput_{name}.json", "w") as f:
            json.dump(res, f, indent=1)
        return
    ckpt, seed, levels, per = JOBS[args.job]
    per = per or args.n
    model = load_generator(ckpt, dev)
    torch.manual_seed(seed)
    for cl in levels:
        path = f"{OUT}/{args.job}_dr{args.dr}_cl{cl}.npy"
        if os.path.exists(path):
            print(f"{path} exists, skipping", flush=True)
            continue
        t0 = time.time()
        maps = sample(model, np.array([row(args.dr, cl)] * per, dtype=np.float32), 32, dev,
                      batch=args.batch)
        np.save(path, maps)
        print(f"{path}: {len(maps)} maps in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
