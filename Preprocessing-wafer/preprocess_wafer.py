"""Phase 3 — build the cached wafer pretraining tensors.

    python preprocess_wafer.py --limit 2000    # smoke run
    python preprocess_wafer.py                 # full run
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

import config
import wafer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=config.WAFER_SIZE,
                   help=f"output grid size (default {config.WAFER_SIZE})")
    p.add_argument("--thresh", type=float, default=config.HEALTHY_FILTER_THRESH,
                   help="drop maps whose faulty fraction of live cells is below this")
    p.add_argument("--out", type=str, default=str(config.WAFER_OUT),
                   help="output pickle path")
    p.add_argument("--limit", type=int, default=None,
                   help="use a random subset of N maps for a quick run")
    p.add_argument("--seed", type=int, default=config.WAFER_SPLIT_SEED)
    return p.parse_args()


def summarize(X, C):
    counts = np.bincount(X.ravel().astype(np.int64), minlength=3)
    live = int(counts[config.HEALTHY] + counts[config.FAULTY])
    hist, edges = np.histogram(C[:, 0], bins=20, range=(0.0, 1.0))
    return {
        "rows": int(len(X)),
        "cell_counts": {config.WAFER_CLASSES[v]: int(counts[v]) for v in config.WAFER_CLASSES},
        "cell_fractions": {
            config.WAFER_CLASSES[v]: float(counts[v] / counts.sum()) for v in config.WAFER_CLASSES
        },
        "faulty_fraction_of_live": float(counts[config.FAULTY] / live) if live else 0.0,
        "defect_rate": {
            "mean": float(C[:, 0].mean()),
            "min": float(C[:, 0].min()),
            "max": float(C[:, 0].max()),
            "histogram": {"counts": hist.tolist(), "bin_edges": edges.round(4).tolist()},
        },
        "morans_i": {
            "mean": float(C[:, 1].mean()),
            "min": float(C[:, 1].min()),
            "max": float(C[:, 1].max()),
        },
    }


def main():
    args = parse_args()
    started = time.time()

    data = np.load(config.WAFER_PATH)
    maps, labels = data["arr_0"], data["arr_1"]
    print(f"loaded {maps.shape} from {config.WAFER_PATH}")

    if args.limit and args.limit < len(maps):
        # Random, not head: the archive is ordered in per-pattern blocks, so
        # the first N maps are all one pattern and would make the stratified
        # split and its QA meaningless.
        rng = np.random.default_rng(args.seed)
        pick = np.sort(rng.choice(len(maps), args.limit, replace=False))
        maps, labels = maps[pick], labels[pick]
        print(f"limited to a random {args.limit} maps")

    n_in = len(maps)
    X, C, y, groups = wafer.preprocess(maps, labels, size=args.size, thresh=args.thresh)
    n_src = int(groups.max()) + 1
    print(f"kept {n_src}/{n_in} maps after healthy filter (thresh={args.thresh}), "
          f"augmented 8x -> {len(X)} rows of {args.size}x{args.size}")

    splits = wafer.stratified_split(X, C, y, groups, seed=args.seed)

    _, sig_names = wafer.pattern_ids(labels)
    payload = {"meta": {
        "size": args.size,
        "thresh": args.thresh,
        "seed": args.seed,
        "source": str(config.WAFER_PATH),
        "source_maps": n_src,
        "cond_keys": config.COND_KEYS,
        "classes": config.WAFER_CLASSES,
        "pattern_signatures": sig_names,
        "note": "X stored as int8 tokens (N, size*size); cast to int64 for embedding lookup",
    }}

    stats = {"meta": payload["meta"], "splits": {}}
    print("\nsplit sizes:")
    for name, s in splits.items():
        payload[name] = {
            "tokens": wafer.to_tokens(s["X"]),
            "conditioning": s["C"],
            "pattern_id": s["y"],
            "source_map": s["groups"],
        }
        stats["splits"][name] = summarize(s["X"], s["C"])
        stats["splits"][name]["source_maps"] = int(len(np.unique(s["groups"])))
        stats["splits"][name]["pattern_classes"] = int(len(np.unique(s["y"])))
        print(f"  {name:<6} {len(s['X']):>7} rows  "
              f"{len(np.unique(s['groups'])):>6} source maps  "
              f"{len(np.unique(s['y'])):>3} pattern classes")

    out = Path(args.out)
    if not out.is_absolute():
        out = config.ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    stats_path = out.with_name(out.stem + "_stats.json")
    with open(stats_path, "w") as fh:
        json.dump(stats, fh, indent=2)

    print(f"\nwrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {stats_path}")
    print(f"done in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
