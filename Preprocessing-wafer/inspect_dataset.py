"""Phase 0 — inspect the raw MixedWM38 archive before assuming anything.

Prints keys, shapes, dtypes, value ranges and the label encoding so the
{0:no-cell, 1:healthy, 2:faulty} assumption can be confirmed or rejected.
"""

import numpy as np

import config


def main() -> None:
    data = np.load(config.WAFER_PATH)
    print(f"file: {config.WAFER_PATH}")
    print(f"keys: {data.files}\n")

    for key in data.files:
        arr = data[key]
        print(f"[{key}] shape={arr.shape} dtype={arr.dtype}")
        uniq = np.unique(arr)
        shown = uniq if uniq.size <= 20 else uniq[:20]
        print(f"  unique values ({uniq.size}): {shown}{' ...' if uniq.size > 20 else ''}")
        print(f"  min={arr.min()} max={arr.max()}\n")

    maps = data[data.files[0]]
    labels = data[data.files[1]]

    print("--- map format checks ---")
    print(f"grid: {maps.shape[1]}x{maps.shape[2]} (expected {config.NATIVE_SIZE})")
    print(f"values subset of {{0,1,2}}: {set(np.unique(maps)) <= {0, 1, 2}}")

    counts = np.bincount(maps[:2000].ravel().astype(np.int64), minlength=3)
    frac = counts / counts.sum()
    for value, name in config.WAFER_CLASSES.items():
        print(f"  class {value} ({name}): {frac[value]:.4f} of cells (first 2000 maps)")

    print("\n--- label format checks ---")
    print(f"label shape: {labels.shape}  (multi-hot over 8 defect types expected)")
    print(f"label values: {np.unique(labels)}")
    per_map = labels.sum(axis=1)
    print(f"active defect dims per map: min={per_map.min()} max={per_map.max()}")
    print(f"distinct label signatures: {len(np.unique(labels, axis=0))}")
    print(f"all-zero labels (normal pattern): {int((per_map == 0).sum())}")
    for i, name in enumerate(config.DEFECT_PATTERN_NAMES):
        print(f"  dim {i} ({name}): {int(labels[:, i].sum())} maps")


if __name__ == "__main__":
    main()
