"""Phase 2 acceptance — unit-run the preprocessing module on 100 maps."""

import numpy as np

import config
import wafer


def main():
    data = np.load(config.WAFER_PATH)
    maps, labels = data["arr_0"][:100], data["arr_1"][:100]

    print("--- invariants ---")
    m = wafer.sanitize(maps[0].astype(np.int8))
    r = wafer.resize_nn(m, config.WAFER_SIZE)

    single = wafer.dihedral(r)
    batch = wafer.dihedral_batch(r[None])
    assert np.array_equal(single, batch), "dihedral single/batch disagree"
    assert len({t.tobytes() for t in single}) <= 8
    print(f"dihedral: single == batch, {len({t.tobytes() for t in single})} distinct of 8")

    # Conditioning is computed once per map and tiled, which is only valid if
    # the symmetries leave it unchanged.
    base = wafer.map_conditioning(r)
    for i, t in enumerate(single):
        got = wafer.map_conditioning(t)
        assert np.allclose(base, got, atol=1e-6), (i, base, got)
    print(f"conditioning invariant under all 8 symmetries: {base}")

    assert np.array_equal(wafer.resize_nn_batch(m[None], 32)[0], wafer.resize_nn(m, 32))
    print("resize_nn: single == batch")

    flat = wafer.to_tokens(single)
    assert flat.shape == (8, config.WAFER_SIZE ** 2)
    assert np.array_equal(flat[0].reshape(config.WAFER_SIZE, config.WAFER_SIZE), single[0])
    print(f"to_tokens: {single.shape} -> {flat.shape}, row-major round-trip ok")

    print("\n--- preprocess on 100 maps ---")
    X, C, y, groups = wafer.preprocess(maps, labels)
    n_src = int(groups.max()) + 1
    print(f"input maps:      {len(maps)}")
    print(f"kept after filter: {n_src}  (dropped {len(maps) - n_src})")
    print(f"X {X.shape} {X.dtype}   C {C.shape} {C.dtype}   y {y.shape} {y.dtype}")
    print(f"augmentation factor: {len(X) / n_src:.1f}x")

    counts = np.bincount(X.ravel().astype(np.int64), minlength=3)
    total = counts.sum()
    print("\nper-class balance:")
    for value, name in config.WAFER_CLASSES.items():
        print(f"  {value} {name:<9} {counts[value]:>9}  {counts[value]/total:6.2%}")
    live = total - counts[config.NO_CELL]
    print(f"  faulty as fraction of LIVE cells: {counts[config.FAULTY]/live:.2%}")

    print("\nconditioning ranges:")
    for i, key in enumerate(config.COND_KEYS):
        col = C[:, i]
        print(f"  {key:<20} min={col.min():7.4f}  mean={col.mean():7.4f}  max={col.max():7.4f}")

    print(f"\npattern ids present: {len(np.unique(y))} distinct")

    splits = wafer.stratified_split(X, C, y, groups)
    print("\nsplit sizes (by source map):")
    for name, s in splits.items():
        src = len(np.unique(s["groups"]))
        print(f"  {name:<6} {len(s['X']):>5} rows  {src:>4} source maps  {src/n_src:6.1%}")

    train_g = set(splits["train"]["groups"].tolist())
    for other in ("val", "test"):
        overlap = train_g & set(splits[other]["groups"].tolist())
        assert not overlap, f"source-map leak between train and {other}"
    print("no source-map leakage between splits")


if __name__ == "__main__":
    main()
