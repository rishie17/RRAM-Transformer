"""Wafer-map preprocessing for transformer pretraining.

Turns MixedWM38 defect maps into cached tensors over 3 classes
{0:no-cell, 1:healthy, 2:faulty}. The wafer stage teaches clustering
geometry only; RRAM fault *types* arrive later in physics fine-tuning.

Handoff to the RRAM fine-tuning stage
-------------------------------------
- Wafer vocab is 3 classes. At RRAM fine-tune: re-init the token embedding
  and the output head to the ~10 typed fault classes, KEEP the transformer
  body, and fine-tune at a lower LR (freeze the lower layers for the first
  1-2 epochs).
- The conditioning vector is shared across both stages. ``sa1_ratio`` is a
  -1 sentinel here (binary wafer data carries no fault typing) and becomes a
  real value at the RRAM stage. The slot stays so the input head does not
  change shape between stages.
- Row/column opens-and-shorts, coupling and SA0/SA1 typing enter via
  ``generator.py`` at fine-tune time, NOT here.
"""

import numpy as np

import config


def sanitize(maps):
    """Clamp stray value-3 cells to faulty (2).

    MixedWM38 documents a {0,1,2} encoding, but 214 cells across 105 maps
    (indices 33003-34934, the GAN-balanced Random/Near-Full patterns) hold a
    3. Those cells sit inside faulty clusters -- every non-3 neighbour of a
    3-cell is itself faulty -- so they are generator quantization overshoot,
    not a fourth class. Clamping keeps 97 of the 866 rare Random maps that
    dropping them would cost.
    """
    return np.minimum(maps, config.FAULTY)


def resize_nn(m, size=config.WAFER_SIZE):
    """Nearest-neighbour resize of a single map to ``size`` x ``size``.

    Classes are discrete, so no interpolation is permissible -- averaging
    would invent cell states that do not exist. The whole map is resampled;
    cropping is never an option because it destroys the edge-ring and
    boundary clusters that are the point of the wafer stage.
    """
    rows = np.linspace(0, m.shape[0] - 1, size).round().astype(int)
    cols = np.linspace(0, m.shape[1] - 1, size).round().astype(int)
    return m[np.ix_(rows, cols)]


def resize_nn_batch(maps, size=config.WAFER_SIZE):
    """Vectorized :func:`resize_nn` over a stack of maps ``(N, H, W)``."""
    rows = np.linspace(0, maps.shape[1] - 1, size).round().astype(int)
    cols = np.linspace(0, maps.shape[2] - 1, size).round().astype(int)
    return maps[:, rows][:, :, cols]


def morans_i(m):
    """Moran's I of the faulty mask over LIVE cells, 4-connected adjacency.

    Positive = faults cluster spatially, ~0 = spatially random, negative =
    faults spread apart. Same formula and adjacency as
    ``evaluation/compare.py::spatial_autocorrelation``, each undirected pair
    counted once, so wafer-stage and RRAM-stage numbers stay comparable -- on
    a crossbar every cell is live, so this reduces exactly to that function.

    no-cell is excluded from the value vector AND the neighbour graph. Counting
    the off-disc background as coherent not-faulty inflated the label (18% of
    its value was disc geometry) and pushed its range to 0.809, well past the
    ~0.44 a dense generated map can physically reach -- so the model was
    trained against partly unreachable targets and learned a ~0.26 slope.
    """
    live = m != config.NO_CELL
    n = int(live.sum())
    if n == 0:
        return float("nan")

    faulty = (m == config.FAULTY).astype(np.float64)
    dev = (faulty - faulty[live].mean()) * live
    denom = (dev ** 2).sum()
    if denom == 0:
        return float("nan")

    numer = (dev[:, :-1] * dev[:, 1:]).sum() + (dev[:-1, :] * dev[1:, :]).sum()
    weight_sum = (live[:, :-1] & live[:, 1:]).sum() + (live[:-1, :] & live[1:, :]).sum()
    if weight_sum == 0:
        return float("nan")
    return float((n / weight_sum) * (numer / denom))


def morans_i_batch(maps):
    """Vectorized :func:`morans_i` over a stack of maps ``(N, H, W)``."""
    live = maps != config.NO_CELL
    n = live.sum(axis=(1, 2))
    faulty = (maps == config.FAULTY).astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n > 0, (faulty * live).sum(axis=(1, 2)) / np.maximum(n, 1), 0.0)
    # Zeroing the deviation off-disc drops those cells from every pair product,
    # so only the weight count needs the mask applied explicitly.
    dev = (faulty - mean[:, None, None]) * live
    denom = (dev ** 2).sum(axis=(1, 2))

    numer = (dev[:, :, :-1] * dev[:, :, 1:]).sum(axis=(1, 2))
    numer += (dev[:, :-1, :] * dev[:, 1:, :]).sum(axis=(1, 2))
    weight_sum = (live[:, :, :-1] & live[:, :, 1:]).sum(axis=(1, 2))
    weight_sum += (live[:, :-1, :] & live[:, 1:, :]).sum(axis=(1, 2))

    with np.errstate(divide="ignore", invalid="ignore"):
        bad = (denom == 0) | (weight_sum == 0) | (n == 0)
        return np.where(
            bad, np.nan, (n / np.maximum(weight_sum, 1)) * (numer / np.maximum(denom, 1e-12))
        )


def is_mostly_healthy(m, thresh=config.HEALTHY_FILTER_THRESH):
    """True if the faulty fraction of LIVE cells falls below ``thresh``.

    Such maps carry no clustering signal, so they are dropped. This is a
    floor on signal, NOT class rebalancing -- resampling cells to balance
    classes would destroy the spatial structure that is the entire point.
    Imbalance is handled downstream by the focal/weighted loss.
    """
    live = int((m != config.NO_CELL).sum())
    if live == 0:
        return True
    return (m == config.FAULTY).sum() / live < thresh


def dihedral(m):
    """The 8 rotation/reflection symmetries of a square map.

    Valid augmentation here because wafer clustering is ~isotropic: a defect
    ring is a ring at any orientation. Returns ``(8, size, size)``.
    """
    rots = [np.rot90(m, k) for k in range(4)]
    flipped = [np.rot90(np.flipud(m), k) for k in range(4)]
    return np.stack(rots + flipped)


def dihedral_batch(maps):
    """Apply all 8 symmetries to a stack ``(N, S, S)`` -> ``(8N, S, S)``.

    Transform-major layout: rows ``[i*N : (i+1)*N]`` are the i-th symmetry of
    every map, so the source map of row ``r`` is ``r % N``. Splitting must
    group by that index or a map's own rotations leak across splits.
    """
    rots = [np.rot90(maps, k, axes=(1, 2)) for k in range(4)]
    flipped = [np.rot90(maps[:, ::-1], k, axes=(1, 2)) for k in range(4)]
    return np.concatenate(rots + flipped)


def map_conditioning(m):
    """Conditioning vector ``[defect_rate, clustering_strength, sa1_ratio]``.

    Computed on the RESIZED map so it describes exactly what the model sees.
    ``sa1_ratio`` is the -1 sentinel: binary wafer data carries no fault
    typing, so the model learns to ignore the slot at this stage and it
    takes real values at RRAM fine-tune without reshaping the input head.
    """
    live = int((m != config.NO_CELL).sum())
    defect_rate = (m == config.FAULTY).sum() / live if live else 0.0
    clustering = morans_i(m)
    if not np.isfinite(clustering):
        clustering = 0.0
    return np.array(
        [defect_rate, clustering, config.SA1_RATIO_SENTINEL], dtype=np.float32
    )


def map_conditioning_batch(maps):
    """Vectorized :func:`map_conditioning` over a stack ``(N, S, S)``."""
    live = (maps != config.NO_CELL).sum(axis=(1, 2))
    faulty = (maps == config.FAULTY).sum(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        defect_rate = np.where(live > 0, faulty / np.maximum(live, 1), 0.0)
    clustering = np.nan_to_num(morans_i_batch(maps), nan=0.0)
    sa1 = np.full(len(maps), config.SA1_RATIO_SENTINEL)
    return np.stack([defect_rate, clustering, sa1], axis=1).astype(np.float32)


def pattern_ids(labels):
    """Map each multi-hot defect label to an integer id for its signature.

    Returns ``(ids, signatures)`` where ``signatures[i]`` is the stringified
    multi-hot tuple for id ``i``. MixedWM38 has 38 such signatures.
    """
    sigs, ids = np.unique(labels, axis=0, return_inverse=True)
    names = ["".join(str(int(v)) for v in sig) for sig in sigs]
    return ids.astype(np.int64), names


def preprocess(maps, labels, size=config.WAFER_SIZE,
               thresh=config.HEALTHY_FILTER_THRESH, chunk=4096):
    """Filter all-healthy maps -> resize -> dihedral-augment.

    Returns ``(X, C, y, groups)``:

    - ``X``     ``(N, size, size)`` int8 cell classes
    - ``C``     ``(N, 3)`` float32 conditioning
    - ``y``     ``(N,)`` int64 pattern-signature id
    - ``groups`` ``(N,)`` int64 index of the source map

    ``groups`` is returned beyond the spec'd triple because the spec also
    requires an 80/10/10 split *by map*; once augmentation has run, that is
    unrecoverable from ``X`` alone and a map's rotations would leak across
    splits.

    Stored as int8 rather than int64: the values are just {0,1,2}, and int64
    would cost 2.5 GB at size=32 against 0.31 GB here. Cast to int64/long at
    load time for the torch embedding lookup.

    Order matters: augment AFTER filtering, and compute conditioning on the
    RESIZED map so it matches what the model sees.
    """
    maps = sanitize(np.asarray(maps, dtype=np.int8))

    live = (maps != config.NO_CELL).sum(axis=(1, 2))
    faulty = (maps == config.FAULTY).sum(axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(live > 0, faulty / np.maximum(live, 1), 0.0)
    keep = rate >= thresh

    maps, labels = maps[keep], labels[keep]

    resized = np.empty((len(maps), size, size), dtype=np.int8)
    for start in range(0, len(maps), chunk):
        stop = min(start + chunk, len(maps))
        resized[start:stop] = resize_nn_batch(maps[start:stop], size)

    # The 8 symmetries preserve defect_rate and (on a square grid) Moran's I
    # exactly, so conditioning is computed once per map and tiled.
    cond = map_conditioning_batch(resized)
    ids, _ = pattern_ids(labels)

    n = len(resized)
    X = dihedral_batch(resized)
    C = np.tile(cond, (8, 1))
    y = np.tile(ids, 8)
    groups = np.tile(np.arange(n, dtype=np.int64), 8)
    return X, C, y, groups


def stratified_split(X, C, y, groups, seed=config.WAFER_SPLIT_SEED,
                     fractions=(0.8, 0.1, 0.1), min_stratum=10):
    """80/10/10 split BY SOURCE MAP, stratified by pattern signature.

    Splitting on ``groups`` keeps all 8 symmetries of a map inside one split;
    splitting on rows would leak rotations of a training map into val/test
    and quietly inflate both. Signatures with fewer than ``min_stratum``
    source maps are pooled and assigned at random, since a stratified split
    of a handful of maps is meaningless.
    """
    rng = np.random.default_rng(seed)

    n_groups = int(groups.max()) + 1
    group_y = np.zeros(n_groups, dtype=np.int64)
    group_y[groups] = y

    assignment = np.empty(n_groups, dtype=np.int8)
    rare_pool = []

    for sig_id in np.unique(group_y):
        members = np.where(group_y == sig_id)[0]
        if members.size < min_stratum:
            rare_pool.append(members)
            continue
        assignment[members] = _assign(members, rng, fractions)

    if rare_pool:
        pooled = np.concatenate(rare_pool)
        assignment[pooled] = _assign(pooled, rng, fractions)

    row_split = assignment[groups]
    splits = {}
    for i, name in enumerate(("train", "val", "test")):
        mask = row_split == i
        splits[name] = {
            "X": X[mask],
            "C": C[mask],
            "y": y[mask],
            "groups": groups[mask],
        }
    return splits


def _assign(members, rng, fractions):
    """Shuffle ``members`` and label them 0/1/2 by the given fractions."""
    shuffled = rng.permutation(members.size)
    n_train = int(round(fractions[0] * members.size))
    n_val = int(round(fractions[1] * members.size))
    # Guarantee val/test are non-empty once a stratum is big enough to split.
    if members.size >= 3:
        n_train = min(n_train, members.size - 2)
        n_val = max(1, min(n_val, members.size - n_train - 1))

    out = np.full(members.size, 2, dtype=np.int8)
    out[shuffled[:n_train]] = 0
    out[shuffled[n_train:n_train + n_val]] = 1
    return out


def to_tokens(X):
    """Row-major flatten ``(N, S, S)`` -> ``(N, S*S)``.

    The 2D (row, col) positional encoding is added inside the model, so the
    cache stays a plain flat sequence.
    """
    return X.reshape(len(X), -1)
