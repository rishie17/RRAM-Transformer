# Claude Code Task — Wafer-Map Preprocessing (End-to-End)

**Goal:** turn wafer defect maps (MixedWM38) into cached pretraining tensors for the
fault-map transformer. Wafer stage teaches **clustering geometry** in 3 classes
`{no-cell, healthy, faulty}`; RRAM fault *types* come later in physics fine-tuning.

**How to use this doc:** execute phases in order. Each phase has an **acceptance check** —
do not proceed until it passes. **Phase 1 is a human gate** (I look at an image before the
rest runs). Respect the guardrails; they encode decisions already made.

**Repo integration:** add code under `data/`, a CLI under `scripts/`, params in `config.py`.
Do not touch `data/generator.py` or the model — this is data-side only.

**Global guardrails (do not violate):**
- NEVER crop wafer maps (destroys edge-ring/boundary clusters). Resize the whole map.
- Resize with NEAREST-NEIGHBOR only (classes are discrete; no interpolation).
- Keep 3 classes `{0:no-cell, 1:healthy, 2:faulty}`. Do not binarize away no-cell.
- Do NOT rebalance classes by resampling cells (destroys spatial structure). Imbalance is
  handled by the existing focal/weighted loss + an all-healthy-map filter.
- Start at 16×16. Do not scale up until a real training run works.

---

## Phase 0 — Acquire & inspect (don't assume the format)
1. Obtain MixedWM38 (`Junliangwangdhu/WaferMap` on GitHub, or Kaggle). Expect a `.npz`.
2. Load it and **print**: file keys, array shapes, dtypes, unique values, and the label
   array's shape/encoding (MixedWM38 labels are typically multi-hot over 8 defect types).
3. Confirm map values are in `{0,1,2}` and grid is 52×52.

**Acceptance:** a printed report of keys/shapes/value-ranges. If encoding differs from
`{0:no-cell,1:good,2:fail}`, STOP and adapt the constants before continuing.

---

## Phase 1 — Sanity gate (HUMAN CHECK — do this before building anything)
Render 10 maps: original 52×52 vs nearest-neighbor 16×16, save `sanity.png`.

```python
import numpy as np, matplotlib.pyplot as plt
data = np.load(PATH); maps = data[data.files[0]]
def resize_nn(m, s=16):
    r=np.linspace(0,m.shape[0]-1,s).round().astype(int)
    c=np.linspace(0,m.shape[1]-1,s).round().astype(int)
    return m[np.ix_(r,c)]
fig,ax=plt.subplots(2,10,figsize=(20,4))
for i in range(10):
    ax[0,i].imshow(maps[i],vmin=0,vmax=2); ax[0,i].axis('off')
    ax[1,i].imshow(resize_nn(maps[i]),vmin=0,vmax=2); ax[1,i].axis('off')
plt.tight_layout(); plt.savefig('sanity.png',dpi=120)
```

**Acceptance (HUMAN):** clusters + disc boundary survive at 16×16 → proceed at SIZE=16.
If they blur badly → set SIZE=32 in `config.py` and note it. **Wait for confirmation.**

---

## Phase 2 — Preprocessing module (`data/wafer.py`)
Implement, with docstrings:

- `resize_nn(m, size)` — nearest-neighbor, discrete-preserving.
- `is_mostly_healthy(m, thresh=0.02)` — True if faulty fraction of LIVE cells < thresh.
- `dihedral(m)` — 8 rot/flip symmetries (valid: clustering ~isotropic).
- `map_conditioning(m)` — return the conditioning vector for this map:
  `[defect_rate, clustering_strength, sa1_ratio]` where
  `defect_rate = faulty/live`, `clustering_strength = Moran's I of the faulty mask`
  (reuse `evaluation/compare.py`'s spatial autocorrelation), and `sa1_ratio = -1`
  sentinel (no typing in binary wafer data — model learns to ignore it at this stage).
- `preprocess(maps, labels)` → filter all-healthy → resize → dihedral-augment →
  return `(X:(N,SIZE,SIZE) int64, C:(N,3) float32, y:(N,) pattern-id)`.
- `stratified_split(X,C,y)` → 80/10/10 **by map**, stratified by pattern signature
  (stringify multi-hot label; fall back to random for strata < 10 samples).
- `to_tokens(X)` → row-major flatten `(N, SIZE*SIZE)`; 2D pos-enc is added in the model.

**Guardrail:** augment AFTER filtering; compute conditioning on the RESIZED map so it
matches what the model sees.

**Acceptance:** unit-run on 100 maps prints kept-count, per-class balance, and conditioning
ranges without error.

---

## Phase 3 — CLI + config + run (`scripts/preprocess_wafer.py`)
- Add to `config.py`: `WAFER_PATH`, `WAFER_SIZE=16`, `HEALTHY_FILTER_THRESH=0.02`,
  `WAFER_SPLIT_SEED=0`, `WAFER_OUT="data_generated/wafer_pretrain.pkl"`.
- Script: load → `preprocess` → `stratified_split` → save train/val/test tensors +
  conditioning + a `stats.json` (counts, class balance, defect-rate histogram, mean Moran's I).
- CLI flags: `--size`, `--thresh`, `--out`, `--limit` (for a quick subset run).

**Acceptance:** `python scripts/preprocess_wafer.py --limit 2000` completes, writes the pkl +
`stats.json`, and prints split sizes.

---

## Phase 4 — QA (catch silent corruption)
1. **Balance:** faulty-token fraction should be plausible (~5–20% of live cells). If ~0, the
   filter is too aggressive or resize is wrong.
2. **Stratification:** every pattern class present in all three splits.
3. **Clustering preserved:** mean Moran's I of processed maps > that of a shuffled control
   (proves resize/aug didn't destroy spatial structure — this is the whole point).
4. **Visual:** render 12 random FINAL processed samples → `qa_samples.png`; clusters must
   still read as clusters.

**Acceptance:** all four pass. #3 failing means resize is destroying structure → revisit SIZE.

---

## Phase 5 — Handoff notes (write to `data/wafer.py` docstring, don't implement yet)
- Wafer vocab = 3 classes. At RRAM fine-tune: **re-init token embedding + output head** to
  the ~10 typed classes, **keep transformer body**, fine-tune at lower LR (freeze lower
  layers 1–2 epochs).
- Conditioning vector is shared across stages; `sa1_ratio` goes from `-1` (wafer) to real
  values (RRAM). Keep the slot so the input head doesn't change shape between stages.
- Row/column opens-and-shorts, coupling, SA0/SA1 typing enter via `generator.py` at
  fine-tune — NOT here.

---

## Run order (then sleep)
```
Phase 0  → inspect, confirm format
Phase 1  → make sanity.png, LOOK, confirm size            # human gate
Phase 2  → build data/wafer.py, unit-run on 100
Phase 3  → python scripts/preprocess_wafer.py --limit 2000   # smoke
Phase 3  → python scripts/preprocess_wafer.py                # full run
Phase 4  → QA checks + qa_samples.png
```
Stop at any failed acceptance check and report which one.
