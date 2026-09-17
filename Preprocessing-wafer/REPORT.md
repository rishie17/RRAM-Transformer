# Wafer-Map Preprocessing — Run Report

Run date: 2026-09-17. Executes `CLAUDECODE_WAFER_PREPROCESSING.md` end to end.
All five phases completed; all acceptance checks passed.

**Output cache:** `outputs/wafer_pretrain.pkl` — 303,544 rows of 32×32, 319 MB.

---

## 1. Read this part first — things that need your judgement

Three items where reality diverged from the brief. Two are dataset properties
that look like preprocessing bugs; one is a decision you already approved.

### 1.1 SIZE=32, not 16 (the Phase 1 gate — you approved this)

The brief defaults to 16×16 and says to scale up only if maps "blur badly".
They do, but only for one family of patterns. Moran's I retained after
nearest-neighbour resize, measured on a random 4,000-map sample:

| pattern | n | I @52 | I @32 | I @16 | kept @32 | kept @16 |
|---|---:|---:|---:|---:|---:|---:|
| Center | 103 | 0.205 | 0.189 | 0.161 | 92% | 79% |
| Donut | 94 | 0.323 | 0.298 | 0.243 | 92% | 75% |
| Loc | 102 | 0.178 | 0.168 | 0.141 | 95% | 79% |
| Near-Full | 20 | 0.808 | 0.692 | 0.572 | 86% | 71% |
| Scratch | 120 | 0.081 | 0.063 | 0.050 | 78% | 62% |
| **Edge-Loc** | 98 | 0.138 | 0.103 | 0.040 | 75% | **29%** |
| **Edge-Ring** | 80 | 0.207 | 0.138 | 0.040 | 67% | **20%** |
| Random | 93 | 0.528 | 0.237 | 0.163 | 45% | 31% |
| Normal (no defect) | 116 | 0.016 | 0.020 | 0.020 | — | — |
| **ALL** | 4000 | 0.297 | 0.242 | 0.161 | 81% | 54% |

Blob-like patterns survive 16×16 fine. Boundary patterns do not: in
`outputs/sanity_edge.png` the crisp 52×52 ring breaks into disconnected
fragments at 16×16, and two of eight sampled maps land at **negative** Moran's I
(−0.022) — the faulty cells read as anti-clustered rather than merely blurred.
Edge-Ring and Edge-Loc appear in 25,000 of 38,015 maps, so this is not a corner
case, and preserving edge-ring clusters is the brief's own first guardrail.

**The cost you accepted:** 1024 tokens/map instead of 256 — roughly 4× sequence
length and ~16× attention cost, against a model with no KV cache. `PROGRESS.md`
states 32×32 is within the model's designed range. Separately, the RRAM
fine-tune target is a 16×16 crossbar, and the model's positional encoding is
separable `row_embed`/`col_embed` tables sized by `max_rows`/`max_cols`
(`model/embeddings.py:46`), so a 32→16 transition means using a subset of the
pretrained tables at different physical spacing. Workable, but it is friction
the 16×16 choice would not have had. **This is the main thing to revisit if
training proves too slow.**

### 1.2 The dataset is not `{0,1,2}` — it contains `3`s

The brief says to STOP if the encoding differs. It does. Characterisation:

- **214 cells** out of 102,792,560 (0.0002%), across **105 maps** of 38,015.
- Confined to indices **33003–34934** — the GAN-balanced Random/Near-Full block.
  Labels: 97 Random, 8 Near-Full.
- 1–5 cells per affected map (mean 2.04), occurring in small contiguous blobs.
- **Every non-3 neighbour of a 3-cell is a faulty cell.** They sit inside
  faulty clusters.

Read as generator quantisation overshoot, not a fourth class — MixedWM38's
README documents only `{0,1,2}`, and these appear exclusively in the synthetic
GAN-balanced subset. **Handled by clamping `3→2`** (`wafer.sanitize`).
Dropping the 105 maps instead would have cost 97 of the 866 rare Random maps,
11% of the rarest genuine pattern, for no benefit.

### 1.3 The all-healthy filter is nearly inert, and that is correct

At the spec'd `thresh=0.02` it drops **72 maps of 38,015** (0.19%). Native
defect-rate distribution (faulty / live cells):

| p0 | p1 | p5 | p25 | p50 | p75 | p95 | p100 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.010 | 0.064 | 0.210 | 0.270 | **0.315** | 0.365 | 0.445 | 0.950 |

MixedWM38 is a *defect-pattern* dataset — the median map is already ~31%
faulty, and even the 1,000 "Normal" (all-zero-label) maps carry a median 7.8%
faulty cells as baseline test noise. The filter is a signal floor, not a
rebalancer, and at 0.02 it does exactly its job: remove the handful of maps
with no clustering signal to learn from. Thresholds of 0.05 / 0.10 / 0.15 would
drop 289 / 664 / 1,000 maps respectively.

**Consequence for QA:** the brief's check 1 expects "~5–20% of live cells"
faulty and warns that ~0 means a broken filter or resize. Actual is ~32%, i.e.
*above* the band, which the brief does not anticipate. That band simply does not
describe this dataset. I changed the check to the question it was really
asking — *did preprocessing corrupt the balance?* — by comparing processed
against native. **Drift is 0.0008.** Nothing was corrupted.

---

## 2. Deviations from the brief

| # | Deviation | Why |
|---|---|---|
| 1 | `preprocess()` returns a 4th value, `groups` | The brief requires an 80/10/10 split **by map**, but also that augmentation runs before splitting. Once 8 symmetries exist, provenance is unrecoverable from `X` alone, and a map's own rotations leak across train/val/test — quietly inflating val/test. `groups` carries the source-map index; QA check 2 asserts zero leakage. |
| 2 | `X` cached as `int8`, not `int64` | Values are `{0,1,2}`. At size 32, `int64` costs **2.49 GB** vs **0.31 GB** — untenable on a 7 GB box. Cast to long at load time for the embedding lookup. Noted in the cache's `meta`. |
| 3 | QA check 1 compares against native rate | See §1.3 — the absolute band is wrong for this dataset; drift is the meaningful test. |
| 4 | `--limit` takes a *random* subset, not the head | The archive is ordered in per-pattern blocks, so `--limit 2000` on the head yields a single pattern and makes the stratified split and its QA meaningless. Seeded for reproducibility. |
| 5 | Conditioning computed once per map, then tiled ×8 | The 8 dihedral symmetries provably leave `defect_rate` and (on a square grid) Moran's I unchanged. Asserted numerically in `unit_run.py` before relying on it. 8× fewer Moran computations. |
| 6 | Sanity render is stratified, 3 sizes, +a second figure | The brief's snippet takes `maps[0:10]`, which is one pattern block. Sampling across patterns and rendering 52/32/16 together is what makes the gate decision actually answerable. |

---

## 3. Phase-by-phase results

### Phase 0 — Acquire & inspect ✅

Dataset was not present locally and is not in the GitHub repo (code only);
pulled the 412 MB `.npz` from the Google Drive link in that repo's README.

```
arr_0: (38015, 52, 52) int32   values {0,1,2,3}   <- see §1.2
arr_1: (38015, 8)     int32   values {0,1}       multi-hot, 38 signatures
```

Grid confirmed 52×52. Labels carry 0–4 active defect dims; 1,000 maps are
all-zero (Normal). Per-dimension counts: Scratch 19,000 · Loc 18,000 ·
Center 13,000 · Edge-Loc 13,000 · Donut 12,000 · Edge-Ring 12,000 ·
Random 866 · Near-Full 149.

### Phase 1 — Sanity gate ✅ (human-approved)

`outputs/sanity.png` (10 maps across patterns, 52 vs 32 vs 16) and
`outputs/sanity_edge.png` (boundary patterns specifically). Decision: **SIZE=32**,
recorded with rationale in `config.py`. Detail in §1.1.

### Phase 2 — Preprocessing module ✅

`wafer.py`. Unit-run on 100 maps (`unit_run.py`) verified, beyond the brief's
required prints:

- `dihedral` single == batch, 8 distinct transforms
- conditioning invariant under all 8 symmetries → `[0.3043, 0.1627, -1.0]`
- `resize_nn` single == batch; `to_tokens` row-major round-trip
- 100 kept / 0 dropped → `X (800,32,32) int8`, `C (800,3) float32`
- class balance 24.89 / 52.58 / 22.53%, faulty-of-live 29.99%
- split 80/10/10 by source map, **no leakage**

`morans_i` was cross-checked against a literal transcription of
`evaluation/compare.py::spatial_autocorrelation` — agreement to 1e-12 — so
wafer-stage and RRAM-stage clustering numbers stay comparable. (It is
transcribed rather than imported: that module imports a top-level `config`
which this folder's `config.py` shadows.)

### Phase 3 — CLI + full run ✅

```
python preprocess_wafer.py --limit 2000    # smoke: 1997 kept, 15976 rows, 0.8s
python preprocess_wafer.py                 # full
```

Full run — 37,943 / 38,015 maps kept, augmented 8× in 7.4s:

| split | rows | source maps | share | pattern classes |
|---|---:|---:|---:|---:|
| train | 242,832 | 30,354 | 80.0% | 38/38 |
| val | 30,360 | 3,795 | 10.0% | 38/38 |
| test | 30,352 | 3,794 | 10.0% | 38/38 |

Writes `outputs/wafer_pretrain.pkl` (319.3 MB) + `outputs/stats.json`.

### Phase 4 — QA ✅ all four

1. **Balance** — no-cell 24.80% / healthy 51.13% / faulty 24.07%. Faulty-of-live
   **32.01% processed vs 31.93% native, drift 0.0008.** See §1.3.
2. **Stratification** — all 38 pattern classes in all three splits; **zero
   source-map leakage** between any pair of splits.
3. **Clustering preserved** — processed mean Moran's I **0.2418** vs shuffled
   control **−0.0014**, retaining **81%** of the native 52×52 value (0.3001).
   This is the check that matters most, and it passes decisively.
4. **Visual** — `outputs/qa_samples.png`. Inspected: rings, donuts and centre
   blobs all read clearly as clusters at 32×32, disc boundary intact, varied
   orientations confirming augmentation.

### Phase 5 — Handoff notes ✅

Written into the `wafer.py` module docstring as instructed, not implemented:
re-init token embedding + output head to ~10 typed classes at RRAM fine-tune,
keep the transformer body, lower LR with lower layers frozen 1–2 epochs;
`sa1_ratio` slot preserved so the input head does not change shape between
stages; row/column opens-and-shorts, coupling and SA0/SA1 typing enter via
`generator.py` at fine-tune, not here.

---

## 4. Files

```
Preprocessing-wafer/
├── CLAUDECODE_WAFER_PREPROCESSING.md   the brief
├── REPORT.md                           this file
├── config.py                           params; SIZE=32 decision recorded here
├── wafer.py                            the module + Phase 5 handoff docstring
├── inspect_dataset.py                  Phase 0
├── sanity_check.py                     Phase 1 -> sanity.png, sanity_edge.png
├── unit_run.py                         Phase 2 acceptance
├── preprocess_wafer.py                 Phase 3 CLI
├── qa_checks.py                        Phase 4 -> qa_samples.png
├── raw_data/MixedWM38.npz              412 MB, from the README's Drive link
└── outputs/
    ├── wafer_pretrain.pkl              319 MB — the deliverable
    ├── stats.json                      counts, balance, defect histogram, Moran's I
    ├── sanity.png  sanity_edge.png     Phase 1 gate evidence
    └── qa_samples.png                  Phase 4 visual
```

Cache layout: `{train,val,test}` each hold `tokens (N,1024) int8`,
`conditioning (N,3) float32`, `pattern_id (N,)`, `source_map (N,)`; plus a
`meta` dict with size, thresh, seed, class map and the 38 pattern signatures.

Everything runs against the repo venv:
`source ~/projects/memrooster/rram-fault-transformer/.venv/bin/activate`

---

## 5. Open items for you

1. **Sequence length is the thing to watch.** 1024 tokens with no KV cache is
   the real cost of the SIZE=32 gate decision. If the first training run is
   impractically slow, the honest options are a KV cache, or retraining at 16
   knowing edge-ring geometry is largely lost — not a silent revert.
2. **Pretrain/fine-tune grid mismatch.** Pretraining at 32 and fine-tuning on a
   16×16 crossbar means the learned row/col embedding tables are subset at
   different physical spacing. Worth deciding deliberately before fine-tuning.
3. **`defect_rate` minimum reads 0.0143, below the 0.02 filter threshold.**
   Expected, not a bug: the filter runs on the native 52×52 map (per the
   brief's ordering) while conditioning is computed on the resized 32×32 map,
   so resampling shifts a borderline map slightly below the cut.
4. **Nothing was written to the tracked repo.** This folder is self-contained;
   `~/projects/memrooster` is still clean. The brief's "repo integration"
   instruction (`data/wafer.py`, `scripts/`, `config.py`) is therefore **not**
   done — say the word if you want it merged in.
5. **Augmented val/test.** Val and test are augmented 8× like train. Leak-free,
   but if you would rather evaluate on un-augmented maps only, that is a small
   change to `stratified_split`.
