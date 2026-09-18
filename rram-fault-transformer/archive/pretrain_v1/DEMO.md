# Live demo — generating defect maps

## Run it

```bash
cd ~/projects/memrooster/rram-fault-transformer
.venv/bin/python scripts/demo.py --defect-rate 0.30 --clustering 0.30
```

Prints a colored 32×32 map in the terminal. **~11 s per map.**

| Flag | Does |
|---|---|
| `--defect-rate` | fraction of cells faulty, `0`–`1` — **the knob that works** |
| `--clustering` | how clumped, `0`–`1` — weak effect, see Limits |
| `--n 3` | generate several (keep ≤ 4) |
| `--save out.png` | also write a PNG |
| `--temperature 1.2` | more random; `0.8` more conservative |

## Specimen inputs

Run these three in order — defect rate visibly increases:

```bash
.venv/bin/python scripts/demo.py --defect-rate 0.10 --clustering 0.30   # clean
.venv/bin/python scripts/demo.py --defect-rate 0.30 --clustering 0.30   # typical
.venv/bin/python scripts/demo.py --defect-rate 0.50 --clustering 0.30   # heavily defective
```

Each run prints `faulty 0.34 (asked 0.3)` so the audience sees it hit the target.

## What to say

> "This is stage 1 — a transformer pretrained on 38,000 real wafer maps to learn
> that defects cluster in space. Stage 2 fine-tunes it on RRAM crossbar faults."

**It is not a crossbar yet.** 32×32 with healthy/faulty, vs the crossbar's 16×16
with 10 fault types. If asked, say that plainly.

## The result to quote

Moran's I (spatial autocorrelation of faulty cells), using the same definition
as `Preprocessing-wafer/wafer.py`:

| | |
|---|---|
| Real wafers | **0.245** |
| This model, best setting | **0.146** |
| Random, same density | ≈ 0 (expected −1/1023) |

The model learned real spatial structure — roughly 60% of the real strength.

**The conditioning responds monotonically** (`--clustering` swept 0.0 → 0.5,
defect rate fixed):

| asked | 0.00 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 |
|---|---|---|---|---|---|---|
| got | 0.023 | 0.045 | 0.083 | 0.132 | 0.146 | 0.137 |

Correlation **0.947**, slope **0.263** — it tracks, at about a quarter strength,
and saturates past 0.40.

## Limits (say these before you're asked)

- **Clustering is attenuated ~4x, and we know why.** The training label is Moran's
  I over the *whole grid*, counting off-disc background as not-faulty — 18% of the
  label is disc geometry, not defects. Labels also reach 0.809 while a dense grid
  can only reach 0.439, so the model was trained against partly unreachable
  targets. Fix is to recompute the label on-disc only and retrain.
- Demo `--defect-rate` (works well), not `--clustering` (visible only across a
  wide sweep).
- **Output is dense by design** — no off-disc class, so maps are squares, not
  wafer discs. That is correct: a crossbar has no empty cells.
- **Sampling is stochastic** — same input gives a different map each run. Say so
  up front, or it looks like a bug.

## Before the demo

1. **Run it once to warm up.** First run pays CUDA init and a 300 MB model load.
2. **Keep `--n` small.** Batches of 12 thrash the 4 GB GPU and take minutes.
3. **Have `figures/` open as backup** — `wafer_maps.png` and `curves.png` if the
   GPU is busy or the laptop misbehaves.
4. **Plugged in, not asleep.**
