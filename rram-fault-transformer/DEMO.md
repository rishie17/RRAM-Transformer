# Live demo — generating defect maps

## Run it

```bash
cd ~/projects/memrooster/rram-fault-transformer
.venv/bin/python scripts/demo.py --defect-rate 0.30 --clustering 0.30
```

Prints a colored 32×32 map in the terminal. **~11 s per map.**

| Flag | Does |
|---|---|
| `--defect-rate` | fraction of cells faulty, `0`–`1` (slope 1.00) |
| `--clustering` | how clumped, `0`–`1` (slope 0.90) |
| `--n 3` | generate several (keep ≤ 4) |
| `--save out.png` | also write a PNG |
| `--temperature 1.2` | more random; `0.8` more conservative |

## Specimen inputs

Sweep the defect rate — the count of red cells visibly increases:

```bash
.venv/bin/python scripts/demo.py --defect-rate 0.10 --clustering 0.30   # clean
.venv/bin/python scripts/demo.py --defect-rate 0.30 --clustering 0.30   # typical
.venv/bin/python scripts/demo.py --defect-rate 0.50 --clustering 0.30   # heavily defective
```

Then sweep clustering at a **fixed** defect rate — same amount of red,
rearranged from scattered to clumped. This is the better demo now:

```bash
.venv/bin/python scripts/demo.py --defect-rate 0.30 --clustering 0.00   # scattered
.venv/bin/python scripts/demo.py --defect-rate 0.30 --clustering 0.50   # clumped
```

Each run prints `faulty 0.30 (asked 0.3)` and `Moran's I 0.29 (asked 0.3)`, so
the audience watches it hit both targets.

## What to say

> "This is stage 1 — a transformer pretrained on 38,000 real wafer maps to learn
> that defects cluster in space. Stage 2 fine-tunes it on RRAM crossbar faults."

**It is not a crossbar yet.** 32×32 with healthy/faulty, vs the crossbar's 16×16
with 10 fault types. If asked, say that plainly.

## The result to quote

**The model follows both knobs it is given.** Ask for a defect rate and a
clustering strength, measure what comes out (`figures/sweep_v2.png`):

| knob | correlation | slope (1.0 = perfect) |
|---|---|---|
| Defect rate | 0.999 | **0.999** |
| Clustering (Moran's I) | 0.993 | **0.903** |

Clustering, asked → got:

| asked | 0.00 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 |
|---|---|---|---|---|---|---|
| got | 0.012 | 0.078 | 0.145 | 0.290 | 0.359 | 0.447 |

Moran's I is spatial autocorrelation of faulty cells — same definition as
`Preprocessing-wafer/wafer.py`. Random placement gives ≈ 0.

**The before/after is the stronger story.** v1 tracked clustering at slope
**0.263** and saturated past 0.40. Two fixes took it to **0.903**:

1. **Label fix** — Moran's I counted the off-disc background as coherent
   not-faulty, putting 18% of the label into disc geometry and pushing its range
   past what a dense map can physically produce. Now computed over live cells only.
2. **FiLM conditioning** — the conditioning vector reached the model only as a
   prefix token, which has to survive 1024 autoregressive steps. It is now
   re-injected as a per-block scale and shift.

Relabelling alone would predict a slope near 0.31, so the jump is mostly FiLM.

## Limits (say these before you're asked)

- **Slight under-response at high clustering** — asked 0.50, got 0.447. Fine
  across the usual range, mild compression at the top.
- **Validation loss barely moved** (0.5444 → 0.5430). The win is conditioning
  fidelity, not likelihood — the model got more *controllable*, not better at
  predicting held-out cells.
- **This is stage 1, not a crossbar.** 32×32 healthy/faulty, vs the crossbar's
  16×16 with 10 fault types.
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
