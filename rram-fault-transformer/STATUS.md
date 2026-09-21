# Status — 2026-09-21

Two-stage conditional transformer that generates RRAM crossbar fault maps.
**Both stages are complete.** Stage 1 (wafer pretraining) passed its gate;
stage 2 (RRAM fine-tune + from-scratch control) produced a **split result** —
pretraining wins spatial structure and loses fault-type fidelity.

## Stage 2 head-to-head (the paper's core evidence)

Both arms: same synthetic set, same trainer, same early stopping (both stopped
at epoch 14). Current data is `data_generated/rram_finetune_v2.pkl`.

Best of each arm, stopped on a probe that includes coupling adjacency
(`checkpoints/ft_lrbody_1e4` vs `checkpoints/scratch_v3`, figure
`figures/compare_v3.png`):

| metric | pretrained | scratch | target |
|---|---|---|---|
| **defect-rate error** | **0.0012** | 0.0106 | 0 |
| **coupling adjacency** | **1.000** | 0.859 | 1.0 |
| clustering correlation | **0.996** | 0.987 | 1.0 |
| clustering slope | 0.907 | **1.031** | 1.0 |
| fault-type TV distance | 0.065 | **0.034** | 0 |
| SA1:SA0 | 6.43 | **4.08** | 5.14 |

Body learning rate turned out to be the clustering lever, with no tradeoff:
raising it from 3e-5 to 1e-4 improved clustering error (0.0266 -> 0.0140) *and*
coupling gap (0.0123 -> 0.0000) at once. The conservative 3e-5 was simply
under-fitting the body.

**Knob independence is the clearest result** — middle panel of the figure.
Pretrained holds its defect rate within 0.004 of the requested 0.14 across the
whole clustering sweep; scratch swings between 0.125 and 0.156. Asking scratch
for more clustering silently changes how many faults it makes.

Earlier intermediate numbers (superseded):

**The v1 clustering claim did not survive its own control.** v1 measured
clustering slope 0.491 (pretrained) against 0.152 (scratch) and read it as
pretraining transferring spatial structure. But the v1 simulator averaged
Moran's I 0.097, so the target domain had almost no clustering to learn from and
only the pretrained model arrived with any. With the simulator widened to a mean
of 0.328, scratch matches or beats pretrained on clustering slope. That headline
was an artifact of impoverished training data.

**The coupling claim also shrank once the control was stopped fairly.** The
0.95-vs-0.51 gap came from an early-stopping probe that measured only defect
rate and clustering — scratch was cut off before it had reason to learn bridges.
With coupling adjacency in the probe, scratch reaches 0.859. Pretrained still
wins at a clean 1.000, but the honest gap is 1.9% of cells, not 2x.

**What survives, after both corrections:**

- **Coupling adjacency 1.000 vs 0.859** — bridges always adjacent, which is a
  hard physical constraint.
- **Defect-rate precision, 8.8x better**, and stable across the clustering sweep.
- Scratch remains better on fault-type distribution (TV 0.034 vs 0.065).

**Two methodology lessons, both learned the hard way here:** never claim
pretraining helps without a control trained on data with comparable variety in
whatever is being claimed, and never early-stop on a criterion that omits the
metric you intend to claim. Each error inflated a result by roughly 2x, and each
was caught only by the control arm.

Checkpoints: `checkpoints/finetune_pretrained/best.pt`,
`checkpoints/scratch/best.pt`. Figure: `figures/compare_v2.png`.
v1 arms preserved under `archive/rram_v1/` and `checkpoints/*_v1/`.

## Where things are

| | |
|---|---|
| Repo | `~/projects/memrooster` (canonical; `~/memrooster` is a duplicate with no venv) |
| venv | `~/projects/memrooster/rram-fault-transformer/.venv` (torch+CUDA, RTX 3050 4GB) |
| Cache | `~/memrooster/Preprocessing-wafer/outputs/wafer_pretrain_v2.pkl` (305MB, not in git) |
| Weights | `checkpoints/pretrain_v2/best.pt` (epoch 5 of 10, 7,506,435 params) |
| v1 archive | `archive/pretrain_v1/` — previous model, cache and source, intact |

Data files exceed GitHub's 100MB limit and are gitignored; rebuild with
`Preprocessing-wafer/preprocess_wafer.py`.

## Stage 1 result

Model: decoder-only transformer, d_model=256, n_layers=8, 32×32 grid (1024
tokens), 3 classes `{0:no-cell, 1:healthy, 2:faulty}`, conditioning
`[defect_rate, clustering_strength, sa1_ratio]`. Trained on MixedWM38 — 37,943
wafer maps, ×8 dihedral, split by source wafer.

**It follows both conditioning knobs:**

| knob | correlation | slope (1.0 = perfect) |
|---|---|---|
| Defect rate | 0.999 | 0.999 |
| Clustering (Moran's I) | 0.993 | 0.903 |

It emits **zero no-cell tokens** — a fully dense grid, which is what a crossbar
needs.

## What v2 fixed (v1 → v2)

v1 tracked clustering at slope **0.263** and saturated past 0.40. Two changes:

1. **Label fix.** `wafer.py::morans_i` computed Moran's I over the whole grid,
   counting off-disc no-cell as coherent not-faulty — 18% of the label was disc
   geometry, and its range reached 0.818 while a dense map can only reach ~0.44.
   The model was trained toward partly unreachable targets. Now computed over
   live cells only.
2. **FiLM conditioning.** Conditioning reached the model only as a prefix token,
   which had to survive 1024 autoregressive steps. Now re-injected as a per-block
   scale and shift (zero-initialised, so training starts as an exact identity).

Relabelling alone rescales targets ~17% and would predict ~0.31, so the jump to
0.903 is mostly FiLM.

**Caveat:** validation loss barely moved (0.5444 → 0.5430). This is a
controllability result, not a likelihood one.

## Commands

```bash
cd ~/projects/memrooster/rram-fault-transformer

# one map, ~11s, prints to terminal
.venv/bin/python scripts/demo.py --defect-rate 0.30 --clustering 0.30

# conditioning sweep (the headline result), ~3 min
.venv/bin/python scripts/sweep.py --checkpoint checkpoints/pretrain_v2/best.pt

# report figures
.venv/bin/python scripts/make_figures.py \
  --data ~/memrooster/Preprocessing-wafer/outputs/wafer_pretrain_v2.pkl \
  --checkpoint checkpoints/pretrain_v2/best.pt \
  --metrics checkpoints/pretrain_v2/metrics.csv

# retrain (~9h, resumable with --resume)
.venv/bin/python -u scripts/pretrain_wafer.py \
  --data ~/memrooster/Preprocessing-wafer/outputs/wafer_pretrain_v2.pkl \
  --d-model 256 --n-layers 8 --n-heads 8 --batch-size 32 --epochs 10 \
  --checkpoint-dir checkpoints/pretrain_v2 --log-dir runs/pretrain_v2
```

## Next: stage 2

Fine-tune on RRAM crossbar faults. What changes:

| | wafer (now) | crossbar (target) |
|---|---|---|
| Grid | 32×32 | 16×16 |
| Classes | 3 | 10 fault types |
| Conditioning | 3 dims | 7 dims |

The 8 transformer blocks and positional embeddings carry over; token embedding,
output head and conditioning projections get rebuilt for the new shapes.

**Also train one from random init.** "Pretrained beats scratch" is the actual
result — without that baseline the wafer stage proves nothing.

## Gotchas

- **Batch 32 is a hard ceiling.** At this model size batch 64 peaks 6.02GB on a
  4.29GB card, spills to host memory and runs 8.6× slower. It looks like a hang,
  not an OOM.
- **Judge clustering with Moran's I, never by eye.** At ~32% defect density,
  half-strength clustering looks like noise, and neighbour-touching counts
  saturate (i.i.d. random scores ~0.79 there, above real wafers' 0.75).
- **Use `wafer.py`'s exact Moran's I** (planar adjacency via slicing, each
  undirected pair once). A `np.roll` wrap-around variant gives different numbers.
- Repo modules import a top-level `config`; running from another directory that
  also has `config.py` shadows it.
- Generation has no KV cache — 1024 sequential steps per map. Fine for one map
  (~11s), slow in large batches.
