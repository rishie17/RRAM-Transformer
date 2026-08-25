# Progress / Handoff Notes

Last updated: 2026-08-25. Read this first when resuming — it's the fastest
way back to where things were left off. Full spec is in
`../rram-fault-transformer-prompt.md`.

## What's done

Followed the spec's "Implementation Order": Task 1 (data pipeline) and
Task 2/3/4 (model, training, evaluation) are all implemented and smoke-
tested end to end on GPU (CUDA, RTX 3050 via WSL). Nothing has been
trained for real yet — only tiny smoke runs (2 epochs, 200 synthetic
samples, 8x8 crossbar) to confirm the pipeline doesn't crash and produces
sane-looking output.

- `data/fault_models.py` — fault taxonomy (SA0-3, SW_slow, SW_fast/FW,
  Deep0/Deep3, Coupling) as a registry of `FaultModel` dataclasses, plus
  `sample_fault_type()` which picks a fault type from signed
  length/doping variation direction + `config.FAULT_FAMILY_WEIGHTS`.
- `data/crossbar.py` — `Crossbar` class: per-cell state/fault, fault
  injection, coupling-pair tracking, `fault_matrix()` export.
- `data/generator.py` — `generate_fault_distribution()`: spatially
  clustered defect probability (Gaussian-mixture hotspots + edge boost),
  per-cell fault type sampling, independent bridge/coupling injection over
  adjacent pairs. `generate_dataset()` wraps it for bulk generation.
- `data/dataset.py` — `FaultDistributionDataset` (PyTorch), conditioning
  vector normalization, dihedral (rotate/flip) augmentation, `split_dataset()`
  for 80/10/10 splits.
- `model/` — `FaultDistributionTransformer`: GPT-style decoder-only
  transformer. Conditioning vector -> one prefix token; fault-type tokens
  get a learnable 2D (row, col) positional encoding; causal self-attention
  over `[cond_token, fault_token_0, ..., fault_token_{n-1}]`. `forward()` is
  teacher-forced training; `generate()` is autoregressive sampling
  (no KV cache — fine at 16x16/32x32, revisit if scaling to 64x64+).
- `training/` — weighted cross-entropy + focal loss options (`losses.py`,
  the "none" class dominates so plain CE would collapse), accuracy/defect-
  rate-error/KL metrics (`metrics.py`), full `Trainer` loop with AdamW,
  cosine warmup LR, AMP, grad clipping, checkpointing, early stopping,
  tensorboard logging (`trainer.py`).
- `evaluation/` — `visualize.py` (heatmaps, side-by-side comparison,
  fault-type histograms), `compare.py` (KL divergence, total variation,
  Moran's-I-style spatial autocorrelation).
- `scripts/` — `generate_data.py`, `train.py`, `generate_faults.py`,
  `run_evaluation.py`. All four run successfully; see "How to run" below.

## Known design decision to revisit

**Bridge/coupling faults are additive on top of `defect_rate`.** In
`generate_fault_distribution()`, cell-level faults are sampled to hit the
target `defect_rate`, then coupling faults are layered on independently
per adjacent pair (each triggered pair marks 2 more cells faulty,
regardless of whether they were already healthy). Net effect: actual
total defect rate runs meaningfully above the requested `defect_rate`
(e.g. requested 0.10 -> observed ~0.20 in a 16x16 test). This is
defensible — coupling is a distinct structural fault mechanism, not a
cell-level one — but it means `defect_rate` alone doesn't predict total
faulty-cell count, which could matter for:
- the `DefectRateConsistencyLoss` auxiliary loss in `training/losses.py`
  (currently unused by the trainer — only wired as an available class)
- interpreting `NUM_SAMPLES`/`DEFECT_RATE_RANGE` when generating the real
  training set

**Not decided yet, needs your input before scaling up data generation.**

## Not implemented

`evaluation/validate.py` is a documented `Protocol` interface only (the
"KEY result for the paper" per the spec). It needs an implementation of
`FaultToleranceFramework.run(fault_map) -> RunResult` that calls into your
lab's actual TCAS-II significant-classification + remapping + transfer-
learning pipeline — that codebase isn't in this repo, so I couldn't wire
it up. This blocks Task 4's `run_comparison()` step (random vs realistic
fault accuracy retention / training time / RRAM writes).

## How to run (venv already set up at `.venv/`, torch+CUDA installed)

```bash
source .venv/bin/activate

# 1. Generate a real training set (spec suggests 10k-50k samples)
python scripts/generate_data.py --num-samples 50000 --rows 16 --cols 16

# 2. Train
python scripts/train.py --data data_generated/fault_distributions.pkl --epochs 100

# 3. Generate fault maps from a trained checkpoint
python scripts/generate_faults.py --checkpoint checkpoints/best.pt --num-samples 100

# 4. Compare generated vs random vs physics-based reference
python scripts/run_evaluation.py --generated data_generated/generated_faults.pkl
```

## Next steps, roughly in order

1. Decide on the bridge-fault-additivity question above.
2. Generate the real 10k-50k sample dataset (`scripts/generate_data.py`)
   and actually inspect it (`evaluation/visualize.py`) before spending
   GPU time training on it.
3. Real training run at 16x16 (config defaults) — watch for the "none"
   class collapse the class-weighted loss is meant to prevent; tune
   `training/losses.py::class_weights_from_config`'s `fault_weight` if
   per-class accuracy in `training/metrics.py::fault_type_accuracy` looks
   bad for rare classes (FW, Coupling).
4. Once training looks reasonable, scale crossbar size to 32x32 per the
   spec's "start with 16x16, scale to 32x32 and 64x64 later."
5. Implement `evaluation/validate.py`'s `FaultToleranceFramework` adapter
   against the actual TCAS-II pipeline — needed for the paper's key result.
6. `notebooks/exploration.ipynb` mentioned in the spec's project structure
   was not created — add if/when needed for ad hoc experiments.
