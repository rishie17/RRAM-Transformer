# Claude Code — RRAM Fine-Tune + From-Scratch Baseline (overnight)

**Goal:** turn the wafer-pretrained transformer into an RRAM typed-fault generator, and train an
identical model from scratch on the same RRAM data. **The comparison (pretrained vs scratch) is the
result**, not the fine-tune alone. Runs overnight on the 3050: fine-tune ~1–3h, baseline ~9h.

**HARD GUARDRAIL — never lose the pretrained model.** Archive first. New artifacts to new paths.
**Discipline:** launch this pipeline once; stop and report on any failed acceptance check.

Locked decisions (do not re-litigate): keep **32×32** (no grid change); coupling faults **count
toward** the requested defect_rate (NOT additive); **full fine-tune + discriminative LR** (not LoRA);
keep FiLM per-block conditioning.

---

## Step 0 — Archive (do FIRST)
- Copy current best checkpoint + cache + `wafer.py`/`config.py`/`generator.py` →
  `archive/pretrain_v2/`. Write a one-line NOTE. Confirm copies exist before continuing.

## Step 1 — Calibrate `generator.py` + build the RRAM fine-tune set
- **Coupling counts toward defect_rate:** sample total faults to hit the requested rate; coupling is
  a *type within that budget*, not extra faults on top. `defect_rate` must stay honest (requested ≈
  produced). This fixes the additivity bug.
- **Calibrate rates to Chen:** base stuck-at split ~9% SA1 / ~1.75% SA0.
- **Add row/column line defects** (whole-line opens/shorts) — currently missing; they stress
  remapping hardest.
- Keep hotspots + neighbor-coupling clustering already in the generator.
- Output: typed maps, **32×32**, the ~10 classes in `data/fault_models.py`, with the RRAM
  conditioning vector (**7 dims** — defect_rate, clustering_strength, sa1_ratio + the new
  per-mechanism knobs; map to actual generator params).
- Keep it **lean (~10k maps)** — over-generating drifts the model into memorizing the sim.
- Cache to `data_generated/rram_finetune.pkl` (new path). Print rate/type distribution + confirm
  produced defect_rate ≈ requested (additivity check passed).

## Step 2 — Fine-tune the pretrained model
- **Warm-start:** carry over transformer blocks + FiLM. Rebuild token embedding + output head for the
  10 classes (init each faulty subtype from the old generic-faulty embedding + small noise; healthy
  from healthy). Extend conditioning projection 3→7 dims: warm-start the shared 3, fresh-init the 4
  new.
- **Discriminative LR:** head/embedding/new-conditioning ~`3e-4`; transformer body ~`3e-5` (≈1/10).
- **Freeze body 1–2 epochs** (let new head settle) → unfreeze at the low body LR.
- **Minimal + early-stopped.** Checkpoint best-by-probe, NOT by loss. Save to
  `checkpoints/finetune_pretrained/`.

## Step 3 — From-scratch baseline (the control)
- **Identical architecture** (d_model=256, 8 layers, FiLM, 7-dim conditioning, 10 classes), **random
  init — no wafer weights**, trained on the **same** `rram_finetune.pkl`, same trainer/early-stop.
- Save to `checkpoints/scratch/`. Run after fine-tune (longer, ~9h — overnight).

## Step 4 — Probes + comparison (the deliverable)
Run identical eval on both checkpoints:
- **Retention probe** (pretrained only): generated Moran's I must stay in the real-clustered range
  (didn't forget wafer clustering). Collapsing toward 0 = forgetting → the run should flag it.
- **Adaptation probe** (both): (a) fault-type distribution matches target (KL/TV), (b) SA1:SA0 ≈
  calibrated, (c) **coupling faults actually adjacent** (fraction with a faulty neighbor), (d)
  requested defect_rate ≈ produced, (e) clustering knob still tracks (asked-vs-got slope).
- **Head-to-head table: pretrained vs scratch** on every metric above. This is the paper's core
  evidence — does pretrained beat scratch on clustering control / fault fidelity?
- Save `compare_pretrained_vs_scratch.png` + printed table + sample sheets from both.

## Acceptance (report all)
- `archive/pretrain_v2/` intact.
- Additivity fixed: generated defect_rate within ~±0.02 of requested.
- Fine-tune: retention probe holds AND adaptation probe passes.
- Both checkpoints saved; comparison table + figure produced.
- **Gate:** if the retention probe shows clustering collapsing and low body-LR didn't hold it, STOP
  and report — do not paper over it.

## Do NOT
- Don't overwrite pretrained artifacts; don't change the architecture beyond the vocab/conditioning
  rebuild; don't over-generate sim data; don't touch the pipeline/`validate.py` (next phase).
- Don't launch multiple fine-tune runs — one pipeline, then report.

Leave ready to inspect: the comparison table + figure, both loss curves, both probe curves, and
sample sheets from pretrained and scratch.
