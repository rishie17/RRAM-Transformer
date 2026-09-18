# Claude Code — Relabel + FiLM Retrain (one run, overnight)

**Goal:** fix the clustering conditioning (label bug + weak injection), retrain once, leave a sweep
to inspect tomorrow. Runs locally overnight on the 3050 (~9h) — fine.

**HARD GUARDRAIL — do not lose the current model.** Before touching anything, archive the existing
checkpoint and cache to a timestamped folder. Every new artifact goes to a NEW path. If the retrain
is worse, the current working model must still exist untouched. Never overwrite `best.pt` or the
existing cache.

**Discipline:** ONE run. Bundle both fixes, launch once, do not kick off extra runs. Stop and report
on any failed acceptance check.

---

## Step 0 — Archive current state (do this FIRST)
- Copy the current best checkpoint → `archive/pretrain_v1/best.pt`
- Copy the current cache `wafer_pretrain.pkl` → `archive/pretrain_v1/`
- Copy current `wafer.py`, `config.py`, and any DEMO/report files → `archive/pretrain_v1/`
- Write `archive/pretrain_v1/NOTE.txt`: "wafer pretrain before on-disc relabel + FiLM; clustering
  knob slope ~0.26, saturates >0.40." Confirm the copies exist before proceeding.

## Step 1 — Fix A: on-disc Moran's I label (`wafer.py`)
- `clustering_strength` (conditioning col 1) is currently computed over the WHOLE grid, counting
  off-disc `no-cell` as coherent background → inflates the label and pushes its range past what a
  dense grid can physically reach (labels hit 0.809; achievable max ~0.44).
- Recompute Moran's I over **live cells only** (healthy + faulty; exclude no-cell from both the value
  vector and the neighbor graph).
- Keep the metric definition otherwise identical to `evaluation/compare.py` so wafer-stage and
  RRAM-stage numbers stay comparable.
- Re-preprocess to a **NEW cache** `wafer_pretrain_v2.pkl` (do not overwrite v1).
- Print the new `clustering_strength` distribution (min/median/max/percentiles). Sanity: max should
  now be ~0.4–0.45, not 0.8.
- **Normalization:** if conditioning is normalized before the model, recompute the norm stats on v2
  and make sure GENERATION uses the same stats. Mismatch here silently breaks the knob.

## Step 2 — Fix B: per-layer FiLM conditioning (`model/`)
- First check: is conditioning currently injected ONLY as a prefix token? If yes, that's the ¼-slope
  cause — a single prefix washes out over 1024 autoregressive steps.
- Add **FiLM-style per-layer conditioning:** project the 3-dim conditioning vector to per-block
  `(scale, shift)` and modulate each transformer block's hidden state (or add a conditioning-derived
  bias at every block). Keep the prefix token too — FiLM is additional, not a replacement.
- Do not change anything else in the architecture.

## Step 3 — Retrain (NEW checkpoint dir)
- Train on `wafer_pretrain_v2.pkl`, same trainer/config as before.
- Save to `checkpoints/pretrain_v2/` — never touch v1's checkpoints.
- Keep no-cell loss masking, class weighting, early stopping as-is.

## Step 4 — Post-run clustering sweep (the deliverable)
- Fix defect_rate = 0.30. Ask clustering ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}, 3 samples each, average.
- Produce `sweep_v2.png` + a printed asked-vs-got table, and report the slope and correlation.
- Also a defect-rate sweep (fix clustering 0.3; ask defect {0.1,0.2,0.3,0.5,0.6}) for reference.

## Acceptance (report all)
- v1 artifacts archived and intact.
- New label max ≈ 0.4–0.45 (not 0.8).
- Retrain completes; loss decreases; saved to v2 dir.
- **Gate for fine-tuning:** clustering sweep slope meaningfully improved — target ~0.7+, monotonic,
  less saturation than the 0.26 baseline. If it still saturates hard, the FiLM fix was insufficient —
  STOP and report, do NOT proceed to fine-tune.

## Do NOT
- Do not overwrite v1 checkpoint or cache.
- Do not launch more than one training run.
- Do not start fine-tuning — that's the next phase, gated on the sweep above.
- Do not "improve" the architecture beyond FiLM + the label fix.

Leave `sweep_v2.png`, the asked-vs-got table, and the loss curve ready to inspect.
