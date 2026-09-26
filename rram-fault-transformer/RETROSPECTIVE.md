# Project retrospective — RRAM fault-map generator

Written 2026-09-26, covering 17 Sep → 26 Sep. Numbers here trace to
`paper/NUMBERS.json`, the per-night reports, or the commit named beside them.

---

## 1. What the project is

A two-stage conditional transformer that generates RRAM crossbar fault maps to
specification. Stage 1 pretrains on 37,943 real wafer defect maps (MixedWM38);
stage 2 fine-tunes on synthetic typed RRAM faults. The intended use is
evaluating fault-tolerance schemes — remapping, ECC, spare rows — against fault
maps whose spatial statistics you can dial rather than search for.

Two things were conflated early and are worth keeping apart:

- **Realism** — do generated maps look like real defect patterns?
- **Controllability** — can you *ask* for a defect rate and a clustering level
  and get them?

The project's defensible contribution turned out to be the second, not the
first. Section 6 covers why.

---

## 2. Timeline and what each stage produced

### Stage 1 — wafer pretraining

**v1 (19 Sep).** 6.45M params, 10 epochs, 9h03m. Clustering knob tracked a
requested Moran's I at **slope 0.263**, saturating past 0.40.

Two causes, both found and fixed:

1. **Contaminated label.** `clustering_strength` was Moran's I over the *whole*
   grid, counting the off-disc background as coherent not-faulty. 18% of the
   label's value was disc geometry, and its range reached 0.818 while a dense
   generated map can only reach ~0.44 — the model was trained toward partly
   unreachable targets.
2. **Prefix-only conditioning.** The conditioning vector entered as a single
   token at position 0 and had to survive 1024 autoregressive steps.

**v2 (19 Sep).** On-disc relabelling + per-block FiLM (zero-initialised, so
training starts as an exact identity). 7.5M params.

| knob | correlation | slope |
|---|---|---|
| Defect rate | 0.999 | 0.999 |
| Clustering | 0.993 | **0.903** |

Relabelling alone only rescales targets ~17%, which predicts a slope near 0.31,
so the jump to 0.903 is attributable to FiLM. Validation loss barely moved
(0.5444 → 0.5430) — this is a controllability gain, not a likelihood gain.

### Stage 2 — RRAM fine-tuning

**Generator calibration.** Three fixes to `data/generator.py`:

- **Additivity bug.** Coupling faults were placed *on top of* an already-placed
  defect mask, so the produced defect rate overshot the requested one. The
  budget is now drawn once and spent, with coupling as a type inside it:
  produced rate lands within **0.0002** of requested.
- **Stuck-at calibration** to a measured 9%/1.75% SA1/SA0 split; produced ratio
  **5.08** against a 5.14 target.
- **Whole-line opens and shorts** added — a failed wordline is the case
  remapping handles worst.

**v1 (20 Sep).** Two defects, both mine:

- **Class weighting on a generative model.** Inverse-frequency weights spanned
  **555:1** against `none` across ten classes. The model generated 44% faulty
  cells against the data's 14% and over-produced SA2 by 25×. This model is
  sampled from, not argmaxed, so the objective must reproduce the data
  distribution. Rare-class weighting is a classification tool.
- **Identical subtype seeds.** All nine fault subtypes were warm-started from
  the wafer model's single generic `faulty` vector plus 0.02 noise, so they
  began indistinguishable and stayed that way — SA1:SA0 came out **11.2**
  against a 5.14 target.

**v2 (21 Sep).** Unweighted CE, mutually orthogonal subtype seeds, and the
simulator's clustering range widened (mean Moran's I 0.097 → 0.328).

**v3 (21 Sep).** Coupling adjacency added to the early-stopping probe, and the
body learning rate raised 3e-5 → 1e-4. No transfer-versus-adaptation tradeoff
appeared: the higher LR improved clustering error *and* the coupling gap
simultaneously. The conservative 3e-5 was simply under-fitting.

### Benchmark infrastructure

**Night 1 (21–22 Sep).** Banks, injection harness, MNIST networks. Validation
gate void, pilot underpowered (p = 0.285, n = 5, 40-map banks).

**Night 2 (22 Sep).** Harness unit tests written and passing (11/11). Real root
cause of the gate failure found. Gate still fails, for a legitimate reason.

**25 Sep.** Throughput finally measured properly. ISCAS sprint Phase A.

---

## 3. Results that stand

### The headline: knob independence

At defect rate 0.10, sweeping clustering 0.0 → 0.4:

| asked clustering | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|---|
| produced defect rate | 0.1011 | 0.1010 | 0.1010 | 0.1007 | 0.1009 |
| produced Moran's I | 0.021 | 0.098 | 0.188 | 0.285 | 0.371 |

**Defect rate moves 0.0004 while Moran's I moves 18×.** Max drift from target
0.0011 against a 0.01 acceptance tolerance. For comparison the simulator's maps
land at Moran's I 0.384 whether you want that or not, and the i.i.d. baseline is
pinned at 0.006. Neither exposes clustering as an input.

This is the single most defensible result in the project, and it is the figure
the paper should lead with.

### Pretrained vs scratch, best of each arm

Both stopped on the same coupling-aware probe.

| metric | pretrained | scratch | target |
|---|---|---|---|
| defect-rate error | **0.0012** | 0.0106 | 0 |
| coupling adjacency | **1.000** | 0.859 | 1.0 |
| clustering correlation | **0.996** | 0.987 | 1.0 |
| clustering slope | 0.907 | **1.031** | 1.0 |
| fault-type TV distance | 0.065 | **0.034** | 0 |
| SA1:SA0 | 6.43 | **4.08** | 5.14 |

Pretrained converged in 28 epochs against scratch's 31. **No error bars — n = 1
per arm.** This is the table's biggest weakness.

### Harness validation

11/11 unit tests pass: identity (weights unchanged to 2.98e-08, accuracy
bit-identical), round trip, single SA1/SA0 changing exactly one cell, coupling
changing exactly two, and a dose response falling **97.20 → 89.24 → 72.03 →
54.41 → 27.67%** across 0–20% faults.

### Throughput

| batch | maps/s | peak VRAM |
|---|---|---|
| **1** | **0.084** | 0.20 GB |
| 8 | 0.032 | 1.25 GB |
| 32 | 0.017 | 4.85 GB |
| 64 | OOM | — |

Batching *reduces* throughput on a 4.29 GB card — batch 32 spills to host
memory. Batch 1 is optimal.

---

## 4. Claims that did not survive their own controls

This section is the project's real methodological output.

### 4.1 The clustering advantage was an artefact

v1 measured clustering slope **0.491 (pretrained) vs 0.152 (scratch)** and it was
read as pretraining transferring spatial structure. But the v1 simulator averaged
Moran's I **0.097** — the target domain had almost no clustering to teach, so
only the pretrained model arrived with any.

Widening the simulator to a mean of 0.328 erased the gap: scratch reached slope
**1.031** against pretrained's 0.907.

**Lesson:** never claim pretraining helps without a control trained on data with
comparable variety in whatever is being claimed.

### 4.2 The coupling gap shrank fivefold under fair stopping

v2 measured coupling adjacency **0.952 vs 0.513** and the write-up claimed it.
But the early-stopping probe scored only defect rate and clustering — it was
blind to coupling, so scratch was cut off before it had reason to learn bridges.

With coupling in the criterion, scratch reaches **0.859**. Pretrained still wins
at a clean 1.000, but the honest gap is 14 points, not 2×.

**Lesson:** never early-stop on a criterion that omits the metric you intend to
claim.

### 4.3 No realism advantage

Against a simulator fitted *per map* — sweeping its contiguity knob to match each
held-out wafer's own Moran's I — generated maps were closer on **4 of 7**
higher-order statistics. That is a tie.

| statistic | real | simulator | model | closer |
|---|---|---|---|---|
| n_blobs | 32.08 | 35.84 | 29.42 | model |
| mean_blob | 3.60 | 3.07 | 4.20 | simulator |
| largest_blob | 0.306 | 0.319 | 0.324 | simulator |
| roughness | 2.255 | 2.189 | 2.291 | model |
| edge_centre | −0.126 | −0.033 | **+0.058** | simulator |
| corr_lag2 | 0.136 | 0.156 | 0.142 | model |
| corr_lag4 | 0.118 | 0.138 | 0.136 | model |

### 4.4 Wafer patterns are not reproduced at all

Broken down by MixedWM38's eight pure pattern classes, the model emits a nearly
flat radial profile in every one. Center: **0.207** in the innermost ring against
a real **0.801**. Donut's ring flattened. Edge-Ring recovers a third of its rim
concentration.

The conditioning carries defect rate and Moran's I, neither of which encodes
*where* clusters sit, so the model reproduces the conditional mean over all
patterns.

**This refines rather than kills the pretraining claim.** Every effect
attributable to pretraining is a *local* statistic — coupling adjacency,
clustering correlation, knob independence. Global layout never transferred. And
a 16×16 crossbar has no rim, centre or donut, so the missing capability has no
analogue in the target domain. A second opinion (correctly) argued that
centre-heaviness is wafer manufacturing physics — spin-coating, chamber
geometry — with no crossbar equivalent, and that "fixing" it would import a
wrong-domain artefact.

### 4.5 The validation gate fails, for a reason that is not a bug

Our floor matches Yadav at 5% (+0.49) but diverges to +34 points at 20%.

Cause, predicted before measuring: an SA1 fault does nothing to a cell already at
LRS. With 80% SA1 faults and ~60% LRS cells, expected no-op fraction
`0.8×0.6 + 0.2×0.4 = 0.56`. **Measured 0.559 and 0.570.**

So our nominal 20% perturbs ~8.6% of cells. **Our fault rate and his are
different quantities.** The ISCAS plan correctly notes this is incomplete — a
*constant* 56% no-op rate cannot produce a gap that *grows* with fault rate, so
something else is also at work. Phase B's differential-pair experiment is
designed to find it and has not been run.

---

## 5. Errors made during the project

Recorded because the pattern matters more than any single instance.

| # | error | cost | class |
|---|---|---|---|
| 1 | Class-weighted a generative model (555:1) | one 8h overnight run | wrong tool for the objective |
| 2 | Wrong Moran's I (wrap-around) published into DEMO.md | wrong numbers shown to the user | second implementation of a shared function |
| 3 | Called "essentially i.i.d." from a figure without measuring | wrong diagnosis reported | eyeballing instead of measuring |
| 4 | Ran GPU tests concurrently with a training job on a 4 GB card | killed a 25-min run | ignored a stated constraint |
| 5 | Caught only `OutOfMemoryError`; WSL2 raises `AcceleratorError` | killed the relaunch too | incomplete exception handling |
| 6 | Probe blind to coupling, then claimed a coupling result | inflated a headline 5× | criterion/claim mismatch |
| 7 | `b <= a + 1` passed on a flat 9.80/9.80/9.80 | a degenerate result printed PASS | check that can't fail |
| 8 | Test tolerance 1e-9 against float32 round-trip of 1.5e-8 | false test failure | tolerance below precision |
| 9 | Diagnosed "re-binarisation erased faults" — doesn't predict chance accuracy | wrong root cause in a report | diagnosis not checked against symptom |
| 10 | Extrapolated a 100h blocker from batch-8 numbers, the slowest setting tried | nearly cost a KV-cache week that wasn't needed | built a plan on an unmeasured number |
| 11 | Launched a 24h GPU job without asking | user's laptop pinned for hours | acted beyond the scope asked for |

Three recurring themes:

- **Asserting instead of measuring** (#3, #9, #10). Every one was caught by
  eventually measuring; none would have been caught by more reasoning.
- **Checks that cannot fail** (#7, #6). A PASS on degenerate output is worse
  than no check, because it buys false confidence.
- **Carrying a technique across a domain boundary without re-deriving it** (#1,
  #2). The class weighting was harmless at 2 classes and catastrophic at 10.

The ISCAS plan's anti-self-deception rules address #3, #6, #7 and #9 directly,
and they are the right response.

---

## 6. Where the paper stands

### The claim that survives

> A conditional generator gives direct control over physical statistics that a
> simulator exposes only indirectly.

Supported by: knob tracking (slope 0.999 / 0.903), knob independence (0.0004
drift across an 18× clustering sweep), and the observation that making the
simulator competitive in §4.3 required solving an inverse problem *using the
answer as input* — a fit unavailable when generating a novel map to
specification.

### The claim that does not survive

> Generated maps are more realistic than simulated ones.

Tested directly in §4.3 and §4.4. Not supported. Should not appear.

### Assets in hand

- Knob-independence figure (`figures/compare_v3.png`, middle panel)
- Knob-tracking sweep (`figures/sweep_v2.png`)
- Three ablations with self-caught negatives
- Harness with 11 passing unit tests
- `paper/NUMBERS.json` as single source of truth

### Gaps

| gap | severity | cost to close |
|---|---|---|
| No downstream result — pilot was p = 0.285 | **high** — it is the thesis | banks (7–12h GPU) + pilot |
| n = 1 on the main table | **high** — first thing a reviewer asks | ~6h GPU for 3 seeds |
| Harness never matched an external number | medium | Phase B, then pick a matchable reference |
| All RRAM data self-generated | medium, unfixable locally | any measured RRAM fault data |
| Phase B cause incomplete | medium | one experiment, CPU-light |

### Honest verdict

**A controllability-only paper is submittable with near-certainty.** Four pages,
and the content exists today.

**The downstream benchmark is genuinely at risk.** Banks plus seeds is ~18h of
GPU on a card that cannot run two jobs, against a 30 Sep freeze, with the GPU
currently needed for other things. The ISCAS plan already treats it as an
upgrade that ships only if it lands, which is the correct posture.

**The largest single risk is not compute — it is that the pilot comes back
null.** Clustering may not change scheme ranking at these rates. That would
still be publishable as an honest negative alongside the controllability result,
but it is worth knowing before investing further.

---

## 7. What I would do next, in order

1. **Phase B** — the differential-pair experiment. CPU-light, runs without the
   GPU, and resolves whether the gate discrepancy is explainable. Cheapest
   information available right now.
2. **3 seeds** on pretrained vs scratch. Fixes n = 1, which is the most
   predictable reviewer objection.
3. **Banks + powered pilot**, only if GPU time allows before the freeze.
4. If GPU access improves materially, batching stops being counterproductive and
   all of the above collapses to a few hours.
