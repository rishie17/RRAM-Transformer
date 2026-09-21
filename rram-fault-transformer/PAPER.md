# Controllable Synthesis of RRAM Crossbar Fault Maps with a Wafer-Pretrained Conditional Transformer

**Draft — 2026-09-21.** Numbers are current as of commit `c4e3d50`. Every figure
referenced lives in `figures/`.

---

## Abstract

Evaluating fault-tolerance schemes for RRAM crossbars requires fault maps with
controlled statistics: a given defect rate, a given degree of spatial clustering,
a given fault-type mix. Physics simulators generate such maps but expose only
their internal parameters, so obtaining a map with a *specified* spatial
statistic requires searching the parameter space. We present a conditional
autoregressive transformer that accepts the target statistics directly, and show
it tracks them closely: requested defect rate to within 0.0012, and requested
Moran's I with correlation 0.996.

The model is pretrained on 37,943 real wafer defect maps (MixedWM38) before
fine-tuning on simulated RRAM faults. Against an identically-configured model
trained from scratch, pretraining yields 8.8x better defect-rate precision,
perfect coupling-fault adjacency (1.000 vs 0.859), and — most usefully —
*independent* conditioning axes: the pretrained model holds its defect rate
within 0.004 while clustering is swept, where the scratch model drifts across
0.125-0.156.

We report three negative results that qualify these claims. A pretraining
advantage in clustering control (0.491 vs 0.152) disappeared once the simulator
was made to produce clustered maps at all; a coupling-adjacency gap of 0.95 vs
0.51 shrank to 1.000 vs 0.859 once the early-stopping criterion included that
metric; and against a per-map-fitted simulator, generated maps match real wafer
structure on 4 of 7 higher-order statistics — a tie, not a win. We therefore
claim controllability, not realism.

---

## 1. Motivation

A fault-tolerance scheme for an RRAM crossbar — remapping, ECC, redundant rows —
must be evaluated against fault maps whose statistics resemble a real device.
Two properties matter and are usually conflated:

1. **Realism.** Do the maps look like real defect patterns?
2. **Controllability.** Can you *ask* for a specific defect rate and a specific
   degree of clustering, and get it?

Controllability is what an evaluation actually needs. Sweeping clustering to find
where a remapping scheme breaks requires holding the defect rate fixed while
clustering varies. A simulator parameterised by hotspot sigma and a mixing weight
does not offer that: those knobs move both quantities at once, and recovering a
target Moran's I means generating, measuring, and searching.

This paper addresses controllability directly. The contribution is a generative
model that is *conditioned on the statistics themselves*, and an honest
accounting of what pretraining on real wafer data does and does not buy.

## 2. Method

### 2.1 Architecture

A decoder-only transformer generates the fault map one cell at a time in
row-major order (1024 steps for a 32x32 grid). Each cell attends to all
previously generated cells, so the model can express arbitrary spatial
dependence rather than sampling cells near-independently from a fixed likelihood
field, as the simulator does.

d_model 256, 8 layers, 8 heads, learned 2D positional embeddings, 7.5M
parameters.

### 2.2 Conditioning

The conditioning vector enters twice. It is prepended as a token, and it is also
projected to a per-block (scale, shift) pair that modulates every transformer
block — FiLM conditioning. The FiLM output projection is zero-initialised, so
training begins as an exact identity.

This is load-bearing. With prefix-token conditioning alone, a requested Moran's I
was tracked with a slope of 0.263 and saturated beyond 0.40: a single token at
position 0 does not survive 1024 autoregressive steps. Adding FiLM raised the
slope to 0.903 (Section 4.1).

### 2.3 Stage 1 — wafer pretraining

MixedWM38 provides 37,943 real wafer defect maps. Maps are resized to 32x32, with
three classes: off-disc, healthy, faulty. Eight dihedral variants per map give
303,544 examples, split by *source wafer* so that rotations of one wafer cannot
straddle train and validation.

The off-disc class is masked out of the loss via `ignore_index` while remaining
in the model input as spatial context. The model therefore never learns to draw
the wafer disc, and emits fully dense grids — which is what a crossbar, having no
empty positions, requires.

Conditioning: `[defect_rate, clustering_strength, sa1_ratio]`, where
`clustering_strength` is Moran's I of the faulty mask and `sa1_ratio` is a
constant sentinel at this stage (binary wafer data carries no fault typing; the
slot is kept so the input head need not be reshaped later).

### 2.4 Stage 2 — RRAM fine-tuning

A synthetic RRAM set of 10,000 typed 32x32 maps is generated with ten fault
classes (SA0-SA3, slow/fast write, Deep0/Deep3, coupling). Stuck-at weights are
calibrated to a measured 9%/1.75% SA1/SA0 split; the produced ratio is 5.08
against a 5.14 target. Coupling faults are placed as adjacent pairs *within* the
defect budget rather than added on top of it, so the produced defect rate tracks
the requested one to within 0.0002. Whole-line opens and shorts are included,
since a failed wordline is the case remapping handles worst.

Conditioning widens to seven dimensions, the first three matching stage 1 so they
warm-start.

Warm start transfers blocks, FiLM body and positional embeddings unchanged. RRAM
`none` is seeded from wafer `healthy`; each of the nine fault subtypes is seeded
from the wafer model's single generic `faulty` vector plus a mutually orthogonal
offset scaled to that tensor's own spread. The four new conditioning columns
start at zero. The body is frozen for two epochs while the seeded head settles,
then unfrozen at a lower learning rate.

**Checkpoint selection is by generation probe, not validation loss.** A
conditional generator can improve its held-out likelihood while getting worse at
honouring the conditioning it is handed; the probe measures defect-rate error,
clustering error and coupling adjacency on generated samples.

## 3. Experimental design

The central comparison is against **an identically-configured model trained from
random initialisation on the same data**, with the same trainer, the same
early-stopping rule and the same probe. Without this control, "our model
generates good fault maps" is unfalsifiable. The control is also what caught two
of the three negative results below.

## 4. Results

### 4.1 Stage 1: conditioning fidelity on wafer data

Sweeping each knob and measuring what is produced:

| knob | correlation | slope (1.0 = perfect) |
|---|---|---|
| Defect rate | 0.999 | 0.999 |
| Clustering (Moran's I) | 0.993 | 0.903 |

Two fixes were required to reach this. First, `clustering_strength` was
originally computed over the whole grid, counting the off-disc background as
coherent not-faulty; 18% of the label's value was disc geometry, and its range
reached 0.818 while a dense generated map can only reach ~0.44. The model was
being trained toward partly unreachable targets. Recomputing over live cells
only, together with FiLM, moved the slope from 0.263 to 0.903.

Figure: `figures/sweep_v2.png`.

### 4.2 Stage 2: pretrained vs scratch

Best checkpoint of each arm, both stopped on the same coupling-aware probe:

| metric | pretrained | scratch | target |
|---|---|---|---|
| **defect-rate error** | **0.0012** | 0.0106 | 0 |
| **coupling adjacency** | **1.000** | 0.859 | 1.0 |
| clustering correlation | **0.996** | 0.987 | 1.0 |
| clustering slope | 0.907 | **1.031** | 1.0 |
| fault-type TV distance | 0.065 | **0.034** | 0 |
| SA1:SA0 | 6.43 | **4.08** | 5.14 |

Figure: `figures/compare_v3.png`.

**Knob independence is the clearest effect and is not captured by any single
number above.** Across a clustering sweep from 0.0 to 0.4, the pretrained model
holds its produced defect rate within 0.004 of the requested 0.14. The scratch
model drifts between 0.125 and 0.156 — asking it for more clustering silently
changes how many faults it makes, which is precisely the confound an evaluation
sweep must avoid. This is the middle panel of `figures/compare_v3.png`.

The scratch model remains closer on the fault-type distribution. Pretraining
transfers spatial structure; it does not transfer a fault taxonomy the wafer
stage never had.

### 4.3 Realism against real wafers: a negative result

We tested whether generated maps reproduce real wafer structure better than the
hand-written simulator does. Both generators were matched to each held-out real
wafer's own defect rate, own Moran's I, and own disc mask; the simulator was
additionally given a per-map sweep over its contiguity parameter, keeping
whichever value landed closest to that wafer's clustering. Both were then scored
on higher-order statistics that neither had been fitted to.

| statistic | real | simulator | model | closer |
|---|---|---|---|---|
| n_blobs | 32.08 | 35.84 | 29.42 | model |
| mean_blob | 3.60 | 3.07 | 4.20 | simulator |
| largest_blob | 0.306 | 0.319 | 0.324 | simulator |
| roughness | 2.255 | 2.189 | 2.291 | model |
| edge_centre | −0.126 | −0.033 | **+0.058** | simulator |
| corr_lag2 | 0.136 | 0.156 | 0.142 | model |
| corr_lag4 | 0.118 | 0.138 | 0.136 | model |

4 of 7 to the model is a tie. **We therefore do not claim superior realism.**

One qualitative failure is worth stating plainly: real wafers in this sample are
centre-heavy (−0.126), and the model produces edge-heavy maps (+0.058) — the
wrong sign. Figure: `figures/reality_check.png`.

### 4.4 Wafer patterns are not reproduced

Breaking the radial profile down by MixedWM38's eight pure pattern classes shows
the cause. Defect rate in five rings, centre to rim, averaged over 8 held-out
maps per class:

| pattern | source | 1 | 2 | 3 | 4 | 5 | rim − centre |
|---|---|---|---|---|---|---|---|
| Center | real | 0.801 | 0.439 | 0.210 | 0.191 | 0.191 | **−0.610** |
| | model | 0.207 | 0.174 | 0.214 | 0.265 | 0.277 | +0.070 |
| Donut | real | 0.406 | 0.571 | 0.386 | 0.229 | 0.206 | **−0.200** |
| | model | 0.258 | 0.262 | 0.308 | 0.307 | 0.327 | +0.069 |
| Edge-Ring | real | 0.207 | 0.173 | 0.193 | 0.204 | 0.490 | **+0.283** |
| | model | 0.215 | 0.254 | 0.263 | 0.274 | 0.311 | +0.096 |
| Near-Full | real | 0.941 | 0.924 | 0.905 | 0.911 | 0.792 | −0.150 |
| | model | 0.883 | 0.869 | 0.892 | 0.893 | 0.914 | +0.032 |

The model produces an almost flat radial profile in every class, with a mild
uniform edge bias of +0.03 to +0.10. It misses the Center blob entirely (0.207
against 0.801 in the innermost ring), flattens the Donut's ring, and recovers
only a third of Edge-Ring's rim concentration. Figure:
`figures/pattern_check.png`.

The cause is the conditioning. The model receives defect rate and Moran's I, and
neither encodes *where*: a Center blob and an Edge-Ring can share a defect rate
and a clustering coefficient while looking nothing alike. Given only those two
numbers the model reproduces the conditional mean over all patterns, which is
roughly flat.

**This refines the main claim.** What pretraining transfers is *local* spatial
structure — whether neighbouring cells fail together, whether bridges land
adjacent — not *global* layout. That distinction is visible throughout the
results: every effect attributable to pretraining in Section 4.2 (coupling
adjacency, clustering correlation, knob independence) is a local statistic.

It also bounds the damage. A 16x16 crossbar has no rim, centre or donut, so the
global layout the model fails to reproduce has no analogue in the target domain,
while the local structure it does capture is exactly what matters there. The
limitation is real for wafer-map realism and largely moot for crossbar
generation.

The remedy is to condition on a radial descriptor — a few ring-wise defect rates,
or the pattern label — which is a preprocessing change and one retrain.

**What this experiment does establish**, indirectly, is the controllability
argument. Making the simulator competitive required fitting it to each real map
using that map's own Moran's I — an inverse problem solved by search, using the
answer as input. No such fit is available when generating a novel map to
specification. The model takes the target statistic as an argument.

## 5. Ablations

| change | effect |
|---|---|
| Prefix-token conditioning only | clustering slope 0.263, saturates past 0.40 |
| + on-disc relabelling and FiLM | slope 0.903 |
| Inverse-frequency class weighting | 44% faulty produced against a 14% target; SA2 over-produced 25x |
| Identical subtype warm-start seeds | SA1:SA0 11.20 against a 5.14 target |
| + orthogonal subtype seeds | SA1:SA0 3.52 |
| Body LR 3e-5 → 1e-4 | clustering error 0.0266 → 0.0140 *and* coupling gap 0.0123 → 0.0000 |

The class-weighting result is worth isolating: inverse-frequency weights span
555:1 against `none` across ten classes. Rare-class weighting is a tool for
classification. This model is sampled from, so the objective must reproduce the
data distribution rather than correct it.

## 6. Limitations

1. **The RRAM data is synthetic.** Every RRAM number traces to our own generator,
   calibrated to published stuck-at ratios but not validated against measured
   silicon. The wafer maps are the only real-fab data in the pipeline. This is
   the most significant limitation.
2. **No realism advantage was demonstrated** (Section 4.3), and wafer pattern
   classes are not reproduced at all (Section 4.4): the model emits a near-flat
   radial profile whatever the pattern, because its conditioning encodes how
   clustered a map is but not where the clusters sit.
3. **Two of our own earlier claims did not survive their controls.** A clustering
   advantage of 0.491 vs 0.152 turned out to depend on the simulator producing
   almost no clustered maps (mean Moran's I 0.097); widening it to 0.328 erased
   the gap. A coupling gap of 0.95 vs 0.51 shrank to 1.000 vs 0.859 once the
   early-stopping probe measured coupling at all. Both inflations were ~2x.
4. **Generation is slow.** No KV cache; 1024 sequential forward passes per map,
   roughly 11 s for one 32x32 map.
5. **Single seed.** No variance estimates across initialisations.

## 7. Conclusion

A wafer-pretrained conditional transformer generates RRAM fault maps to
specification: requested defect rate to 0.0012, requested clustering with
correlation 0.996, and — unlike a scratch-trained equivalent — with those two
axes independent. Pretraining on real wafer maps improves precision, coupling
adjacency and convergence speed, but does not transfer fault taxonomy and does
not produce demonstrably more realistic maps than a fitted simulator.

The defensible claim is control, not realism: the model turns "search a
simulator's parameter space until the output has the property you wanted" into
"ask for the property."

### Methodological note

Two results in this work were inflated roughly 2x before their controls were
corrected — once by training data that lacked the property being claimed, once by
an early-stopping criterion that omitted the metric being claimed. Both were
caught only because a from-scratch control arm was trained alongside. We suggest
that neither error is unusual, and that the control arm is what makes them
visible.

---

## Reproduction

```bash
# stage 1
python preprocess_wafer.py --out outputs/wafer_pretrain_v2.pkl     # in Preprocessing-wafer/
python scripts/pretrain_wafer.py --data .../wafer_pretrain_v2.pkl \
  --d-model 256 --n-layers 8 --n-heads 8 --batch-size 32 --epochs 10

# stage 2
python scripts/generate_rram_finetune.py --n 10000 --out data_generated/rram_finetune_v2.pkl
python scripts/finetune_rram.py --data data_generated/rram_finetune_v2.pkl --lr-body 1e-4
python scripts/finetune_rram.py --scratch --data data_generated/rram_finetune_v2.pkl

# evaluation
python scripts/compare_arms.py --data data_generated/rram_finetune_v2.pkl
python scripts/reality_check.py --n 48
```
