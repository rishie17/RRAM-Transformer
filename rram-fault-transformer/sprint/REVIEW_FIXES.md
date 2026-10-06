
# Review fixes — 2026-09-30 06:56 · commit 0f4511cbf6

## Task 1 — effective Moran's I after tiling

Layer 1 is 200x784, tiled as **7x25 = 175 maps**, doubled to 350 for the differential pair. 20 assemblies per condition.

### defect rate 0.05

| requested | per-map produced | effective (tiled layer) | effective (after pair) |
|---|---|---|---|
| 0.00 | 0.0252 | **0.0255** | 0.0252 |
| 0.05 | 0.0586 | **0.0562** | 0.0550 |
| 0.10 | 0.0984 | **0.0975** | 0.0949 |
| 0.15 | 0.1492 | **0.1461** | 0.1426 |
| 0.20 | 0.1878 | **0.1872** | 0.1849 |
| 0.25 | 0.2327 | **0.2329** | 0.2296 |
| 0.30 | 0.2785 | **0.2750** | 0.2720 |
| 0.35 | 0.3221 | **0.3214** | 0.3183 |
| 0.40 | 0.3670 | **0.3621** | 0.3594 |

Range swept — requested **0.400** · per-map **0.342** · tiled layer **0.337** · after pair **0.334**
Tiling retains **98.5%** of the per-map clustering range; after the differential pair, **97.8%**.
### defect rate 0.1

| requested | per-map produced | effective (tiled layer) | effective (after pair) |
|---|---|---|---|
| 0.00 | 0.0223 | **0.0215** | 0.0210 |
| 0.05 | 0.0523 | **0.0537** | 0.0518 |
| 0.10 | 0.0943 | **0.0939** | 0.0899 |
| 0.15 | 0.1394 | **0.1391** | 0.1334 |
| 0.20 | 0.1887 | **0.1848** | 0.1773 |
| 0.25 | 0.2359 | **0.2342** | 0.2258 |
| 0.30 | 0.2803 | **0.2765** | 0.2694 |
| 0.35 | 0.3261 | **0.3265** | 0.3188 |
| 0.40 | 0.3764 | **0.3698** | 0.3621 |

Range swept — requested **0.400** · per-map **0.354** · tiled layer **0.348** · after pair **0.341**
Tiling retains **98.3%** of the per-map clustering range; after the differential pair, **96.3%**.


## Task 4 — clustering under-shoot, stated directly

Slope 0.879 means requested clustering is under-delivered by **12%**. Quoting the slope alone hides this; the table does not.

| requested Moran's I | produced | shortfall |
|---|---|---|
| 0.00 | 0.030 | -0.030 |
| 0.10 | 0.110 | -0.010 |
| 0.20 | 0.191 | +0.009 |
| 0.30 | 0.288 | +0.012 |
| 0.40 | 0.380 | +0.020 |

Inverse calibration fitted on this existing sweep: `request = 1.135 * target -0.027`. Asking for 0.427 should deliver ~0.40.
Residual after linear calibration: max 0.0088, mean 0.0044.

Defect-rate knob under-delivers by 2.8% (slope 0.972).

**Correction to the framing above.** "12% under-shoot" describes the slope, not
the error. The relationship is affine, not proportional: it *over*-delivers at
low clustering (request 0.00 → 0.030) and *under*-delivers at high (0.40 →
0.380). Max absolute error is 0.030, at the zero end. After the linear
calibration above the residual is 0.0088 max / 0.0044 mean. Both descriptions
belong in the paper — the slope alone hides the offset, and "12% shortfall"
alone misstates the direction at low clustering.

## Task 5 — FiLM ablation confound, disclosed

The improvement from clustering slope **0.263 → 0.903** bundles two changes made
in the same revision:

1. **Per-block FiLM conditioning** added on top of the prefix token.
2. **The on-disc label fix** — `clustering_strength` had been computed over the
   whole grid, counting off-disc background as coherent not-faulty, which put
   18% of the label's value into disc geometry and pushed its range to 0.818
   while a dense generated map can only reach ~0.44.

**No FiLM-with-old-labels run exists**, so the gain cannot be attributed to
either change alone. A rough bound is available from arithmetic rather than a
run: relabelling alone rescales targets by roughly 17%, which would predict a
slope near 0.31, so most of the remaining gain is plausibly FiLM — but that is
an inference, not a measurement.

**Paper wording must say the two are confounded.** Running the separating
ablation is out of scope under the freeze.

## Task 6 — device citation for the stuck-at split

**Found and confirmed.** The 9.04% SA1 / 1.75% SA0 figures are fabrication
measurements reported in:

> L. Chen, J. Li, Y. Chen, Q. Deng, J. Shen, X. Liang, L. Jiang,
> "Accelerator-friendly neural-network training: Learning variations and defects
> in RRAM crossbar," *DATE 2017*, European Design and Automation Association.

These are the values the field reuses; the same pair appears in subsequent
fault-tolerance work. `config.py` already attributes them to "Chen"; the full
citation is now pinned. **No softening needed** — the wording "calibrated to a
measured 9%/1.75% split" is supportable with this reference.

Our generator produces a ratio of 5.08 against Chen's 9.04/1.75 = 5.17.

## Tasks 3 & 7 — bank forensics (07:14, commit 0f4511cbf6)

### Task 3 — inert fraction per fault class

A stuck-at fault is inert when the cell already holds that value. The deployed conductance is derived from the weight, so the inert fraction depends on the weight distribution, not only on the fault mix.

| fault class | share of faults | inert fraction |
|---|---|---|
| SA0 | 0.0371 | 0.5004 |
| SA1 | 0.2246 | 0.0000 |
| SA2 | 0.0127 | 0.0000 |
| SA3 | 0.0148 | 0.0000 |
| SW_slow | 0.1373 | 0.0000 |
| SW_fast | 0.2330 | 0.0000 |
| Deep0 | 0.0330 | 0.0000 |
| Deep3 | 0.1795 | 0.0000 |
| Coupling | 0.1280 | 0.0000 |

Write and deep faults are inert by construction only if the nearest wrong level equals the current one, which the mapping excludes — hence 0.

**Clustering measured over effective (non-inert) faults only.** A fault that changes nothing should not count toward spatial structure.

| requested | Moran's I, all faults | Moran's I, effective only |
|---|---|---|
| 0.00 | 0.0223 | **0.0226** |
| 0.10 | 0.0943 | **0.0937** |
| 0.20 | 0.1887 | **0.1843** |
| 0.30 | 0.2803 | **0.2746** |
| 0.40 | 0.3764 | **0.3667** |

Range swept — all faults **0.354**, effective only **0.344** (97.2% retained). The clustering effect is measured over a comparable span once inert faults are removed.

### Task 7b — why the simulator bank is 13.5 points harsher

| bank | defect rate | Moran's I | line-defect cells | SA1 share | SA0 share | coupling share |
|---|---|---|---|---|---|---|
| gen_dr0.1_cl0.4 | 0.1003 | 0.376 | 0.01/map | 0.228 | 0.039 | 0.125 |
| iid_dr0.1 | 0.0996 | -0.002 | 0.00/map | 0.226 | 0.036 | 0.128 |
| sim_dr0.1 | 0.0996 | 0.344 | 0.51/map | 0.293 | 0.053 | 0.136 |

### Task 7a — shape coverage at matched defect rate and Moran's I

Matched on Moran's I in [0.315, 0.496]: 300 generator maps, 97 simulator maps.

| statistic | generator (mean ± s.d.) | simulator (mean ± s.d.) | broader? |
|---|---|---|---|
| blobs | 36.785 ± 7.903 | 24.217 ± 9.478 | no |
| mean_size | 2.899 ± 0.875 | 5.042 ± 3.037 | no |
| largest | 0.387 ± 0.131 | 0.504 ± 0.178 | no |
| elong | 2.077 ± 2.781 | 3.620 ± 5.672 | no |
| row_I | 0.375 ± 0.057 | 0.387 ± 0.149 | no |
| col_I | 0.357 ± 0.056 | 0.397 ± 0.148 | no |

Generator has the broader spread on **0/6** shape statistics at matched headline numbers.

**Coverage is not broader.** The capability claim that the generator explores cluster shapes the simulator cannot reach is NOT supported and must be dropped.
