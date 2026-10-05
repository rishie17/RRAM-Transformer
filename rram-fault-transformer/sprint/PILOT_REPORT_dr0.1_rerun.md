
# Pilot — does clustering change scheme performance?

2026-10-05 00:03 · commit e497dd86e2 · defect rate 0.1 · 12 repeats · paired design · device cuda

Banks: 9 clustering levels, 500 maps each. Schemes: **floor** (no mitigation) and **fault-aware training**. The Yadav grouping remap is excluded — our harness never reproduced his published floors and that gate was closed unresolved.

| requested clustering | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 |
|---|---|---|---|---|---|---|---|---|---|
| produced Moran's I | 0.021 | 0.054 | 0.095 | 0.140 | 0.189 | 0.236 | 0.281 | 0.328 | 0.376 |

Clean MLP accuracy **97.88%**
Fault-aware network clean accuracy **96.48%** (trained with i.i.d. fault injection at rate 0.1)

## Accuracy after faults (mean ± s.d. over repeats)

| clustering | produced I | floor | fault-aware |
|---|---|---|---|
| 0.00 | 0.021 | 60.77 ± 4.39 | 87.91 ± 2.16 |
| 0.05 | 0.054 | 58.63 ± 8.34 | 87.68 ± 2.92 |
| 0.10 | 0.095 | 61.54 ± 8.38 | 88.79 ± 2.08 |
| 0.15 | 0.140 | 57.96 ± 9.28 | 88.49 ± 2.16 |
| 0.20 | 0.189 | 58.49 ± 4.94 | 87.03 ± 3.54 |
| 0.25 | 0.236 | 58.43 ± 7.97 | 86.82 ± 3.73 |
| 0.30 | 0.281 | 61.47 ± 6.84 | 88.38 ± 2.27 |
| 0.35 | 0.328 | 59.59 ± 7.11 | 87.76 ± 2.88 |
| 0.40 | 0.376 | 55.03 ± 8.04 | 85.80 ± 2.44 |
| *iid_dr0.1* | — | 64.25 ± 7.31 | — |
| *sim_dr0.1* | — | 41.50 ± 11.97 | — |

## Statistics

| scheme | slope (acc per unit Moran's I) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -7.30 | [-19.42, +2.41] | **no** |
| fault_aware | -4.06 | [-7.58, -0.65] | **YES** |

| scheme | paired Δ (clustering 0.40 − 0.00) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -5.74 pts | [-10.58, -1.11] | **YES** |
| fault_aware | -2.11 pts | [-3.77, -0.37] | **YES** |

## Difference of differences — does clustering hurt the schemes unequally?

| form | floor Δ | fault-aware Δ | difference | 95% CI | excludes 0? |
|---|---|---|---|---|---|
| absolute (pts) | -5.74 | -2.11 | -3.63 | [-8.69, +1.12] | **no** |
| relative (% of its own) | -9.07% | -2.35% | -6.72 | [-14.93, +0.96] | **no** |

**Not significant in both forms.** The claim that clustering changes the ranking between schemes is not supported; report only the within-scheme effects.

Raw per-repeat arrays: `benchmark/pilot_raw_dr0.1_rerun.npz`

## Extra banks vs clustering 0.00 (paired by repeat)

| bank | produced I | scheme | bank acc [95% CI] | clustering-0.00 acc [95% CI] | paired Δ (bank − 0.00) [95% CI] | excludes 0? |
|---|---|---|---|---|---|---|
| iid_dr0.1 | 0.000 | floor | 60.55 [57.12, 63.66] | 60.77 [58.52, 63.23] | -0.22 [-2.43, +2.21] | **no** |
| iid_dr0.1 | 0.000 | fault_aware | 89.62 [88.70, 90.45] | 87.91 [86.67, 89.00] | +1.72 [+0.35, +3.16] | **YES** |

## Verdict

**Clustering changes scheme performance at this defect rate.** At least one CI excludes zero; read the direction off the slope sign.

Degenerate-output guard (all schemes): **PASS**
- floor: std 1.929 pts, range 55.03–61.54
- fault_aware: std 0.890 pts, range 85.80–88.79
