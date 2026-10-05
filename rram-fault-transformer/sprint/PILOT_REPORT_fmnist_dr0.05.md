
# Pilot — does clustering change scheme performance?

2026-10-05 00:04 · commit e497dd86e2 · defect rate 0.05 · 12 repeats · paired design · device cuda

Banks: 9 clustering levels, 500 maps each. Schemes: **floor** (no mitigation) and **fault-aware training**. The Yadav grouping remap is excluded — our harness never reproduced his published floors and that gate was closed unresolved.

| requested clustering | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 |
|---|---|---|---|---|---|---|---|---|---|
| produced Moran's I | 0.025 | 0.059 | 0.098 | 0.149 | 0.188 | 0.232 | 0.276 | 0.323 | 0.368 |

Clean MLP accuracy **88.17%**
Fault-aware network clean accuracy **84.77%** (trained with i.i.d. fault injection at rate 0.05)

## Accuracy after faults (mean ± s.d. over repeats)

| clustering | produced I | floor | fault-aware |
|---|---|---|---|
| 0.00 | 0.025 | 63.46 ± 7.56 | 75.78 ± 2.92 |
| 0.05 | 0.059 | 60.76 ± 4.89 | 74.77 ± 3.55 |
| 0.10 | 0.098 | 62.81 ± 8.27 | 75.29 ± 3.31 |
| 0.15 | 0.149 | 60.59 ± 8.18 | 76.78 ± 4.62 |
| 0.20 | 0.188 | 56.04 ± 9.28 | 74.25 ± 5.03 |
| 0.25 | 0.232 | 58.94 ± 7.61 | 75.63 ± 4.64 |
| 0.30 | 0.276 | 59.35 ± 7.82 | 75.36 ± 6.27 |
| 0.35 | 0.323 | 56.23 ± 8.18 | 70.30 ± 7.32 |
| 0.40 | 0.368 | 56.14 ± 6.64 | 73.53 ± 4.96 |
| *iid_dr0.05* | — | 63.41 ± 4.69 | — |
| *sim_dr0.05* | — | 58.94 ± 6.53 | — |

## Statistics

| scheme | slope (acc per unit Moran's I) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -19.69 | [-33.68, -5.03] | **YES** |
| fault_aware | -9.05 | [-17.78, -1.32] | **YES** |

| scheme | paired Δ (clustering 0.40 − 0.00) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -7.32 pts | [-11.56, -3.29] | **YES** |
| fault_aware | -2.25 pts | [-5.85, +1.03] | **no** |

## Difference of differences — does clustering hurt the schemes unequally?

| form | floor Δ | fault-aware Δ | difference | 95% CI | excludes 0? |
|---|---|---|---|---|---|
| absolute (pts) | -7.32 | -2.25 | -5.07 | [-10.71, +0.40] | **no** |
| relative (% of its own) | -10.95% | -2.76% | -8.19 | [-15.91, -0.53] | **YES** |

**Not significant in both forms.** The claim that clustering changes the ranking between schemes is not supported; report only the within-scheme effects.

Raw per-repeat arrays: `benchmark/pilot_raw_fmnist_dr0.05.npz`

## Verdict

**Clustering changes scheme performance at this defect rate.** At least one CI excludes zero; read the direction off the slope sign.

Degenerate-output guard (all schemes): **PASS**
- floor: std 2.658 pts, range 56.04–63.46
- fault_aware: std 1.764 pts, range 70.30–76.78
