
# Pilot — does clustering change scheme performance?

2026-10-05 00:05 · commit e497dd86e2 · defect rate 0.1 · 12 repeats · paired design · device cuda

Banks: 9 clustering levels, 500 maps each. Schemes: **floor** (no mitigation) and **fault-aware training**. The Yadav grouping remap is excluded — our harness never reproduced his published floors and that gate was closed unresolved.

| requested clustering | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 |
|---|---|---|---|---|---|---|---|---|---|
| produced Moran's I | 0.021 | 0.054 | 0.095 | 0.140 | 0.189 | 0.236 | 0.281 | 0.328 | 0.376 |

Clean MLP accuracy **88.17%**
Fault-aware network clean accuracy **82.46%** (trained with i.i.d. fault injection at rate 0.1)

## Accuracy after faults (mean ± s.d. over repeats)

| clustering | produced I | floor | fault-aware |
|---|---|---|---|
| 0.00 | 0.021 | 44.23 ± 9.16 | 70.25 ± 4.23 |
| 0.05 | 0.054 | 42.82 ± 6.90 | 69.03 ± 4.52 |
| 0.10 | 0.095 | 42.14 ± 9.60 | 69.01 ± 6.34 |
| 0.15 | 0.140 | 40.52 ± 8.13 | 67.69 ± 5.44 |
| 0.20 | 0.189 | 40.32 ± 7.06 | 68.31 ± 5.01 |
| 0.25 | 0.236 | 37.52 ± 3.79 | 64.82 ± 6.45 |
| 0.30 | 0.281 | 35.75 ± 10.13 | 64.00 ± 7.06 |
| 0.35 | 0.328 | 39.71 ± 7.22 | 64.35 ± 3.59 |
| 0.40 | 0.376 | 38.29 ± 8.85 | 64.44 ± 3.83 |
| *iid_dr0.1* | — | 43.35 ± 6.44 | — |
| *sim_dr0.1* | — | 21.52 ± 5.51 | — |

## Statistics

| scheme | slope (acc per unit Moran's I) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -17.86 | [-27.14, -7.68] | **YES** |
| fault_aware | -18.48 | [-26.47, -11.22] | **YES** |

| scheme | paired Δ (clustering 0.40 − 0.00) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -5.94 pts | [-12.66, +0.98] | **no** |
| fault_aware | -5.81 pts | [-8.69, -3.08] | **YES** |

## Difference of differences — does clustering hurt the schemes unequally?

| form | floor Δ | fault-aware Δ | difference | 95% CI | excludes 0? |
|---|---|---|---|---|---|
| absolute (pts) | -5.94 | -5.81 | -0.13 | [-4.67, +4.67] | **no** |
| relative (% of its own) | -9.44% | -8.00% | -1.44 | [-13.72, +12.44] | **no** |

**Not significant in both forms.** The claim that clustering changes the ranking between schemes is not supported; report only the within-scheme effects.

Raw per-repeat arrays: `benchmark/pilot_raw_fmnist_dr0.1.npz`

## Verdict

**Clustering changes scheme performance at this defect rate.** At least one CI excludes zero; read the direction off the slope sign.

Degenerate-output guard (all schemes): **PASS**
- floor: std 2.537 pts, range 35.75–44.23
- fault_aware: std 2.313 pts, range 64.00–70.25
