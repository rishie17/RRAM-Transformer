
# Pilot — does clustering change scheme performance?

2026-09-29 20:07 · commit 0f4511cbf6 · defect rate 0.1 · 12 repeats · paired design · device cuda

Banks: 9 clustering levels, 500 maps each. Schemes: **floor** (no mitigation) and **fault-aware training**. The Yadav grouping remap is excluded — our harness never reproduced his published floors and that gate was closed unresolved.

| requested clustering | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 |
|---|---|---|---|---|---|---|---|---|---|
| produced Moran's I | 0.021 | 0.054 | 0.095 | 0.140 | 0.189 | 0.236 | 0.281 | 0.328 | 0.376 |

Clean MLP accuracy **97.88%**
Fault-aware network clean accuracy **96.59%** (trained with i.i.d. fault injection at rate 0.1)

## Accuracy after faults (mean ± s.d. over repeats)

| clustering | produced I | floor | fault-aware |
|---|---|---|---|
| 0.00 | 0.021 | 60.77 ± 4.39 | 88.16 ± 1.91 |
| 0.05 | 0.054 | 58.63 ± 8.34 | 88.15 ± 2.92 |
| 0.10 | 0.095 | 61.54 ± 8.38 | 88.77 ± 2.55 |
| 0.15 | 0.140 | 57.96 ± 9.28 | 89.13 ± 1.80 |
| 0.20 | 0.189 | 58.49 ± 4.94 | 87.16 ± 3.80 |
| 0.25 | 0.236 | 58.43 ± 7.97 | 87.42 ± 3.49 |
| 0.30 | 0.281 | 61.47 ± 6.84 | 89.16 ± 1.64 |
| 0.35 | 0.328 | 59.59 ± 7.11 | 87.91 ± 2.73 |
| 0.40 | 0.376 | 55.03 ± 8.04 | 85.52 ± 2.42 |
| *iid_dr0.1* | — | 64.25 ± 7.31 | — |
| *sim_dr0.1* | — | 41.50 ± 11.97 | — |

## Statistics

| scheme | slope (acc per unit Moran's I) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -7.30 | [-19.42, +2.41] | **no** |
| fault_aware | -4.63 | [-7.26, -2.19] | **YES** |

| scheme | paired Δ (clustering 0.40 − 0.00) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -5.74 pts | [-10.58, -1.11] | **YES** |
| fault_aware | -2.63 pts | [-4.05, -1.16] | **YES** |

## Difference of differences — does clustering hurt the schemes unequally?

| form | floor Δ | fault-aware Δ | difference | 95% CI | excludes 0? |
|---|---|---|---|---|---|
| absolute (pts) | -5.74 | -2.63 | -3.11 | [-7.97, +1.57] | **no** |
| relative (% of its own) | -9.07% | -2.96% | -6.11 | [-14.07, +1.53] | **no** |

**Not significant in both forms.** The claim that clustering changes the ranking between schemes is not supported; report only the within-scheme effects.

## Verdict

**Clustering changes scheme performance at this defect rate.** At least one CI excludes zero; read the direction off the slope sign.

Degenerate-output guard (all schemes): **PASS**
- floor: std 1.929 pts, range 55.03–61.54
- fault_aware: std 1.074 pts, range 85.52–89.16

Wrote `paper/figures/fig_pilot.png`

# Pilot — does clustering change scheme performance?

2026-09-29 20:56 · commit 0f4511cbf6 · defect rate 0.05 · 12 repeats · paired design · device cuda

Banks: 9 clustering levels, 500 maps each. Schemes: **floor** (no mitigation) and **fault-aware training**. The Yadav grouping remap is excluded — our harness never reproduced his published floors and that gate was closed unresolved.

| requested clustering | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 |
|---|---|---|---|---|---|---|---|---|---|
| produced Moran's I | 0.025 | 0.059 | 0.098 | 0.149 | 0.188 | 0.232 | 0.276 | 0.323 | 0.368 |

Clean MLP accuracy **97.88%**
Fault-aware network clean accuracy **97.31%** (trained with i.i.d. fault injection at rate 0.05)

## Accuracy after faults (mean ± s.d. over repeats)

| clustering | produced I | floor | fault-aware |
|---|---|---|---|
| 0.00 | 0.025 | 83.71 ± 4.78 | 93.89 ± 0.91 |
| 0.05 | 0.059 | 83.16 ± 4.66 | 92.93 ± 0.99 |
| 0.10 | 0.098 | 85.49 ± 3.17 | 94.10 ± 0.67 |
| 0.15 | 0.149 | 82.01 ± 5.20 | 93.38 ± 1.54 |
| 0.20 | 0.188 | 78.98 ± 4.07 | 91.86 ± 2.25 |
| 0.25 | 0.232 | 79.99 ± 4.88 | 92.08 ± 1.37 |
| 0.30 | 0.276 | 76.84 ± 7.28 | 92.00 ± 2.42 |
| 0.35 | 0.323 | 76.05 ± 6.49 | 90.42 ± 3.92 |
| 0.40 | 0.368 | 78.93 ± 6.83 | 92.31 ± 2.24 |
| *iid_dr0.05* | — | 86.62 ± 4.26 | — |
| *sim_dr0.05* | — | 82.12 ± 6.76 | — |

## Statistics

| scheme | slope (acc per unit Moran's I) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -23.00 | [-32.30, -14.27] | **YES** |
| fault_aware | -7.42 | [-11.52, -4.01] | **YES** |

| scheme | paired Δ (clustering 0.40 − 0.00) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -4.78 pts | [-8.73, -0.98] | **YES** |
| fault_aware | -1.58 pts | [-3.05, -0.40] | **YES** |

## Difference of differences — does clustering hurt the schemes unequally?

| form | floor Δ | fault-aware Δ | difference | 95% CI | excludes 0? |
|---|---|---|---|---|---|
| absolute (pts) | -4.78 | -1.58 | -3.19 | [-7.05, +0.35] | **no** |
| relative (% of its own) | -5.52% | -1.68% | -3.85 | [-8.43, +0.39] | **no** |

**Not significant in both forms.** The claim that clustering changes the ranking between schemes is not supported; report only the within-scheme effects.

## Verdict

**Clustering changes scheme performance at this defect rate.** At least one CI excludes zero; read the direction off the slope sign.

Degenerate-output guard (all schemes): **PASS**
- floor: std 3.032 pts, range 76.05–85.49
- fault_aware: std 1.087 pts, range 90.42–94.10

Wrote `paper/figures/fig_pilot.png`
