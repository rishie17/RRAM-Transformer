
# Pilot — does clustering change scheme performance?

2026-10-05 00:03 · commit e497dd86e2 · defect rate 0.05 · 12 repeats · paired design · device cuda

Banks: 9 clustering levels, 500 maps each. Schemes: **floor** (no mitigation) and **fault-aware training**. The Yadav grouping remap is excluded — our harness never reproduced his published floors and that gate was closed unresolved.

| requested clustering | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 |
|---|---|---|---|---|---|---|---|---|---|
| produced Moran's I | 0.025 | 0.059 | 0.098 | 0.149 | 0.188 | 0.232 | 0.276 | 0.323 | 0.368 |

Clean MLP accuracy **97.88%**
Fault-aware network clean accuracy **97.29%** (trained with i.i.d. fault injection at rate 0.05)

## Accuracy after faults (mean ± s.d. over repeats)

| clustering | produced I | floor | fault-aware |
|---|---|---|---|
| 0.00 | 0.025 | 83.71 ± 4.78 | 93.58 ± 1.11 |
| 0.05 | 0.059 | 83.16 ± 4.66 | 92.90 ± 1.06 |
| 0.10 | 0.098 | 85.49 ± 3.17 | 93.78 ± 0.95 |
| 0.15 | 0.149 | 82.01 ± 5.20 | 92.99 ± 1.12 |
| 0.20 | 0.188 | 78.98 ± 4.07 | 91.88 ± 2.26 |
| 0.25 | 0.232 | 79.99 ± 4.88 | 92.01 ± 1.39 |
| 0.30 | 0.276 | 76.84 ± 7.28 | 91.60 ± 2.76 |
| 0.35 | 0.323 | 76.05 ± 6.49 | 90.25 ± 4.49 |
| 0.40 | 0.368 | 78.93 ± 6.83 | 91.43 ± 3.31 |
| *iid_dr0.05* | — | 86.62 ± 4.26 | — |
| *sim_dr0.05* | — | 82.12 ± 6.76 | — |

## Statistics

| scheme | slope (acc per unit Moran's I) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -23.00 | [-32.30, -14.27] | **YES** |
| fault_aware | -8.41 | [-14.20, -4.23] | **YES** |

| scheme | paired Δ (clustering 0.40 − 0.00) | 95% CI | excludes 0? |
|---|---|---|---|
| floor | -4.78 pts | [-8.73, -0.98] | **YES** |
| fault_aware | -2.15 pts | [-4.33, -0.55] | **YES** |

## Difference of differences — does clustering hurt the schemes unequally?

| form | floor Δ | fault-aware Δ | difference | 95% CI | excludes 0? |
|---|---|---|---|---|---|
| absolute (pts) | -4.78 | -2.15 | -2.63 | [-6.61, +0.96] | **no** |
| relative (% of its own) | -5.52% | -2.28% | -3.25 | [-7.92, +1.03] | **no** |

**Not significant in both forms.** The claim that clustering changes the ranking between schemes is not supported; report only the within-scheme effects.

Raw per-repeat arrays: `benchmark/pilot_raw_e1_dr0.05.npz`

## Extra banks vs clustering 0.00 (paired by repeat)

| bank | produced I | scheme | bank acc [95% CI] | clustering-0.00 acc [95% CI] | paired Δ (bank − 0.00) [95% CI] | excludes 0? |
|---|---|---|---|---|---|---|
| iid_dr0.05 | 0.002 | floor | 84.75 [81.71, 87.47] | 83.71 [81.03, 86.14] | +1.04 [-3.44, +5.74] | **no** |
| iid_dr0.05 | 0.002 | fault_aware | 93.72 [92.99, 94.43] | 93.58 [92.94, 94.13] | +0.14 [-0.77, +1.20] | **no** |

## Verdict

**Clustering changes scheme performance at this defect rate.** At least one CI excludes zero; read the direction off the slope sign.

Degenerate-output guard (all schemes): **PASS**
- floor: std 3.032 pts, range 76.05–85.49
- fault_aware: std 1.073 pts, range 90.25–93.78
