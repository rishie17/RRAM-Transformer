# Part 1: results (6 Oct 2026)

All runs are on the local RTX 3050 in deterministic mode (`benchmark/attack.py`). Statistics:
`python -m benchmark.attack_stats --write`, run once after all data existed, writing `attack.x1_*` …
`attack.x5_*`. Raw arrays are in `benchmark/attack_raw/*.npz`. Slopes are per 0.1 of produced Moran's I.
Δ is accuracy in points.

## Determinism (precondition for X2–X4)
The seed-0 network was trained in two separate processes:
- fault-aware weights max |Δ| = **0.0** (fc1 and fc2);
- every accuracy array max |Δ| = **0.0**.

The unmitigated arm also equals the original pilot (`pilot_raw.npz`) exactly. In X4, the unmitigated arm
equals X2's for all 5 seeds (max |Δ| 0.0). FA clean accuracy over seeds 0–4: 97.29, 97.28, 97.52, 97.42,
97.30 %.

## X1. Permutation control (network seed 0)
Same faults, same classes, same tile slot; only positions are randomised.

| rate | scheme | Δ_perm(0.40) = orig − perm [95 % CI] | excludes 0 | slope of (orig − perm) [CI] |
|---|---|---|---|---|
| 0.05 | unmitigated | −4.26 [−9.94, +1.66] | no | −2.25 [−3.47, −1.11] |
| 0.05 | fault-aware | −1.04 [−3.40, +1.08] | no | −0.74 [−1.27, −0.35] |
| 0.10 | unmitigated | −5.20 [−12.27, +1.32] | no | −0.52 [−2.27, +1.27] |
| 0.10 | fault-aware | **−2.87 [−4.04, −1.62]** | **yes** | −0.36 [−0.93, +0.21] |

**Pre-registered reading.** On one network, the primary CI excludes 0 in 1 of 4 cells; the other three
point the same way but include 0. The secondary slope excludes 0 at dr 0.05 for both schemes. X2 is the
5-network version.

## X2. Network replication (5 networks, hierarchical bootstrap, 10,000 resamples)
| rate | scheme | Δ(0.40 − 0.00) | Δ_perm(0.40) | slope | between-network s.d. (Δ / Δ_perm / slope) |
|---|---|---|---|---|---|
| 0.05 | unmitigated | −2.20 [−4.55, +0.10] | **−2.78 [−4.79, −0.87]** | **−1.27 [−1.93, −0.65]** | 2.40 / 1.08 / 0.69 |
| 0.05 | fault-aware | **−1.57 [−2.40, −0.79]** | **−1.32 [−2.08, −0.56]** | **−0.58 [−0.83, −0.36]** | 0.74 / 0.48 / 0.20 |
| 0.10 | unmitigated | **−2.93 [−5.73, −0.05]** | **−4.82 [−7.67, −2.11]** | −0.26 [−1.09, +0.49] | 2.52 / 1.93 / 0.88 |
| 0.10 | fault-aware | **−2.96 [−4.05, −1.93]** | **−3.47 [−4.59, −2.49]** | **−0.62 [−0.89, −0.39]** | 0.90 / 0.82 / 0.26 |

Bold = CI excludes 0.
- **Δ_perm excludes 0 in all four cells.** Arrangement alone costs accuracy at identical count and
  composition.
- **The unmitigated endpoint at dr 0.05 is smaller than the seed-0 network suggested:** −2.20 against
  −4.78, and its CI just includes 0. Seed 0 was at the high end; between-network s.d. is 2.4.
- **The unmitigated slope at dr 0.10 includes 0.** Its per-level curve is non-monotone, as in the pilot.

## X3. Bank replication (endpoints, dr 0.05)
3 banks × 5 networks; two-level bootstrap.
- Banks: the original, B1 (bank model with a new sampling seed), and B2 (pretrained seed 2).
- Produced I of the replication banks at requested 0.00 / 0.40: B1 0.025 / 0.374; B2 0.026 / 0.368.

| scheme | Δ(0.40 − 0.00) [CI] | bank-to-bank s.d. | per bank (orig, B1, B2) | Δ_perm(0.40) per bank |
|---|---|---|---|---|
| unmitigated | **−5.29 [−10.61, −1.69]** | 5.12 | −2.20, −2.47, −11.19 | −2.78, −4.10, −12.27 |
| fault-aware | **−2.31 [−3.11, −1.54]** | 0.77 | −1.57, −2.26, −3.10 | −1.32, −2.93, −3.96 |

The effect replicates in sign on every bank, and Δ_perm is negative on every bank. The magnitude depends
strongly on which model produced the maps: B2, from a different pretrained seed, is about 5× harsher for the
unmitigated network. Bank-to-bank variation is the largest source of uncertainty in the unmitigated arm.

## X4. Clustered fault-aware training (5 networks, paired by network and repeat)
| | FA trained on i.i.d. faults | FA trained on generated clustered maps | difference (clustered − i.i.d.) |
|---|---|---|---|
| slope per 0.1 I | −0.58 [−0.83, −0.36] | **+0.04 [−0.12, +0.19]** | **+0.61 [+0.48, +0.77]** |
| Δ(0.40 − 0.00) | −1.57 [−2.40, −0.79] | +0.18 [−0.35, +0.88] | — |
| clean accuracy (mean ± s.d.) | 97.36 ± 0.10 % | 97.29 ± 0.11 % | — |

**Pre-registered reading: met.**
- The slope difference is positive with a CI excluding 0. Training on generated clustered maps (a disjoint
  pool of 1,000 maps, 200 per level at I ∈ {0, 0.1, …, 0.4}) removes the measured clustering sensitivity.
- The cost is about 0.07 points of clean accuracy.
- Per-level accuracy (clustered − i.i.d. training) is −0.09 at the lowest level (I ≈ 0.02) and positive at the other eight (Fig. `fig_attack` (b)).

## X5. Simulator overlay (network seed 0, dr 0.05)
- **Settings:** the E4 lookup on the sigma-3.4 row.
- **Produced I at dr 0.05 is below target:** 0.069, 0.178, 0.291 for targets 0.15, 0.25, 0.35. The produced
  defect rate is 0.0498; the generator banks hold 0.052.

| scheme | simulator bank | produced I | simulator acc [CI] | generator acc at same I [CI] |
|---|---|---|---|---|
| unmitigated | target 0.15 | 0.069 | 86.54 [83.58, 89.27] | 83.74 [81.88, 85.48] |
| unmitigated | target 0.25 | 0.178 | 86.94 [83.69, 90.03] | 79.74 [77.81, 81.59] |
| unmitigated | target 0.35 | 0.291 | 84.20 [81.26, 86.97] | 76.59 [73.88, 79.53] |
| fault-aware | target 0.15 | 0.069 | 94.40 [93.76, 94.97] | 93.12 [92.63, 93.56] |
| fault-aware | target 0.25 | 0.178 | 93.90 [93.14, 94.63] | 92.16 [91.09, 93.05] |
| fault-aware | target 0.35 | 0.291 | 93.35 [91.80, 94.55] | 91.17 [90.02, 92.37] |

- At matched produced I, the simulator's maps cost less accuracy than the generator's: by 2.8–7.6 points
  unmitigated and 1.3–2.2 points fault-aware. The CIs separate at the two higher levels for the
  unmitigated network.
- **Two confounds, not separated here.** The simulator banks hold about 4 % fewer faults (0.0498 vs ~0.052),
  and the simulator's clusters have a different morphology (E4/coverage: fewer, larger blobs).
- **What this shows:** Moran's I alone does not determine the accuracy cost. Two fault models at equal I
  give different answers.

Figure: `fig_attack.pdf`. (a) X2 dr 0.05, original vs permuted maps. (b) X4, FA i.i.d. vs FA clustered.
Markers are the mean over 5 networks × 12 repeats; bars are per-level hierarchical 95 % CIs.
