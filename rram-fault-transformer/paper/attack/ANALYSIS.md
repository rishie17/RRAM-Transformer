# Part 0: analysis on existing data (6 Oct 2026)

Producer: `python -m benchmark.attack_analysis` (A11–A14), run once. Keys: `attack.a11_bank_composition`,
`attack.a12_training_support`, `attack.a13_level_trends`, `attack.a14_exploratory`, `attack.a15_throughput`.

## A11. Bank composition (500 maps per bank)
Column dispersion is the index of dispersion: variance (ddof 1) / mean of the 32 per-column fault counts.
Mean over maps; values near 1 mean Poisson-like (uniform), larger values mean clumped.

| bank | defect rate (mean) | Moran's I (mean) | line-cell share | column dispersion | perm I | perm column dispersion |
|---|---|---|---|---|---|---|
| gen dr0.05 I0.00 | 0.0527 | 0.026 | 0.000 | 0.99 | 0.031 | 1.01 |
| gen dr0.05 I0.20 | 0.0522 | 0.189 | 0.000 | 1.81 | 0.032 | 1.00 |
| gen dr0.05 I0.40 | 0.0517 | 0.368 | 0.001 | 2.96 | 0.032 | 1.00 |
| iid dr0.05 | 0.0498 (s.d. 0) | ≈0 | 0 | 0.95 | — | — |
| gen dr0.10 I0.00 | 0.1010 | 0.022 | 0.000 | 0.95 | 0.029 | 0.97 |
| gen dr0.10 I0.20 | 0.1009 | 0.187 | 0.001 | 1.84 | 0.029 | 0.96 |
| gen dr0.10 I0.40 | 0.1003 | 0.375 | 0.002 | 3.36 | 0.028 | 0.95 |
| iid dr0.10 | 0.0996 (s.d. 0) | ≈0 | 0 | 0.89 | — | — |

All 9 levels per rate are in NUMBERS (including row dispersion and s.d.s).
- **Fault count.** The produced defect rate falls slightly with clustering: 0.0527 → 0.0517 at dr 0.05
  (−1.9 %) and 0.1010 → 0.1003 at dr 0.10 (−0.7 %). The clustered conditions therefore hold slightly *fewer*
  faults than the scattered ones.
- **Fault-type mix, I 0.00 → 0.40.** It is stable to within 1.7 points per class. The largest shift is
  SW_fast, 0.247 → 0.230 at dr 0.05. SA1 is 0.230 → 0.236; coupling 0.122 → 0.126.
- **Line defects.** At most 0.2 % of faulty cells at any level.
- **Spatial spread.** Column (and row) dispersion rises monotonically with I, from about 1 to about 3.
  The permuted banks sit at about 1.0, with I about 0.03 (the residual comes from coupling pairs staying
  adjacent).

## A12. Training support (`rram_finetune_v2.pkl`, conditioning columns)
| | n | dr ∈ [0.09, 0.11] | … and I < 0.106 | dr ∈ [0.04, 0.06] | … and I < 0.05 |
|---|---|---|---|---|---|
| train | 9,000 | 787 | 78 | 798 | 48 |
| val | 1,000 | 87 | 10 | 93 | 6 |
| pooled | 10,000 | 874 | **88** | 891 | **54** |

The fine-tuning set does contain near-random maps in both target regions: 88 maps at dr ≈ 0.10 with
I < 0.106, and 54 at dr ≈ 0.05 with I < 0.05. The full 2-D histogram is in NUMBERS.

## A13. Levels as units (OLS over 9 per-level means, slope per 0.1 I, t(7) 95 % CI)
| run | unmitigated | fault-aware | residual r (between arms) |
|---|---|---|---|
| MNIST dr 0.05 (original) | −2.30 [−3.57, −1.03] | −0.74 [−1.30, −0.19] | +0.81 |
| MNIST dr 0.10 (re-run) | −0.73 [−2.05, +0.59] | −0.41 [−0.98, +0.17] | +0.76 |
| FMNIST dr 0.05 | −1.97 [−3.14, −0.79] | −0.90 [−2.05, +0.24] | +0.40 |
| FMNIST dr 0.10 | −1.79 [−2.89, −0.68] | −1.85 [−2.49, −1.21] | +0.70 |

- 5 of 8 slopes exclude zero when each level is one data point. **MNIST dr 0.10 does not, for either scheme.**
- The two arms' residuals are positively correlated (r = 0.40–0.81). This confirms the reviewers' point:
  level-specific bank noise is shared between arms, so the repeat-based CIs understate uncertainty.

## A14. Exploratory: does dispersion explain loss beyond I?
18 level points (MNIST dr 0.05 and dr 0.10). Loss = clean accuracy − per-level mean.

| scheme | R², loss ~ I | R², loss ~ I + column dispersion |
|---|---|---|
| unmitigated | 0.024 | 0.210 |
| fault-aware | 0.082 | 0.220 |

- **Exploratory only.** Pooling two rates without a rate term leaves most variance (the rate offset)
  unexplained in both models.
- Column dispersion adds some explanatory power, but this is not a test.

## A15. Throughput (bank model `ft_lrbody_1e4`, 32 × 32 maps)
| device | batch 1 | batch 32 | batch 128 |
|---|---|---|---|
| A40 (one GPU) | 0.257 maps/s | **0.545 maps/s** | 0.524 maps/s (19.3 GB) |
| RTX 3050 4 GB (WSL2) | 0.095 maps/s | did not complete: spilled to shared memory, stopped after ~25 min | not attempted |

A 500-map bank takes about 15 min on one A40 GPU (measured: 893–898 s per 500 maps), so X3 used 500 maps.

## A16. Leakage: is the FA training bank the E1 test bank?
**Yes.** `benchmark/pilot.py` trains the FA network on `banks[f"iid_dr{dr}"]` (line 141), and E1 tested on
the same `iid_dr{dr}` bank (`--extra iid_dr{dr}`). The two draw from the same 500 maps. E1's iid-vs-I=0
comparison for the fault-aware arm is therefore on the network's own training distribution, and partly on
its own training maps.
