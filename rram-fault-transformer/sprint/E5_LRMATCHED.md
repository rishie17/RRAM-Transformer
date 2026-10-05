
## Job 2a — seed aggregation

2026-10-05 18:00 · commit d3a49adca4 · 20 samples per clustering level

**n = 5 pretrained, 5 scratch.**

### Per-seed values (reviewer asked for these, not just mean +/- s.d.)

**pretrained** (n=5)
| metric | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |
|---|---|---|---|---|---|
| defect_rate_error | 0.0036 | 0.0052 | 0.0006 | 0.0030 | 0.0011 |
| coupling_adjacency | 0.9989 | 0.9883 | 0.9986 | 0.9965 | 0.9963 |
| clustering_corr | 0.9970 | 0.9962 | 0.9993 | 0.9968 | 0.9966 |
| clustering_slope | 0.9083 | 0.8617 | 0.9074 | 0.8842 | 0.8799 |
| fault_type_tv | 0.0546 | 0.0592 | 0.0329 | 0.0538 | 0.0580 |
| sa1_sa0 | 6.5970 | 3.4487 | 5.0233 | 4.8370 | 6.3723 |

**scratch** (n=5)
| metric | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |
|---|---|---|---|---|---|
| defect_rate_error | 0.0020 | 0.0025 | 0.0057 | 0.0037 | 0.0007 |
| coupling_adjacency | 0.9866 | 0.9931 | 0.9851 | 0.9548 | 0.9881 |
| clustering_corr | 0.9890 | 0.9926 | 0.9901 | 0.9921 | 0.9898 |
| clustering_slope | 0.8548 | 0.8572 | 0.8237 | 0.8628 | 0.8605 |
| fault_type_tv | 0.0398 | 0.0333 | 0.0350 | 0.0260 | 0.0315 |
| sa1_sa0 | 4.1010 | 4.0623 | 4.0659 | 4.3497 | 4.7852 |

| metric | pretrained (n=5) | scratch (n=5) |
|---|---|---|
| defect_rate_error | 0.0027 ± 0.0019 | 0.0029 ± 0.0019 |
| coupling_adjacency | 0.9957 ± 0.0043 | 0.9815 ± 0.0153 |
| clustering_corr | 0.9972 ± 0.0012 | 0.9907 ± 0.0016 |
| clustering_slope | 0.8883 ± 0.0197 | 0.8518 ± 0.0160 |
| fault_type_tv | 0.0517 ± 0.0108 | 0.0331 ± 0.0050 |
| sa1_sa0 | 5.2556 ± 1.2787 | 4.2728 ± 0.3103 |
| epochs_to_stop | 25.8 ± 8.6 | 27.8 ± 3.4 |

Raw stopping epochs: pretrained [40, 17, 26, 23, 23], scratch [29, 32, 26, 23, 29]

### Does 'pretrained converges faster' survive?

- pretrained 25.8 ± 8.6 (range 17.2–34.4)
- scratch 27.8 ± 3.4 (range 24.4–31.2)

**DROP THE CLAIM** — ±1 s.d. intervals overlap.
Reporting the means alone would misrepresent a spread this wide. The convergence-speed claim does not appear in the paper.

### Exact permutation test (all splits, one-sided)

n = 5 pretrained vs 5 scratch -> **252 splits**, minimum achievable one-sided p = 1/252 = **0.004**.

| metric | pretrained | scratch | better arm | exact p, one-sided | p<=0.05 |
|---|---|---|---|---|---|
| defect_rate_error | 0.0027 | 0.0029 | pre | **0.429** (two-sided 0.857) | no |
| coupling_adjacency | 0.9957 | 0.9815 | pre | **0.008** (two-sided 0.016) | **yes** |
| clustering_corr | 0.9972 | 0.9907 | pre | **0.004** (two-sided 0.008) | **yes** |
| clustering_slope | 0.8883 | 0.8518 | pre | **0.008** (two-sided 0.016) | **yes** |
| fault_type_tv | 0.0517 | 0.0331 | scratch | **0.988** (two-sided 0.032) | no |
| sa1_sa0 | 5.2556 | 4.2728 | scratch | **0.579** (two-sided 0.849) | no |
| epochs_to_stop | 25.8000 | 27.8000 | pre | **0.333** (two-sided 0.667) | no |

| metric | exact p | Holm-adjusted p | Holm <= 0.05 |
|---|---|---|---|
| defect_rate_error | 0.4286 | 1.0000 | no |
| coupling_adjacency | 0.0079 | 0.0476 | **yes** |
| clustering_corr | 0.0040 | 0.0278 | **yes** |
| clustering_slope | 0.0079 | 0.0476 | **yes** |
| fault_type_tv | 0.9881 | 1.0000 | no |
| sa1_sa0 | 0.5794 | 1.0000 | no |
| epochs_to_stop | 0.3333 | 1.0000 | no |

One-sided p = fraction of the 252 splits whose 'pretrained better' gap is at least the observed one. Direction fixed in advance (see BETTER).

Wrote `paper/strengthen/fig_seeds_lrmatched.png`
