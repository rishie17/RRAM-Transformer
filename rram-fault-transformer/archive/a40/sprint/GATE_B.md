
## Job 2a — seed aggregation

2026-10-04 18:44 · commit d3a49adca4 · 3 samples per clustering level

**n = 3 pretrained, 3 scratch.**

### Per-seed values (reviewer asked for these, not just mean +/- s.d.)

**pretrained** (n=3)
| metric | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| defect_rate_error | 0.0029 | 0.0050 | 0.0014 |
| coupling_adjacency | 1.0000 | 0.9915 | 1.0000 |
| clustering_corr | 0.9962 | 0.9852 | 0.9989 |
| clustering_slope | 0.9293 | 0.8415 | 0.9098 |
| fault_type_tv | 0.0557 | 0.0830 | 0.0390 |
| sa1_sa0 | 6.6761 | 2.9706 | 7.7059 |

**scratch** (n=3)
| metric | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| defect_rate_error | 0.0109 | 0.0062 | 0.0055 |
| coupling_adjacency | 0.8878 | 0.9195 | 0.9066 |
| clustering_corr | 0.9914 | 0.9962 | 0.9898 |
| clustering_slope | 0.8981 | 0.8466 | 0.7648 |
| fault_type_tv | 0.0405 | 0.0457 | 0.0498 |
| sa1_sa0 | 3.8582 | 3.9318 | 4.4775 |

| metric | pretrained (n=3) | scratch (n=3) |
|---|---|---|
| defect_rate_error | 0.0031 ± 0.0018 | 0.0075 ± 0.0029 |
| coupling_adjacency | 0.9972 ± 0.0049 | 0.9046 ± 0.0159 |
| clustering_corr | 0.9934 ± 0.0073 | 0.9925 ± 0.0033 |
| clustering_slope | 0.8935 ± 0.0461 | 0.8365 ± 0.0673 |
| fault_type_tv | 0.0592 ± 0.0222 | 0.0453 ± 0.0047 |
| sa1_sa0 | 5.7842 ± 2.4904 | 4.0892 ± 0.3383 |
| epochs_to_stop | 27.7 ± 11.6 | 36.7 ± 4.2 |

Raw stopping epochs: pretrained [40, 17, 26], scratch [38, 40, 32]

### Does 'pretrained converges faster' survive?

- pretrained 27.7 ± 11.6 (range 16.1–39.3)
- scratch 36.7 ± 4.2 (range 32.5–40.8)

**DROP THE CLAIM** — ±1 s.d. intervals overlap.
Reporting the means alone would misrepresent a spread this wide. The convergence-speed claim does not appear in the paper.

### Exact permutation test (all splits, one-sided)

n = 3 pretrained vs 3 scratch -> **20 splits**, minimum achievable one-sided p = 1/20 = **0.050**.

| metric | pretrained | scratch | better arm | exact p, one-sided | p<=0.05 |
|---|---|---|---|---|---|
| defect_rate_error | 0.0031 | 0.0075 | pre | **0.050** (two-sided 0.100) | **yes** |
| coupling_adjacency | 0.9972 | 0.9046 | pre | **0.050** (two-sided 0.100) | **yes** |
| clustering_corr | 0.9934 | 0.9925 | pre | **0.400** (two-sided 0.800) | no |
| clustering_slope | 0.8935 | 0.8365 | pre | **0.150** (two-sided 0.300) | no |
| fault_type_tv | 0.0592 | 0.0453 | scratch | **0.800** (two-sided 0.500) | no |
| sa1_sa0 | 5.7842 | 4.0892 | scratch | **1.000** (two-sided 0.100) | no |
| epochs_to_stop | 27.6667 | 36.6667 | pre | **0.200** (two-sided 0.400) | no |

One-sided p = fraction of the 20 splits whose 'pretrained better' gap is at least the observed one. Direction fixed in advance (see BETTER).

Wrote `paper/figures/fig_seeds.png`
