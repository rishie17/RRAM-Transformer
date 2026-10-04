# Gate (b) — pretrained vs scratch at n = 3 / 3

2026-10-04 · remote A40, GPU 4 · ~6 min wall-clock · single attempt (see "Differences" item 5)

## Outcome

| metric | pretrained (n=3) | scratch (n=3) | better arm | exact p, one-sided | two-sided | p ≤ 0.05 |
|---|---|---|---|---|---|---|
| defect-rate error | 0.0031 ± 0.0018 | 0.0075 ± 0.0029 | pre | **0.050** | 0.100 | **yes** |
| coupling adjacency | 0.9972 ± 0.0049 | 0.9046 ± 0.0159 | pre | **0.050** | 0.100 | **yes** |
| clustering correlation | 0.9934 ± 0.0073 | 0.9925 ± 0.0033 | pre | 0.400 | 0.800 | no |
| clustering slope (distance to 1.0) | 0.8935 ± 0.0461 | 0.8365 ± 0.0673 | pre | 0.150 | 0.300 | no |
| fault-type TV | 0.0592 ± 0.0222 | 0.0453 ± 0.0047 | scratch | 0.800 | 0.500 | no |
| SA1:SA0 (distance to 9.04/1.75 = 5.17) | 5.78 ± 2.49 | 4.09 ± 0.34 | scratch | 1.000 | 0.100 | no |
| epochs to stop | 27.7 ± 11.6 | 36.7 ± 4.2 | pre | 0.200 | 0.400 | no |

Test: all C(6,3) = 20 assignments of the six seeds into two arms of three. One-sided, direction
"pretrained better" fixed in code before the run (higher for coupling adjacency and clustering
correlation; lower for defect-rate error, TV and epochs; closer to target for slope and SA1:SA0).
Minimum achievable p = 1/20 = 0.050.

**Which gaps survive:**
- **Coupling adjacency reaches p = 0.050** — the previously surviving pretrained claim holds; the arms
  do not overlap (pretrained 1.0000 / 0.9915 / 1.0000, scratch 0.8878 / 0.9195 / 0.9066).
- **Defect-rate error reaches p = 0.050** — newly; it failed the old screen at n = 3/2.
- **Clustering correlation does NOT survive (p = 0.40)** — it passed the old 2× s.d. screen at n = 3/2.
  Both arms are at ≈ 0.99; the old gap came from the 27 Sep sample.
- Clustering slope, fault-type TV, SA1:SA0 and epochs-to-stop do not reach 0.05. Scratch is closer on
  fault-type TV and SA1:SA0.
- Both survivors sit exactly at the p floor, with 7 tests and no correction. **Under Bonferroni
  (0.05/7) or any family-wise correction, no gap survives.** Pretraining should be written as at most
  suggestive on these two conditioning-fidelity metrics, not as statistically separated.

## Updated artefacts
- `paper/NUMBERS.json`: `seeds.table` (now with `per_seed`, `exact_p`, `exact_p_two_sided`, n = 3/3),
  `seeds.gaps_p_le_0.05`, `seeds.epochs_*`, `seeds.convergence_claim_survives` (false). Stale
  `seeds.gaps_surviving_error_bars` (old n = 3/2 screen) **removed**.
- `paper/figures/fig_seeds.png`: **regenerated** from this run, all 7 metrics, mean ± s.d., p in
  each panel title. Cosmetic defect: the first two panel titles overlap.
- `paper/RESULTS.md`: **updated** — gate (b) table added; §7 corrections applied (claim 13 deleted and
  moved to *NOT claimed* with its replacement; 0.903 → 0.879 ± 0.024 and 0.999 → 0.972 ± 0.004;
  convergence, shape-coverage, FiLM and scheme-ranking claims cut; downstream and tiling claims added;
  limitation 3 now n = 3/3).

## Differences from the 27 Sep evaluation setup
1. **Evaluation code identical.** `metrics_for`, `evaluate`, `load`, `--reps 3`, `--data
   data_generated/rram_finetune_v2.pkl` unchanged since 27 Sep (diffed against `81eccb8`; only
   reporting code changed). All six `best.pt` and the data file are md5-identical local ↔ remote.
2. **Sampling is unseeded** (it was on 27 Sep too). Re-evaluating the same five 27 Sep checkpoints
   gave different numbers: e.g. pretrained clustering correlation 0.9986 ± 0.0005 then,
   0.9934 ± 0.0073 now; scratch coupling adjacency 0.8668 → 0.9046 with the third seed added. With 15
   maps per checkpoint, evaluation noise is part of the per-seed spread. I did not add a seed, because
   that would change the evaluation.
3. **Hardware/stack:** A40 + torch 2.6.0+cu124, versus RTX 3050 + local torch on 27 Sep.
4. **Statistic** changed as instructed: exact permutation test instead of the 2× s.d. screen. Directions
   for slope and SA1:SA0 are defined as distance to target (1.0; Chen DATE 2017 ratio 5.17). Epochs to
   stop added to the test.
5. **One relaunch:** the first launch died at import with a `SyntaxError` in the reporting code before
   any checkpoint was loaded. Fixed and relaunched once. There was exactly one evaluation attempt.
6. The remote's `git rev-parse` returned an unrelated hash (`d3a49ad`); the `commit` field on `seeds.*`
   keys was corrected to `0f4511cbf6+working-tree`.

## Raw script output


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
