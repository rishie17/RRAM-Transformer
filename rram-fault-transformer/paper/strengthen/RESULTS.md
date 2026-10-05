# Part B — results (5 Oct 2026)

All runs are on the local RTX 3050 (12 repeats, paired, seeds 1000 + r, 2,000-resample percentile bootstrap,
the pilot's own code). CIs are 95 %. Δ = paired accuracy difference, requested clustering 0.40 − 0.00.
Raw per-repeat arrays are saved for every run listed here. E5 was not run.

## Cross-cutting finding: fault-aware training is not bit-reproducible
Re-running dr 0.05 with identical code and seeds:
- **Unmitigated arm: identical**, with max |difference| 0.0 against `benchmark/pilot_raw.npz` over 12 × 9 values.
- **Fault-aware arm: not identical.** Clean accuracy is 97.29 % vs 97.31 % originally, and per-repeat
  values differ by up to 4.24 points. The fault-aware network is trained on the GPU, and that training
  is non-deterministic.

So every fault-aware number is one draw of the training process. The paired design controls map
placement, not this training variation.

| | original run | re-run |
|---|---|---|
| dr 0.05 fault-aware slope | −7.42 [−11.52, −4.01] | −8.41 [−14.20, −4.23] |
| dr 0.05 fault-aware Δ | −1.58 [−3.05, −0.40] | −2.15 [−4.33, −0.55] |
| dr 0.05 difference between schemes (abs) | −3.19 [−7.05, +0.35] | −2.63 [−6.61, +0.96] |

Every CI keeps its side of zero.

## E1 — uniform injection vs generator at requested I = 0
Bank `iid_dr{dr}` was run as an extra condition after the sweep, inside the same per-repeat RNG. The sweep
is therefore unchanged and the comparison is paired by repeat. Produced Moran's I is the mean I over the bank's first 100 maps (pilot `bank_moran`).

| rate | scheme | iid acc [CI] | gen I=0 acc [CI] | paired Δ (iid − gen I=0) [CI] | excludes 0 |
|---|---|---|---|---|---|
| 0.05 | unmitigated | 84.75 [81.71, 87.47] | 83.71 [81.03, 86.14] | +1.04 [−3.44, +5.74] | no |
| 0.05 | fault-aware | 93.72 [92.99, 94.43] | 93.58 [92.94, 94.13] | +0.14 [−0.77, +1.20] | no |
| 0.10 | unmitigated | 60.55 [57.12, 63.66] | 60.77 [58.52, 63.23] | −0.22 [−2.43, +2.21] | no |
| 0.10 | fault-aware | 89.62 [88.70, 90.45] | 87.91 [86.67, 89.00] | **+1.72 [+0.35, +3.16]** | **yes** |

Produced Moran's I of the iid banks: 0.002 (dr 0.05) and 0.000 (dr 0.10). Generator at I = 0: 0.025 and 0.021.

**Pre-registered reading.** In 3 of 4 cells, generator I ≈ 0 is equivalent to uniform injection in this
harness. **Finding:** at dr 0.10, the fault-aware network scores 1.72 points higher on uniform faults than
on the generator's I ≈ 0 maps. Nothing was adjusted.

**Context, from `benchmark/banks/stats.json`.** The two banks do not hold identical fault counts. The iid
banks place exactly round(dr · 1024) faults, giving 0.0498 / 0.0996. The generator's I = 0 banks produce
0.0527 / 0.1010, so they hold about 5.8 % more faults at dr 0.05 and 1.4 % more at dr 0.10. The iid
fault-aware network was trained on the same iid bank it is tested on here.

## E2 — dr 0.10 re-run with data retained
Raw arrays: `benchmark/pilot_raw_dr0.1_rerun.npz`. Report: `sprint/PILOT_REPORT_dr0.1_rerun.md`.
Settings are identical to the original (same banks, seeds, 8 + 4 epochs, `iid_dr0.1` fault-aware recipe).

| statistic | recorded (text only) | re-run | same? |
|---|---|---|---|
| clean / fault-aware clean acc | 97.88 / 96.59 | 97.88 / 96.48 | clean yes; fault-aware no |
| unmitigated slope | −7.30 [−19.42, +2.41] | −7.30 [−19.42, +2.41] | identical |
| unmitigated Δ | −5.74 [−10.58, −1.11] | −5.74 [−10.58, −1.11] | identical |
| fault-aware slope | −4.63 [−7.26, −2.19] | −4.06 [−7.58, −0.65] | **differs** |
| fault-aware Δ | −2.63 [−4.05, −1.16] | −2.11 [−3.77, −0.37] | **differs** |
| difference between schemes, abs | −3.11 [−7.97, +1.57] | −3.63 [−8.69, +1.12] | **differs** |
| difference between schemes, rel | −6.11 [−14.07, +1.53] | −6.72 [−14.93, +0.96] | **differs** |

The differences come from the fault-aware arm alone (see the cross-cutting finding). Conclusions are unchanged:
the unmitigated slope CI includes 0, the other three CIs exclude 0, and the difference between schemes is
not significant. Per the brief, the paper uses the re-run and states the discrepancy.

**MNIST tally, panel (a) original dr 0.05 + panel (b) re-run dr 0.10:** 7 of 8 slope/Δ CIs exclude zero.

Figure: `fig_main.pdf`, (a) dr 0.05 (original arrays), (b) dr 0.10 (re-run).

## E3 — Fashion-MNIST
The same MLP (784–200–10), recipe, banks and protocol, with only the dataset changed (official FMNIST
IDX files, md5-verified). Both rates were run. Clean accuracy is 88.17 %.

| | dr 0.05 | dr 0.10 |
|---|---|---|
| fault-aware clean acc | 84.77 % | 82.46 % |
| unmitigated slope | −19.69 [−33.68, −5.03] ✅ | −17.86 [−27.14, −7.68] ✅ |
| fault-aware slope | −9.05 [−17.78, −1.32] ✅ | −18.48 [−26.47, −11.22] ✅ |
| unmitigated Δ | −7.32 [−11.56, −3.29] ✅ | −5.94 [−12.66, +0.98] ❌ |
| fault-aware Δ | −2.25 [−5.85, +1.03] ❌ | −5.81 [−8.69, −3.08] ✅ |
| difference between schemes, abs | −5.07 [−10.71, +0.40] | −0.13 [−4.67, +4.67] |
| difference between schemes, rel | −8.19 [−15.91, −0.53] (excludes 0) | −1.44 [−13.72, +12.44] |
| both forms significant | no | no |

✅ = CI excludes 0. **6 of 8** slope/Δ CIs exclude zero, and all 4 slopes are negative and exclude zero.
The difference between schemes is not significant in both forms at either rate; only the relative form
at dr 0.05 excludes zero. At dr 0.10 on FMNIST, clustering costs the fault-aware network as much as the
unmitigated one (slope −18.5 vs −17.9).

Figure: `fig_fmnist.pdf`, (a) dr 0.05, (b) dr 0.10.

## E4 — Simulator controllability
Producer: `python -m benchmark.sim_controllability` (pre-registered rule in its docstring) → `sim_control.*`.
- **Grid.** `cluster_frac` ∈ {0, 0.2, …, 1.0} × hotspot sigma ∈ {1.0, 2.2, …, 7.0}, dr pinned at 0.10,
  other parameters at their default ranges, 100 maps per setting.

| sigma \ cluster_frac | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| 1.0 | 0.120 | 0.170 | 0.265 | 0.344 | 0.427 | 0.510 |
| 2.2 | 0.115 | 0.189 | 0.278 | 0.385 | 0.505 | 0.601 |
| 3.4 | 0.111 | 0.191 | 0.297 | 0.417 | 0.499 | 0.647 |
| 4.6 | 0.117 | 0.178 | 0.275 | 0.389 | 0.521 | 0.617 |
| 5.8 | 0.106 | 0.171 | 0.268 | 0.381 | 0.506 | 0.630 |
| 7.0 | 0.109 | 0.168 | 0.262 | 0.377 | 0.496 | 0.633 |

**(a) Defect rate.** Produced dr is 0.0996 at every setting; max |dr − 0.10| = **0.0004**, inside ±0.0012
and tighter than the generator. Produced I spans **0.106–0.646**. It does *not* cover 0.02–0.37: **the
lowest reachable mean I is 0.106.**

**(b) Settings within tolerance of each target**, out of 36:

| target I | within ±0.02 | within ±0.002 |
|---|---|---|
| 0.0 | 0 | 0 |
| 0.1 | 5 | 0 |
| 0.2 | 2 | 0 |
| 0.3 | 1 | 0 |
| 0.4 | 4 | 0 |

**1-D lookup test (pre-registered).** All six sigma rows are monotone in `cluster_frac`, but none spans all
five targets, because I = 0.0 is below every row's minimum. Under the rule, the lookup verification was not
run, and the outcome is reported as **target I = 0.0 unreachable at default settings**.

**Plain statement.** The simulator holds defect rate fixed, and its I is monotone in one parameter, so for
targets of roughly 0.11–0.65 a 1-D lookup is plausible (not verified here). At default line-defect and
coupling settings it cannot produce near-random maps (I < 0.106) at dr 0.10. Line defects (probability 0.35)
and hotspot-placed coupling pairs are placed regardless of `cluster_frac` (`data/generator.py:235-292`);
whether they cause the floor was not tested. ±0.002 was hit by no setting; at 100 maps per setting the
standard error of mean I is of that order, so that tolerance is at the measurement limit.

## E5 — pre-registration (written 5 Oct, before any E5 run started)
**Training.** `scripts/finetune_rram.py --data data_generated/rram_finetune_v2.pkl --epochs 40 --patience 10`,
all else default. New seeds 4 and 5.
- **(i) As specified.** Pretrained `--lr-body 1e-4` (seed_pre_4, _5) and scratch `--scratch`, body lr
  3e-5 (seed_scr_4, _5). Each recipe is identical to its existing arm, so n = 5 per arm.
- **(ii) Confound control (added; not in the brief).** Scratch `--scratch --lr-body 1e-4`, seeds 1–5
  (seed_scrlr_1.._5). This matches the pretrained arm's body learning rate.

**Evaluation.** All checkpoints, with the identical probe from `benchmark/aggregate_seeds.py`. 5 clustering
levels × **20 maps** per level, **fixed sampling seed** (torch seed 0 before each checkpoint's generation).

**Test.** Exact one-sided permutation over all C(10,5) = 252 splits, with the same directions as gate (b),
on the same 7 metrics. **Holm correction across the 7 metrics.** Every raw and corrected p is reported.
- Comparison (i) is pre vs scr. It is the brief's E5.
- Comparison (ii) is pre vs scrlr, with the same test.

Whichever result comes out is reported. Neither comparison replaces the other.

## E5 — results (5 Oct, run as pre-registered above)
All 9 fine-tunes ran on A40 GPUs 5–7 and stopped by the probe at epochs 19–34; each log confirms its
body learning rate. Evaluation: all checkpoints, 5 levels × 20 maps, torch seed 0, 252 splits, Holm over
7 metrics. Keys: `seeds_n5.*`, `seeds_lrmatched.*`. Reports: `sprint/E5_N5.md`, `sprint/E5_LRMATCHED.md`.

| metric | pretrained (n=5) | scratch, lr 3e-5 (n=5) | p | Holm p | scratch, lr 1e-4 (n=5) | p | Holm p |
|---|---|---|---|---|---|---|---|
| defect-rate error | 0.0027 ± 0.0019 | 0.0069 ± 0.0047 | 0.056 | 0.222 | 0.0029 ± 0.0019 | 0.429 | 1.000 |
| coupling adjacency | 0.9957 ± 0.0043 | 0.8435 ± 0.1014 | 0.004 | **0.028** | 0.9815 ± 0.0153 | 0.008 | **0.048** |
| clustering correlation | 0.9972 ± 0.0012 | 0.9914 ± 0.0025 | 0.004 | **0.028** | 0.9907 ± 0.0016 | 0.004 | **0.028** |
| clustering slope | 0.888 ± 0.020 | 0.836 ± 0.042 | 0.016 | 0.079 | 0.852 ± 0.016 | 0.008 | **0.048** |
| fault-type TV | 0.0517 ± 0.0108 | 0.0325 ± 0.0042 | 0.988 | 1.000 | 0.0331 ± 0.0050 | 0.988 | 1.000 |
| SA1:SA0 | 5.26 ± 1.28 | 4.34 ± 0.30 | 0.671 | 1.000 | 4.27 ± 0.31 | 0.579 | 1.000 |
| epochs to stop | 25.8 ± 8.6 | 33.0 ± 7.9 | 0.099 | 0.298 | 27.8 ± 3.4 | 0.333 | 1.000 |

- **(i) Brief's E5:** coupling adjacency and clustering correlation survive Holm (0.028 each). Defect-rate
  error, which reached p = 0.05 at n = 3, does not (raw 0.056).
- **(ii) Matched learning rate:** coupling adjacency, clustering correlation and clustering slope survive
  Holm (0.048, 0.028, 0.048). **The defect-rate-error advantage disappears** (0.0027 vs 0.0029). It was the
  learning-rate confound, not pretraining.
- Scratch is closer on fault-type TV in both comparisons. The pre-registered direction gives p = 0.988;
  two-sided p is 0.032, uncorrected and not pre-registered.
- One lr-3e-5 scratch seed (seed 4) has coupling adjacency 0.667, which drives that arm's large s.d.
- The convergence-speed claim stays dropped (±1 s.d. overlap in both comparisons).
