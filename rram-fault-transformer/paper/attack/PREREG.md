# Pre-registration: reviewer-attack experiments

Written Tue 6 Oct 2026, **before any analysis or experiment below was run**. Each producing script repeats its
own section in its docstring. Committed before the first run. Nothing here is changed after data is seen.
Every result goes into new `attack.*` keys in `paper/NUMBERS.json`; no existing key or `.npz` is overwritten.

## Common definitions
- **Banks.** `benchmark/banks/banks.pkl`, 500 maps per condition. Levels are requested clustering
  {0.00, 0.05, …, 0.40}; the produced I per level is the pilot's (mean I over the bank's first 100 maps).
- **Protocol.** `benchmark/pilot.py`'s:
  - MLP 784–200–10; clean network 8 epochs; FA network 4 epochs of noisy-forward training.
  - 12 repeats; repeat r uses `default_rng(1000 + r)`, drawing one bank permutation per sweep level in level
    order.
  - Differential pair; `inject.py` unchanged.
- **Network seed s.** Clean training uses `torch.manual_seed(s)`; FA training uses `torch.manual_seed(s)` and
  its injection RNG `default_rng(s)`. s = 0 is the pilot's network.
- **Deterministic mode** (X1–X4):
  - `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, on CUDA.
  - Verified by training the seed-0 FA network in two separate processes and reporting max |Δweight|.
  - If that is not 0, all FA training moves to CPU, and the check is repeated there.
- **Slopes** are per 0.1 of produced Moran's I.
- **CIs** are 95 % percentile bootstraps unless stated.

## Permutation map perm(m)
For map m at index i in its bank, with `rng = default_rng(7 + i)`:
1. **Count classes.** The multiset of non-"none" classes is recorded.
2. **Coupling.** The n_c coupling cells are re-placed first as ⌊n_c / 2⌋ pairs. Each pair goes to a uniformly
   chosen rook-adjacent pair of cells that are both free. If n_c is odd, the leftover coupling cell goes to a
   uniform free cell.
3. **Everything else.** All other fault cells, including cells of whole-line defects, go to uniformly random
   free cells without replacement, in random order.
4. **Line defect definition.** A row or column all 32 of whose cells are faulty with the same class.

**Reported for every bank:**
- per-class counts identical to m (asserted for every map);
- number of line cells and coupling cells affected;
- perm Moran's I (mean, s.d.);
- per-column dispersion (mean, s.d.).

## Part 0 (no GPU, except A15)
- **A11.** For every `gen_dr{0.05,0.1}_cl*` and `iid_dr*` bank, over all 500 maps:
  - defect rate (mean, s.d.);
  - class shares over all faulty cells;
  - share of faulty cells in line defects;
  - Moran's I (mean, s.d.);
  - per-column and per-row index of dispersion (variance / mean of the 32 per-column, or per-row, fault
    counts; maps with zero faults excluded), mean and s.d.
- **A12.** Joint histogram of (cond defect_rate, cond Moran's I) over `rram_finetune_v2.pkl`, train and val
  splits, reported separately and pooled.
  - Counts of maps with dr ∈ [0.09, 0.11] and I < 0.106.
  - Counts of maps with dr ∈ [0.04, 0.06] and I < 0.05.
- **A13.** For MNIST dr 0.05 (`pilot_raw.npz`), MNIST dr 0.10 (`pilot_raw_dr0.1_rerun.npz`), FMNIST 0.05 and
  FMNIST 0.10, for each scheme:
  - OLS of the 9 per-level means on produced I, giving the slope per 0.1 I with a t(7) 95 % CI;
  - Pearson r between the two schemes' 9 OLS residuals.
- **A14 (exploratory).** MNIST dr 0.05 (original) and dr 0.10 (re-run), 18 level points per scheme. The
  outcome is loss = (that network's clean accuracy) − (per-level mean accuracy). Fit OLS of loss on
  (a) produced I and (b) produced I + the A11 mean per-column dispersion of that bank, and report R² for each.
- **A15.** Maps per second for the bank model (`ft_lrbody_1e4`) at batch 1, 32 and 128.
  - One timed `sample()` call each: 4 maps at batch 1, otherwise `batch` maps. OOM is reported as OOM.
  - Run on the RTX 3050 and on one idle A40 GPU.
- **A16.** Whether the FA training bank equals the E1 test bank, read from code.

## X1. Permutation control
- **Design.** Network seed 0; dr 0.05 and dr 0.10; MNIST.
  - Conditions: the 9 original levels, then the 9 perm levels.
  - In repeat r, the 9 permutations are drawn first, in level order, exactly as in the pilot. perm_c uses
    **the same permutation** as level c, so map index k lands in the same tile slot in both.
  - Both conditions are evaluated with one FA network instance in one process.
- **Primary.** Δ_perm = acc(orig_0.40) − acc(perm_0.40), per repeat, mean with a paired CI
  (`bootstrap_paired`, 2,000 resamples, seed 0), per scheme per rate.
- **Secondary.** Slope (per 0.1 I) of the per-level mean of [acc(orig_c) − acc(perm_c)] on produced I, with
  a CI from `bootstrap_slope` (repeats resampled).
- **Reading.**
  - Primary CI entirely below 0: arrangement alone costs accuracy at identical count and composition.
  - CI includes 0: reported as such. The headline effect may then be count or composition.
- X1 is the seed-0 subset of X2's runs. It is reported first and separately.

## X2. Network replication
- **Design.** Network seeds 0–4, dr 0.05: sweep + perm, deterministic FA.
  - dr 0.10 for seeds 0–4 only if X1–X4 at dr 0.05 are complete before Thu 8 Oct 18:00 IST.
- **Hierarchical bootstrap.** 10,000 resamples, seed 0. Resample the 5 networks with replacement, then
  12 repeats with replacement within each drawn network. Statistics are computed on the pooled (network,
  repeat) rows.
  - **(a)** Δ(0.40 − 0.00).
  - **(b)** Δ_perm(0.40).
  - **(c)** OLS slope per 0.1 I of the per-level pooled means on produced I.
  - The point estimate uses all data, and the CI is percentile. Between-network s.d. is the s.d. (ddof 1)
    of the 5 per-network estimates. Both schemes.

## X3. Bank replication at the endpoints
- **Banks.** Requested I ∈ {0.00, 0.40}, dr 0.05, conditioning `[dr, cl, 0.23, 0.15, 0.0, 0.34, 0.19]` (as
  in `banks.py`).
  - B1: the bank model `ft_lrbody_1e4`, `torch.manual_seed(101)`.
  - B2: `seed_pre_2`, `torch.manual_seed(202)`.
- **Size rule.** 500 maps per condition if A15's best A40 rate makes one 500-map bank ≤ 1 h. Otherwise 200
  maps, with repeats reusing maps across tiles (the modulo in `draw_plane`).
- **Run.** Network seeds 0–4. Per repeat r, `default_rng(1000 + r)` draws the 0.00 permutation and then the
  0.40 permutation. Conditions: orig 0.00, orig 0.40, perm 0.00, perm 0.40.
- **Analysis.** Δ(0.40 − 0.00) per (bank, network) is the mean over 12 repeats. The original bank comes from
  X2.
  - Two-level bootstrap, 10,000 resamples, seed 0: resample the 3 banks, then the 5 networks within each.
  - The statistic is the mean over drawn (bank, network). Percentile CI.
  - Bank-to-bank s.d. is the s.d. across the 3 banks of the network-mean Δ. Both schemes.
  - Δ_perm(0.40) per bank is also reported.

## X4. Clustered fault-aware training
- **Pool.** The bank model, `torch.manual_seed(303)`, dr 0.05, requested I ∈ {0.0, 0.1, 0.2, 0.3, 0.4} ×
  200 maps = 1,000 maps. It is generated separately from every test bank.
- **FA-clustered.** The identical FA recipe, with maps drawn uniformly from the pool instead of
  `iid_dr0.05`. Network seeds 0–4, deterministic.
- **Test.** The 9-level sweep + perm at dr 0.05 on the original banks.
- **Primary.** Per network, slope_FA-clustered − slope_FA-iid (per 0.1 I; FA-iid from X2), paired by network
  and by repeat.
  - Hierarchical bootstrap as in X2, resampling network seeds and repeats jointly for both arms.
- **Reading.** Difference > 0 with CI excluding 0: training on generated clustered maps reduces clustering
  sensitivity. Otherwise, reported as is.
- **Secondary.** Δ(0.40 − 0.00) for each arm (hierarchical CI); clean accuracy of each (mean ± s.d. over
  seeds).
- **Consistency check.** The unmitigated arm in X4 runs must equal X2's for the same seed (same network,
  same draws). Reported.

## X5. Simulator overlay (only if X1–X4 are done by Thu 8 Oct 18:00 IST)
- **Banks.** Simulator banks at dr 0.05, 500 maps each, for targets I ∈ {0.15, 0.25, 0.35}.
  - Settings: sigma 3.4 row of the E4 table, cluster_frac by linear interpolation on that row.
  - E4 was at dr 0.10, so the produced I at dr 0.05 is measured and reported.
- **Run.** Network seed 0, deterministic.
- **Comparison.** Per simulator bank, accuracy (mean, CI over repeats) against the generator's accuracy at
  the same produced I. The generator value is linearly interpolated between adjacent levels' means, with its
  CI from the same interpolation over repeat bootstraps. Both schemes.
