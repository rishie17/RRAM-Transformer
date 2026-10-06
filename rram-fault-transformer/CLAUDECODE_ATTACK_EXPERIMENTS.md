# Claude Code: experiments the reviewers asked for (Tue 6 → Thu 8 Oct)

Repo: `~/projects/memrooster/rram-fault-transformer/`. Paper freeze Sat 10 Oct; submission 13 Oct.
**Hard stop: Thu 8 Oct 23:59 IST.** At the stop, report whatever exists and stop.

## Why these experiments
Two adversarial reviews of the draft (with your E1–E5 results included) scored it Weak Reject. Both said
the same four gaps would move them to Weak Accept:
1. The CIs come from one bank per clustering level and one network per arm. Repeats reuse at least 70% of
   the same maps, and residuals from the linear fit are correlated between the two arms across levels.
2. "Identical fault count" is not shown. Fault-type mix and line content may change with I.
3. The fault-aware (FA) network is a single, non-reproducible draw. It is trained only on iid faults, so a
   residual cost on clustered faults is the expected train/test shift.
4. Nothing shows the generator is *needed*. The experiments below do not change that, but X4 gives it a use.

## Rules (absolute, same as before)
- **Pre-registered.** Fix every analysis in a script docstring and in `paper/attack/PREREG.md` *before*
  running it. No re-runs for a better number, no new endpoints, no changing a test after seeing data. If a
  result weakens a claim, the claim weakens.
- Every number goes into `paper/NUMBERS.json` through its producing script, under new keys only. Never
  overwrite an existing key or raw `.npz`. Byte-compare NUMBERS.json before and after.
- **Do not change the harness semantics** (`benchmark/inject.py`). SA3 ≡ SA1 and the one-level-down rule
  stay as they are; the paper describes them.
- **Do not touch Overleaf.** Do not write paper prose. **Never create or edit any file named `main.tex`**
  for Overleaf. Overleaf's `main.tex` belongs to someone else.
- Prefer local. If you use the A40: touch nothing outside this project's own directory, read nothing else
  on that server, run `nvidia-smi` first and use only idle GPUs, and log every command in
  `sprint/REMOTE_COMMAND_LOG.txt`.
- Deviations go first in every report. Never print PASS/MATCH without the numbers.

## Part 0. Analysis only, no GPU (do first, about 1 hour) → `paper/attack/ANALYSIS.md`
- **A11. Bank composition.** For every bank (`gen_dr{0.05,0.1}_cl*`, `iid_*`), per level, over all 500
  maps report:
  - produced defect rate (mean, s.d.);
  - share of each fault class;
  - share of cells in whole-line defects;
  - Moran's I (mean, s.d.);
  - per-column and per-row fault-count index of dispersion (variance / mean of faults per column, and per
    row), as mean and s.d.
- **A12. Training support.** Joint histogram of (defect rate, Moran's I) over the fine-tuning set
  `data_generated/rram_finetune_v2.pkl`. Report the number of maps with dr in [0.09, 0.11] and I < 0.106,
  and with dr in [0.04, 0.06] and I < 0.05.
- **A13. Level-as-unit trend tests on existing data.** For MNIST dr 0.05 (original arrays), MNIST dr 0.10
  (re-run), FMNIST 0.05 and FMNIST 0.10, both schemes:
  - OLS of the 9 per-level mean accuracies on produced I, giving the slope **per 0.1 of I** with a t(7)
    95% CI;
  - Pearson r of the two arms' fit residuals across the 9 levels.
- **A14. Exploratory, label it so.** Across the 9 levels × 2 rates, regress per-level mean accuracy loss
  on (a) produced I alone and (b) produced I plus mean per-column dispersion. Report R² for both.
- **A15. Throughput.** Maps per second for the bank model on the RTX 3050 (and on one A40 GPU if used),
  at batch sizes 1, 32 and 128.
- **A16. Leakage check.** Confirm whether the FA networks' training bank (`iid_dr*`) is the same bank used
  as the E1 test condition. Say so plainly.

## Part 1. Experiments, in priority order → `paper/attack/RESULTS.md`, updated as you go

### X1. Permutation control (FIRST, about 1 hour)
**Why.** It isolates *arrangement* at exactly equal fault count and identical fault-type composition.
It replaces E1 as the "scattered" anchor.

**Design.**
- For every map m in every generator bank, build perm(m): the same multiset of fault classes placed at
  positions drawn uniformly without replacement (seed = 7 + map index).
- Coupling cells are kept as an adjacent pair placed at a uniformly random adjacent location; whole-line
  cells are scattered as single cells. Record how many cells this affects.
- Verify, and report:
  - identical per-class counts;
  - perm(m) Moran's I ≈ 0;
  - the per-column dispersion of perm(m).

**Run.** The pilot protocol: same 12 repeats, seeds 1000 + r, both schemes, MNIST, dr 0.05 and 0.10.
- Add, for each of the 9 levels, a perm condition paired with the original by repeat **and by tile
  slot**: the same map index goes to the same tile, original vs its permutation.
- Run inside one process, so both conditions share one FA network instance.

**Primary endpoint.** Δ_perm = acc(orig, requested 0.40) − acc(perm of those same maps), with a paired
95% CI, per scheme per rate.
- Secondary: slope of [acc(orig_c) − acc(perm_c)] against produced I across the 9 levels.

**Pre-registered reading.**
- CI excludes 0 (negative): arrangement alone costs accuracy at identical count and composition.
- CI includes 0: report it. The headline effect may then be count or composition, and the paper will
  say so.

### X2. Network replication with deterministic FA training (about 3–6 h)
**Network seeds.** Seeds 0–4 for the clean network. For FA training, make it deterministic:
- `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, a seeded injection RNG;
- or run on CPU if that fails (the MLP is small).
- **Verify determinism:** train one FA network twice and report max |Δ weights|.

**Run.** For each network seed: the 9-level sweep plus the X1 perm conditions at dr 0.05. Do dr 0.10 too
if time allows. Same banks, same repeat seeds.

**Analysis.** Hierarchical bootstrap: resample networks (5), then repeats within each network (12),
10,000 resamples. Report:
- the Δ(0.40 − 0.00) endpoint and Δ_perm(0.40), each with CI;
- the slope per 0.1 I, with CI;
- the between-network s.d. of each.

### X3. Bank replication at the endpoints (generation-limited)
- Generate 2 extra independent banks at requested I ∈ {0.00, 0.40}, dr 0.05.
  - One from the bank model with a new sampling seed.
  - One from a different pretrained seed (`seed_pre_2`).
- **Size rule, fixed now.** Use 500 maps if A15 says one bank takes ≤ 1 h; otherwise 200 maps, and with
  200 maps let repeats reuse maps across tiles.
- Run the endpoint conditions (and their perms) for networks 0–4.
- **Analysis.** Two-level bootstrap over banks (3) × networks (5) for Δ(0.40 − 0.00), with CI. Report the
  bank-to-bank s.d.

### X4. Clustered fault-aware training (about 2–4 h plus generation)
**Why.** This tests whether training on the generator's clustered maps removes the residual clustering
cost. It is the one experiment that gives the generator a use beyond producing test data.

**Training maps must be disjoint from the test banks.** Generate a training pool at dr 0.05:
- 200 maps at each of 5 requested levels {0.0, 0.1, 0.2, 0.3, 0.4};
- with a new sampling seed;
- from the bank model.

**Training.** "FA-clustered" uses exactly the FA recipe (clean start, 4 epochs, fresh maps for every
mini-batch, both layers, both arrays) with maps drawn uniformly from that pool instead of `iid_dr0.05`.
- Use network seeds 0–4 and deterministic training.

**Test.** The standard 9-level sweep plus perm at dr 0.05.

**Primary endpoint.** The difference in slope (per 0.1 I) between FA-clustered and FA-iid, paired by
network seed, with a hierarchical bootstrap CI.
- Secondary: Δ(0.40 − 0.00) for each, and clean accuracy for each.

**Pre-registered reading.**
- FA-clustered slope less negative with CI excluding 0: training on generated clustered maps reduces
  clustering sensitivity.
- Otherwise: report it.

### X5. (Only if X1–X4 are done by Thu 18:00) Simulator overlay
- Simulator banks via E4's settings, 500 maps each, dr 0.05, targets I ≈ {0.15, 0.25, 0.35}. Choose the
  setting by the E4 table lookup and report produced I.
- Run them through the same protocol on network seed 0.
- Report accuracy at matched produced I against the generator's curve, with CIs.

### Not doing
CNN, new datasets, harness changes, re-running E5.

## Deliver
Put `paper/attack/` containing `PREREG.md`, `ANALYSIS.md`, `RESULTS.md` and `REPORT.md` (deviations first;
then, per experiment, one line: what changes in the paper's claims), plus new figures (PDF, TrueType,
3.5 in wide, with 200-dpi PNG previews).

Copy them to the Windows Desktop:
```bash
D="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")/Desktop/memrooster_paper2/attack"
mkdir -p "$D" && cp -r paper/attack/* "$D"/ && ls -la "$D"
```
Commit scripts and outputs.

## A40 cleanup (after everything above)
Only if every remote artefact has a checksum-verified local copy:
- List, in the log, exactly the files this project created under its own directory on the A40.
- Delete only those, and log each command.
- Touch nothing else on that server.
