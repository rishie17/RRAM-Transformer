# Reviewer-attack experiments: report (6 Oct 2026)

## Deviations
1. **`main.tex` rule, prior breach.** Before this brief existed, the previous session created
   `paper/iscas2027/main.tex` (a LaTeX rebuild of the draft, inside this repo; it was never uploaded to
   Overleaf). It was not opened or edited during this brief. Delete it or keep it as you see fit.
2. **A15 on the RTX 3050 is incomplete.** Batch 32 did not raise an OOM; it spilled into WSL shared memory
   and had not finished 32 maps after ~25 min, so I stopped it. Batch 128 was not attempted. Batch 1
   measured 0.095 maps/s.
3. **The A15 result lives in a separate key.** `attack.a15_throughput` was written from the
   throughput JSONs by a one-off `put()` rather than by `attack_banks.py` itself, because the 3050 run was
   stopped by hand. Its producer is noted in the key.
4. **X1 is the seed-0 subset of X2.** It was not a separate run. This is as pre-registered, and the same
   process produced both.
5. **Repeats in X3 are paired by repeat index, not by tile slot, with X2.** The X3 replication banks are
   different maps, so slot pairing applies only between orig and perm within a bank.
6. **X5 under-shot its I targets at dr 0.05** (0.069 / 0.178 / 0.291 for 0.15 / 0.25 / 0.35), because the
   E4 lookup table was measured at dr 0.10. This was anticipated in the pre-registration, and the
   comparison is at the produced I.
7. **The stats script's interim runs printed only.** Keys were written once by the final `--write` run,
   so no key was ever overwritten. Two figure-layout iterations (legend placement) were made; no number
   changed.
8. **The A40 was used for generation only** (A15, X3 banks, X4 pool) on idle GPUs 4–6. Every command is
   logged in `sprint/REMOTE_COMMAND_LOG.txt`. All training and evaluation ran locally, because determinism
   holds only on fixed hardware.

**NUMBERS.json:** 12 keys added (`attack.a11`…`a15`, `attack.x1_perm_banks`, `attack.x1`…`x5`); 0 changed;
0 removed (byte-compared against the pre-brief snapshot). No raw `.npz` was overwritten. `inject.py` is
untouched.

## What changes in the paper's claims (one line per item)
- **A11:** "Identical fault count" now has numbers behind it. Clustered banks hold 0.7–1.9 % *fewer*
  faults, the type mix is stable to ≤1.7 points, and line defects are ≤0.2 %. The residual count
  difference works against the effect.
- **A12:** The generator's training data contains near-random maps (88 at dr ≈ 0.10 with I < 0.106), so
  the low-I banks are not extrapolation.
- **A13:** With levels as units, MNIST dr 0.10 is no longer significant for either scheme. The arms'
  residuals correlate (r 0.40–0.81). The paper should rely on X2/X3, not on the per-repeat CIs.
- **A16:** E1's fault-aware comparison was on the network's own training bank. Say so, or drop E1 in
  favour of X1/X2.
- **X1/X2: the central claim is now arrangement at identical count and composition.** Δ_perm excludes 0
  in all four scheme–rate cells over 5 networks: −2.78, −1.32, −4.82, −3.47 points.
- **X2:** the slope per 0.1 I excludes 0 in 3 of 4 cells (not unmitigated at dr 0.10). The unmitigated
  dr 0.05 endpoint shrinks from the single-network −4.78 to −2.20 [−4.55, +0.10]. **Drop "4.78" as the
  headline.**
- **X3:** the effect replicates in sign across three independently generated banks, including one from
  another pretrained seed. Magnitude varies a lot between banks (unmitigated bank s.d. 5.1).
  - Unmitigated: −5.29 [−10.61, −1.69].
  - Fault-aware: −2.31 [−3.11, −1.54].
- **X4: the generator now has a use.** Fault-aware training on generated clustered maps removes the
  clustering cost, at −0.07 points of clean accuracy.
  - Slope difference +0.61 [+0.48, +0.77].
  - Slope with clustered training: +0.04 [−0.12, +0.19].
- **X5:** at matched Moran's I, a parametric simulator's maps cost 1.3–7.6 points *less* than the
  generator's. Moran's I alone does not fix the accuracy cost. This is evidence that the fault model
  matters beyond the statistic, but count (−4 %) and morphology confounds are not separated.

## Produced
| file | content |
|---|---|
| `PREREG.md` | analyses fixed before any run (commit 747217b) |
| `ANALYSIS.md` | A11–A16 |
| `RESULTS.md` | determinism, X1–X5 |
| `fig_attack.pdf` / `.png` | 3.5 × 2.3 in, TrueType, vector. (a) X2 orig vs permuted; (b) X4 FA i.i.d. vs FA clustered |

**Scripts:**
- `benchmark/attack.py` (experiments)
- `benchmark/attack_banks.py` (generation, A15, X5 banks)
- `benchmark/attack_analysis.py` (Part 0)
- `benchmark/attack_stats.py` (X statistics and figure)

**Data:**
- `benchmark/attack_raw/*.npz` (26 runs plus the determinism check)
- `benchmark/attack_banks/*.npy` (generated and permuted banks; A40 outputs md5-verified locally)

## A40 cleanup: not done
- **Every remote artefact is verified locally.** All 209 files under `~/memrooster` on the A40 (excluding
  `.venv` and `__pycache__`) have checksum-verified local copies: 165 are identical to repo files and 44
  were copied to `archive/a40/`.
- **The deletion list is recorded** in `sprint/A40_CLEANUP_MANIFEST.txt`.
- **Deleting the directory was blocked** by this session's permission policy (interference with workloads
  on a shared server). It is left for you to run or approve. The command would be `rm -rf ~/memrooster` on
  that host. It is about 8 GB, including the venv.
