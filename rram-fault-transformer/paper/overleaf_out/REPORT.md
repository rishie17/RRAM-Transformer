# Paper assets — report, 4 Oct 2026

## Deviations
1. **`fig_main.pdf` is one panel (dr = 0.05), not two.** The dr = 0.10 per-repeat arrays were overwritten,
   and its per-condition CIs were never recorded; only mean ± s.d. survive, as text. Per the brief, panel (b)
   is skipped rather than approximated. Because there is one panel, it has no "(a)" label.
2. **The harness test file is not a pytest module.** `pytest --collect-only` collects **0 tests**. I ran it
   as a script once (`python tests/test_harness.py`): **13 checks, 13 PASS, 0 FAIL**. Running it trains two
   small MNIST fixture networks (4 and 6 epochs) in memory. That is training, but it is what "run them once"
   requires. Nothing it produces was saved or used.
3. **fig_main CIs were computed by this task.** The per-condition 95 % CIs are not stored anywhere. I
   computed them from the on-disk repeats with the pilot's own bootstrap (`benchmark.pilot.bootstrap_paired`,
   2,000 resamples, seed 0), as the brief asks. There was no new sampling or evaluation.
4. **fig_examples shows 3 of the 9 sweep levels** (requested I 0.00, 0.20, 0.40) to fit one column.
5. **fig_calibration uses different models from fig_examples / fig_main.** The 0.972 / 0.879 slopes come from
   the three `seed_pre_*` checkpoints (`benchmark/independence.py`). The pilot banks come from
   `ft_lrbody_1e4`. The figure uses the data that produced the slopes, as instructed.
6. Text font is STIXGeneral, a Times-like serif that matches the STIX math font. All three PDFs are pure
   vector (no embedded raster), exactly 3.5 in wide, and 1.75–2.1 in tall.

Not deviations, confirmed: no connection to the remote; no sampling from any model; `paper/NUMBERS.json`
byte-identical before and after (checked with `cmp` after each run); `fig_seeds.png` / `fig_pilot.png` not touched.

## MISMATCHES (details in FILL.md §A)
1. **"I = 0.40 → ~0.35" is wrong.** On disk it is 0.380 ± 0.021 (3 seeds), 0.3748 (bank dr 0.10) and
   0.3676 (bank dr 0.05). "~0.35" matches the *range swept* (0.342–0.354), not the endpoint.
2. **Harness test count:** NUMBERS.json says 11 checks; the current script has 13, all passing.
3. **SA1:SA0 contradiction is real** (see below).

Numbers that match their text source but have **no NUMBERS.json key**: pre-fix slope 0.263; all dr = 0.10 pilot
numbers (−5.74, −2.63, −3.11 and CIs); predicted effective fraction 0.441. All other checked numbers MATCH NUMBERS.json.

## SA1:SA0 ratio — answer
- **Fine-tuning data uses 5.14 : 1** (`config.py:51-56`: SA1 weight 0.745 / SA0 0.145; `SA1_SA0_TARGET_RATIO = 9.0/1.75`).
- **The 0.441 predicted / 0.446-measured effective fraction uses 8 : 2 = 4 : 1**
  (`benchmark/phase_b_close.py:90` `uniform_plane(..., 0.8, ...)`, `:127` `rng.random(k) < 0.8 → SA1`).
  These are uniform stuck-at faults in the Yadav-replication setup, not generator maps.
- **They differ.** The draft cannot say the 0.441 calculation used the 9 % / 1.75 % split.
- Also on disk, not reconciled: config's 9.0/1.75 = 5.14 vs the cited Chen 9.04/1.75 = 5.17. Four different
  "produced" generator ratios appear on disk (5.08, 5.85, 6.05, 5.78 ± 2.49); see FILL.md §1.4.

## Fill values (details and sources in FILL.md §C)
| item | value |
|---|---|
| vocabulary size | **10** classes (none + 9 fault types) |
| harness unit tests | **13** checks, 13 pass |
| dr invariance at 0.10 | max \|dr − 0.10\| = **0.00116**; produced I **0.0218–0.3748** over 9 conditions |
| repeats per condition | **12** confirmed |
| bank size | **500** maps per condition, all 22 banks |

## Produced (`paper/overleaf_out/`)
| file | content |
|---|---|
| `fig_examples.pdf` / `.png` | 3 example maps (dr 0.10; I 0.020 / 0.187 / 0.374), median-I selection rule, 10-class legend |
| `fig_calibration.pdf` / `.png` | (a) defect rate, (b) Moran's I; requested vs produced, mean ± s.d. over 3 seeds, y = x, slope |
| `fig_main.pdf` / `.png` | dr 0.05 only: accuracy vs produced I, 12 faint repeats + mean ± 95 % bootstrap CI, two schemes |
| `table_seeds.tex` | bare `tabular`, `\hline`, 7 metrics, n = 3/3, exact one-sided p |
| `FILL.md` | verification table (mismatches first) + fill values |
| `CAPTION_FACTS.md` | per-asset facts: marks, n, CI method, sources, selection rule, exclusions |
| `REPORT.md` | this file |

Generator script: `paper/figures/make_overleaf.py` (`python -m paper.figures.make_overleaf`). It only reads NUMBERS.json.

## Skipped
- **fig_main panel (b), dr = 0.10:** per-condition CIs and per-repeat data are not on disk.
