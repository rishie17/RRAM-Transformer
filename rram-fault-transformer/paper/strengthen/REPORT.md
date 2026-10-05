# Strengthen — report (5 Oct 2026)

## Deviations
1. **`iscas_draft_v5.tex` is not on disk.** The latest draft is `ISCAS_2027.pdf` (PDF only, compiled
   5 Oct 00:01). Lookups were answered against the code; the draft was used only to locate its placeholders.
2. **`CLAUDECODE_REMOTE_RUN.md` does not exist.** The A40 was used for exactly one read-only command:
   reading `~/memrooster/logs/seed_scr_2.log` (project directory) for its learning rate. It is logged in
   `sprint/REMOTE_COMMAND_LOG.txt`. All compute was local.
3. **E1 was run inside the E2 and dr 0.05 re-runs, not as separate runs.** The iid bank was added as an
   extra condition *after* the 9-level sweep in the same per-repeat RNG. This keeps the sweep's draws
   unchanged and pairs iid with generator I = 0 by repeat. As a side effect, the dr 0.05 sweep was re-run
   too (`pilot_e1_dr0.05.*`).
4. **`benchmark/pilot.py` was modified** (`--tag`, `--extra`) so that runs at other rates and datasets
   cannot overwrite the dr 0.05 `pilot.*` keys, the shared report or the raw arrays. The default
   (untagged) path is unchanged. It also refuses to overwrite an existing raw `.npz`.
5. **The pre-edit `pilot.py` has no git copy.** It, `independence.py`, `bank_forensics.py` and
   `tiling_check.py` were never committed, although they produced the paper's main numbers. All are
   committed now.
6. **E4: the brief named no grid parameters ("say 6×6").** I fixed `cluster_frac` × sigma and the 1-D
   lookup rule in the script docstring before running. The rule's precondition failed, so the lookup
   verification did not run (see RESULTS E4).
7. **A4 measured on the unmitigated network only.** The fault-aware network cannot be re-created
   bit-for-bit (see below).
8. **A10: `tests/test_harness.py` now writes `harness.tests_passed`.** No producing script existed
   before. Running it trains two small MNIST fixtures, as before.
9. **E5 extended beyond the brief:** a learning-rate-matched scratch arm (5 seeds) was added, because A5 found the arms used different body learning rates. It was pre-registered in RESULTS.md before any run. E5 itself ran exactly as specified. Training and evaluation ran on A40 GPUs 5–7 (GPUs 0–4 untouched; 4 was in use by another user). Every remote command is logged.
10. **The paper was rebuilt as LaTeX** (`paper/iscas2027/main.tex`) from `ISCAS_2027.pdf`, because no .tex source was on disk. Fig. 1 was redrawn in TikZ. The brief said no prose; you then asked for the publication.

## NUMBERS.json: before vs after (byte-compared)
- **Changed (1 key):** `harness.tests_passed`. It was {value true, n_checks 11, 25 Sep, hand-seeded}; it
  is now {value true, n_checks 13, n_failed 0, producer `tests/test_harness.py`}.
- **Added (38 keys):** `pilot_e1_dr0.05.*` (8), `pilot_dr0.1_rerun.*` (8), `pilot_fmnist_dr0.05.*` (8),
  `pilot_fmnist_dr0.1.*` (8), `effective_faults.pilot_banks`, and `sim_control.*` (5).
- **Removed:** none. The dr 0.05 `pilot.*` keys are untouched.

## Results that weaken or change claims
1. **Fault-aware training is not bit-reproducible on GPU.** The unmitigated arm reproduces exactly; the
   fault-aware arm does not (up to 4.24 points per repeat, clean accuracy 97.29 vs 97.31 %). The dr 0.10
   fault-aware Δ is −2.11 [−3.77, −0.37] in the re-run vs −2.63 [−4.05, −1.16] recorded. No conclusion
   changes, but fault-aware numbers carry training variability the CIs do not include.
2. **E1:** generator I ≈ 0 is equivalent to uniform injection in 3 of 4 cells. **At dr 0.10 fault-aware,
   uniform faults hurt 1.72 [+0.35, +3.16] points less.** The iid banks also hold 1.4–5.8 % fewer faults
   than generator I = 0.
3. **E3 (FMNIST):** clustering lowers accuracy on a second dataset; all 4 slopes exclude zero. 2 of 4
   paired Δ do not exclude zero (fault-aware at dr 0.05, unmitigated at dr 0.10). The difference between
   schemes is not significant.
4. **E4:** the simulator holds defect rate *better* than the generator (0.0004 vs 0.0012), and its I is
   monotone in `cluster_frac` at every sigma. **It cannot produce I below 0.106 at dr 0.10 with default
   settings**, so it fails the brief's 0.02–0.37 span at the low end only. A 1-D lookup for I ≈ 0.11–0.65
   is plausible but unverified. Per the brief: within that range, the generator's case should narrow to
   near-random maps, typed/coupled faults and the learned prior.
5. **A4:** in the main setting **98.2–98.3 % of injected faults change a stored weight**. The draft's
   "[effective fraction in this setting]" placeholder is about 0.98, not the 0.44 of the Yadav-replication
   setup. Only SA0 is ever inert (~50 %).
6. **A5: the pretrained and scratch arms used different body learning rates** (1e-4 vs 3e-5, all six
   seeds; logs). The gate (b) comparison is confounded with that. Also, "FiLM output projection
   zero-initialised" holds at model construction only; in the pretrained fine-tune it is copied from the
   wafer model.
7. **A2: SA1 and SA3 are identical in the harness** (both → G_max), and "nearest wrong level" is
   implemented as "one level down".
8. **A3 wording:** retention is a ratio of endpoint spans. It is 98.3–98.5 % after tiling and 96.3–97.8 %
   after the pair; the draft's single "96–98.5 %" merges the two.
9. **A9:** Chen et al. 2015 (Trans. Comput.) is not on disk. The repo's record and the draft both cite
   Chen et al. DATE 2017.

## E5 outcome
Pretraining improves spatial conditioning fidelity after Holm correction at n = 5: coupling adjacency and
clustering correlation against both scratch arms, and clustering slope against the matched arm. The
defect-rate-error advantage reported at n = 3 was the learning-rate confound and is gone. Table I and
§V-D of the paper are written from this.

## Produced
| file | content |
|---|---|
| `LOOKUPS.md` | A1–A10 with sources |
| `RESULTS.md` | E1–E4 tables, reproducibility finding, E5 status |
| `fig_main.pdf` / `.png` | (a) MNIST dr 0.05 (original arrays), (b) MNIST dr 0.10 (re-run); 3.5 × 2.0 in, TrueType, vector |
| `fig_fmnist.pdf` / `.png` | (a) FMNIST dr 0.05, (b) FMNIST dr 0.10; same style |

No `table_*.tex` was updated: no table's inputs changed.

**New scripts:**
- `benchmark/effective_faults.py` (A4)
- `benchmark/sim_controllability.py` (E4)
- `paper/figures/make_overleaf.py --strengthen` (figures)
- edits to `benchmark/pilot.py` and `tests/test_harness.py`

**Raw data:** `benchmark/pilot_raw_{e1_dr0.05, dr0.1_rerun, fmnist_dr0.05, fmnist_dr0.1}.npz`.
**Reports:** `sprint/PILOT_REPORT_{…}.md`.
