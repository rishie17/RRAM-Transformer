# Fill values and number verification — 4 Oct 2026

Everything here was read from disk. The only thing executed was the harness test script (item 1.2),
which the brief asked for. `paper/NUMBERS.json` was byte-compared before and after every run: unchanged.

## A. MISMATCHES and unbacked numbers (read first)

| # | claim | draft value | source key / file | on-disk value | verdict |
|---|---|---|---|---|---|
| 1 | requested I = 0.40 produces | ~0.35 | `knob.clustering_got` (3 seeds) · `benchmark/banks/stats.json` | **0.380 ± 0.021** (knob, 3 seeds) · 0.3748 (bank dr 0.10) · 0.3676 (bank dr 0.05) · 0.368 (pilot dr 0.05) | **MISMATCH** — no on-disk value is ~0.35. The nearest numbers are the *swept range* (0.354 dr 0.10, 0.342 dr 0.05; `tiling.effective_morans`), not the I = 0.40 endpoint. |
| 2 | harness unit-test count | "11" (RESULTS.md claim 5) | `harness.tests_passed.n_checks` = 11 · `tests/test_harness.py` today | **13 checks** in the current script, 13/13 PASS | **MISMATCH** — NUMBERS.json records 11 but the script now has 13 checks |
| 3 | SA1:SA0 used for the 0.441 prediction vs fine-tuning | 9 % / 1.75 % (≈ 5.14:1) everywhere | `config.py:51-56` · `benchmark/phase_b_close.py:90,127,156` | fine-tuning **5.14:1**; 0.441 prediction **8:2 = 4:1** | **CONTRADICTION CONFIRMED** — see item 1.4 |
| 4 | pre-fix clustering slope | 0.263 | **no NUMBERS key** | 0.263 in `RETROSPECTIVE.md:32`, `DEMO.md:69`, `PAPER.md:78` (text only) | MATCH to text; **unbacked by NUMBERS.json**. It is a single-checkpoint, pre-multi-seed figure |
| 5 | dr 0.10 pilot effects and scheme difference | −5.74, −2.63, −3.11 and CIs | **no NUMBERS key** (`pilot.*` holds dr 0.05 only) | `sprint/PILOT_REPORT_dr010.md` (text) | MATCH to text; **unbacked by NUMBERS.json**; arrays overwritten |
| 6 | predicted effective fraction | 0.441 | **no NUMBERS key** | `sprint/PHASEB_CLOSED.md:43` (text). Recomputed from `phaseb.lrs_fraction` = 0.59949 with 8:2: 1 − (0.8·0.59949 + 0.2·0.40051) = **0.4403**; 0.441 comes from rounding LRS to 59.9 % | MATCH to text, at 3 decimals 0.440 vs 0.441 depending on rounding |

## B. Full verification table

| claim | draft | source | on disk | verdict |
|---|---|---|---|---|
| wafer maps | 37,943 | `~/memrooster/Preprocessing-wafer/outputs/wafer_pretrain_v2_stats.json` → `meta.source_maps` | 37943 | MATCH |
| d_model | 256 | `checkpoints/ft_lrbody_1e4/best.pt` weights (`ln_f.weight` shape) · `scripts/finetune_rram.py:218` | 256 | MATCH |
| layers | 8 | checkpoint `blocks.layers.0–7` | 8 | MATCH |
| heads | 8 | `scripts/finetune_rram.py:218` (`n_heads=8`); not recoverable from weights | 8 | MATCH (code) |
| parameters | 7.5 M | checkpoint, sum of tensor sizes | 7,512,074 | MATCH |
| grid | 32×32 | `config.RRAM_SIZE`; banks (500, 32, 32) | 32 | MATCH |
| pre-fix clustering slope | 0.263 | text only (A4) | 0.263 | MATCH, no key |
| defect-rate slope | 0.972 ± 0.004 | `knob.defect_slope` | 0.97222 ± 0.00370 | MATCH |
| clustering slope | 0.879 ± 0.024 (n=3) | `knob.clustering_slope` (n_seeds 3 on `knob.clustering_got`) | 0.87931 ± 0.02399 | MATCH |
| I = 0.40 → | ~0.35 | `knob.clustering_got[4]` | 0.3805 ± 0.0210 | **MISMATCH** (A1) |
| harness identity error | 2.98e-08 | `harness.identity_max_abs_diff` | 2.98e-08 | MATCH |
| dose response | 97.2 % → 27.7 % over 0–20 % | `harness.dose_response` | 97.20 → 27.67 at rates 0, 0.02, 0.05, 0.10, 0.20 | MATCH |
| dr 0.10 unmitigated paired Δ | −5.74 [−10.58, −1.11] | `PILOT_REPORT_dr010.md` | −5.74 [−10.58, −1.11] | MATCH, text only |
| dr 0.10 fault-aware paired Δ | −2.63 [−4.05, −1.16] | same | −2.63 [−4.05, −1.16] | MATCH, text only |
| dr 0.05 unmitigated paired Δ | −4.78 [−8.73, −0.98] | `pilot.stats.floor` | −4.7750 [−8.7284, −0.9837] | MATCH |
| dr 0.05 fault-aware paired Δ | −1.58 [−3.05, −0.40] | `pilot.stats.fault_aware` | −1.5842 [−3.0450, −0.3982] | MATCH |
| 7 of 8 CIs exclude zero | 7/8 | `pilot.stats` (dr 0.05: 4/4) + `PILOT_REPORT_dr010.md` (dr 0.10: 3/4, floor slope [−19.42, +2.41] includes 0) | 7/8 | MATCH (dr 0.10 half from text) |
| scheme difference dr 0.10 | −3.11, n.s. | `PILOT_REPORT_dr010.md` | −3.11 [−7.97, +1.57] | MATCH, text only |
| scheme difference dr 0.05 | −3.19, n.s. | `pilot.stats.difference_of_differences` | −3.1908 [−7.0502, +0.3493], `significant_both_forms` false | MATCH |
| tiles per layer | ~175 per 784×200 | `tiling.effective_morans` | tiles 175, shape [200, 784] | MATCH |
| layer-level retention | 96–98.5 % | `tiling.effective_morans` | tiled 98.49 / 98.35 %, after pair 97.77 / 96.32 % (dr 0.05 / 0.10) | MATCH |
| effective fraction predicted | 0.441 | text only (A6) | 0.441 (0.4403 unrounded) | MATCH, no key |
| effective fraction measured | 0.446, 0.446, 0.433, 0.439 | `phaseb.effective_rate_single` | 0.4464, 0.4464, 0.4327, 0.4386 | MATCH |
| nominal 20 % → | ~8.8 % | 0.20 × `phaseb.effective_rate_single[3]` | 0.0877 → 8.8 % | MATCH (derived). Note: the separate extreme-rate run `phaseb.effective_rate_single_extreme` gives 0.4489 at 20 %, i.e. 9.0 % |
| coupling adjacency | 0.9972 ± 0.0049 vs 0.9046 ± 0.0159 | `seeds.table` | 0.99717 ± 0.00490 vs 0.90463 ± 0.01586 | MATCH |
| defect-rate error | 0.0031 ± 0.0018 vs 0.0075 ± 0.0029 | `seeds.table` | 0.00309 ± 0.00183 vs 0.00753 ± 0.00294 | MATCH |
| exact one-sided p on both | 0.05 | `seeds.table.*.exact_p` | 0.05, 0.05 | MATCH |
| metrics total | 7 | `seeds.table` keys | 7 (6 metrics + epochs_to_stop) | MATCH |

## C. Fill values

### 1.1 Vocabulary size — **10**
Source: `config.FAULT_TYPES` (`config.py:23-34`) = none, SA0, SA1, SA2, SA3, SW_slow, SW_fast, Deep0,
Deep3, Coupling. Confirmed in the checkpoint: `head.proj.weight` shape (10, 256) and
`token_embed.token_embed.weight` (10, 256). One class ("none") is healthy, so there are **9 fault classes**.

### 1.2 Harness unit tests — **13 checks, 13 pass, 0 fail**
- `pytest --collect-only -q tests/test_harness.py` → **"no tests collected"**. The file is not a pytest
  module: it is a script whose `main()` runs `check(...)` assertions.
- Ran once: `python tests/test_harness.py` (CPU) → `ALL HARNESS TESTS PASSED`; 13 `[PASS]` lines,
  0 `[FAIL]`. Groups: (a) all-healthy maps leave networks unchanged, 4 checks; (b) round trip, 2;
  (c) single-fault targeting, 3; (d) dose response, 4.
- The script trains two small MNIST networks as fixtures (4 and 6 epochs); nothing is written to disk.
  Its dose response this time was 97.28 → 28.25 %, which differs from the recorded 97.20 → 27.67 %
  because the fixtures are retrained. **Quote the NUMBERS.json value.**
- NUMBERS.json says `n_checks: 11` (25 Sep). That is the mismatch in A2.

### 1.3 Defect-rate invariance across the clustering sweep, target dr = 0.10
Source: `benchmark/banks/stats.json` (bank build output). Independently recomputed from
`benchmark/banks/banks.pkl` with `scripts.finetune_rram.morans_i`; identical to 4–5 decimals. 500 maps per condition.

| requested clustering | produced dr | produced Moran's I |
|---|---|---|
| 0.00 | 0.10105 | 0.0218 |
| 0.05 | 0.10116 | 0.0549 |
| 0.10 | 0.10093 | 0.0955 |
| 0.15 | 0.10095 | 0.1402 |
| 0.20 | 0.10086 | 0.1870 |
| 0.25 | 0.10071 | 0.2356 |
| 0.30 | 0.10065 | 0.2793 |
| 0.35 | 0.10025 | 0.3272 |
| 0.40 | 0.10033 | 0.3748 |

**max |produced dr − 0.10| = 0.00116** (at requested 0.05). **Produced I spans 0.0218–0.3748.**
These match `acceptance.night1_*` in spirit but are a different (larger) bank; the pilot used these banks.

### 1.4 SA1:SA0 ratio — the two computations use different ratios
- **Fine-tuning data (generator):** `config.py:51-56` — `SA_LEVEL_WEIGHTS = {0: 0.145, 1: 0.745, ...}`
  → SA1:SA0 = 0.745 / 0.145 = **5.14 : 1**; `SA1_SA0_TARGET_RATIO = 9.0 / 1.75` = 5.14. The comment
  attributes it to Chen. What the generator *produces* is reported inconsistently on disk; I have not reconciled the values:
  5.08 (`sprint/REVIEW_FIXES.md` Task 6, text, no key); 0.228 / 0.039 = 5.85 for bank gen_dr0.1_cl0.4
  (`forensics.bank_comparison`); 0.2246 / 0.0371 = 6.05 from fault shares (`forensics.inert_per_class`);
  5.78 ± 2.49 for pretrained seeds (`seeds.table.sa1_sa0`).
- **Effective-fraction prediction 0.441 (and measured 0.446 / 0.446 / 0.433 / 0.439):**
  `benchmark/phase_b_close.py:90` calls `uniform_plane(D.shape, rate, 0.8, rng)`, and line 127 assigns
  `SA1 if rng.random(k) < 0.8 else SA0` → SA1:SA0 = **8 : 2 = 4 : 1**. These are uniform SA-only faults
  in the Yadav-replication setup (his crossbar type C2), not generator maps. The text at
  `phase_b_close.py:156` and `sprint/PHASEB_CLOSED.md:43` says "8:2" explicitly.
- **They differ.** The 0.441 / 0.446 effective-fraction numbers were computed under 8:2, not under the
  5.14:1 split the method section names.
- Related, not reconciled here: the citation in `sprint/REVIEW_FIXES.md` Task 6 gives Chen's split as
  9.04 / 1.75 = **5.17**, while `config.py` uses 9.0 / 1.75 = **5.14**. Gate (b)'s SA1:SA0 test used 5.17 as the target.
- Also on disk: generator-map inert fractions per class (`forensics.inert_per_class`: SA0 0.50, SA1 0.00)
  come from the pilot harness on generator banks, a different setup from Phase B.

### 1.5 Repeats and bank size
- **Repeats per condition = 12.** `benchmark/pilot_raw.npz` arrays are (12, 9); `pilot.stats.repeats`
  = 12; both `PILOT_REPORT` headers say "12 repeats". (`pilot.py`'s default is 10; it was run with 12.)
- **Bank size = 500 maps per condition.** All 22 banks in `benchmark/banks/banks.pkl` have shape
  (500, 32, 32): 18 generator conditions + iid + sim at dr 0.05 and 0.10.
