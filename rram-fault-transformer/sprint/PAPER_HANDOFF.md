# Paper handoff — state on disk, 4 Oct 2026

Read-only dump. Nothing was run, regenerated or re-analysed to produce it. Sources: `sprint/*.md`,
`paper/NUMBERS.json`, `paper/RESULTS.md`, `logs/`, `checkpoints/`, `git status`. Repo HEAD `0f4511c`
(27 Sep) with **uncommitted** changes to `benchmark/aggregate_seeds.py`, `paper/NUMBERS.json`,
`paper/RESULTS.md`, `sprint/DAY_5_2026-09-27.md`. The newest file in the project is
`logs/seeds_n33.log` (30 Sep 07:31). **Nothing was written after 30 Sep.**

> **Source caveat.** `CLAUDECODE_REVIEW_FIXES.md` does not exist anywhere on disk (repo, home, or
> Windows Downloads). The task list below is rebuilt from the numbered sections in
> `sprint/REVIEW_FIXES.md` (30 Sep 06:56–07:14), which is what that run wrote, plus the n=3/3 seed
> rerun from `ARENA_REVIEW.md`.

---

## 1. Status of the 30 Sep review-fix run

| task | what | status | evidence |
|---|---|---|---|
| 1 | Effective Moran's I after tiling + differential pair | **completed** | `tiling.effective_morans`, REVIEW_FIXES §Task 1 |
| 2 | Seed table at n=3/3 with exact permutation test | **❌ FAILED — did not finish** | see below |
| 3 | Inert fraction per fault class | **completed** | `forensics.inert_per_class`, `forensics.morans_effective_only` |
| 4 | 12% clustering under-shoot, stated directly + inverse calibration | **completed** | `knob.clustering_undershoot_pct`, `knob.inverse_calibration` |
| 5 | FiLM / label-fix confound | **completed as disclosure only** (no ablation run; out of scope under freeze) | REVIEW_FIXES §Task 5 |
| 6 | Citation for 9.04% / 1.75% split | **completed** | REVIEW_FIXES §Task 6 |
| 7a | Shape coverage at matched statistics | **completed** | `coverage.matched_shape_stats` |
| 7b | Why the simulator bank is harsher | **completed (descriptive table only)** | `forensics.bank_comparison` |
| — | Re-plot downstream effect against effective clustering | **never started** | `fig_pilot.png` dated 29 Sep 20:57, before the tiling key (30 Sep) |

**Task 2 failure detail.** `seed_scr_2` was re-trained on 30 Sep (`checkpoints/seed_scr_2/`, 40 epochs,
best.pt 06:10), so a third scratch checkpoint exists. `aggregate_seeds.py` was edited to add per-seed
listing and the exact permutation test (uncommitted). The aggregation launched 07:12 on the local
4.29 GB RTX 3050 and **hit repeated CUDA OOMs; the log stops at 07:31 still evaluating `seed_pre_1`**
(the first of six checkpoints). No process is running now. Result: `seeds.table` in NUMBERS.json is
still the **27 Sep n=3/2 table, with no `exact_p` field**. The `DAY_5` file header now reads
"n = 3 pretrained, 3 scratch" — that is the script's preamble written before evaluation, **not a result**.

---

## 2. The three results that gate the paper

### a. Effective layer-level Moran's I after tiling — MEASURED

Layer 1 is 200×784, tiled as 7×25 = 175 independent 32×32 maps, doubled to 350 for the differential
pair. 20 assemblies per condition.

**Defect rate 0.05**

| requested | per-map produced | effective (tiled layer) | effective (after pair) |
|---|---|---|---|
| 0.00 | 0.0252 | 0.0255 | 0.0252 |
| 0.05 | 0.0586 | 0.0562 | 0.0550 |
| 0.10 | 0.0984 | 0.0975 | 0.0949 |
| 0.15 | 0.1492 | 0.1461 | 0.1426 |
| 0.20 | 0.1878 | 0.1872 | 0.1849 |
| 0.25 | 0.2327 | 0.2329 | 0.2296 |
| 0.30 | 0.2785 | 0.2750 | 0.2720 |
| 0.35 | 0.3221 | 0.3214 | 0.3183 |
| 0.40 | 0.3670 | 0.3621 | 0.3594 |

Range: requested 0.400 · per-map 0.342 · tiled 0.337 · after pair 0.334. Tiling retains **98.5%** of the
per-map range; after the pair **97.8%**.

**Defect rate 0.10**

| requested | per-map produced | effective (tiled layer) | effective (after pair) |
|---|---|---|---|
| 0.00 | 0.0223 | 0.0215 | 0.0210 |
| 0.05 | 0.0523 | 0.0537 | 0.0518 |
| 0.10 | 0.0943 | 0.0939 | 0.0899 |
| 0.15 | 0.1394 | 0.1391 | 0.1334 |
| 0.20 | 0.1887 | 0.1848 | 0.1773 |
| 0.25 | 0.2359 | 0.2342 | 0.2258 |
| 0.30 | 0.2803 | 0.2765 | 0.2694 |
| 0.35 | 0.3261 | 0.3265 | 0.3188 |
| 0.40 | 0.3764 | 0.3698 | 0.3621 |

Range: requested 0.400 · per-map 0.354 · tiled 0.348 · after pair 0.341. Retained **98.3%** tiled,
**96.3%** after pair.

**Re-plotted against effective clustering? NO.** The downstream slope/CIs and `fig_pilot.png` are
against per-map produced Moran's I. Revised effect size and CI against effective clustering:
**NOT MEASURED.**

Also measured (Task 3): Moran's I over effective (non-inert) faults only, dr 0.10 — 0.0226 · 0.0937 ·
0.1843 · 0.2746 · 0.3667 (range 0.344, 97.2% of all-fault range 0.354).

### b. Seed table at n=3/3 with exact permutation test — **NOT MEASURED**

The run failed (§1). What exists is the **27 Sep table at n = 3 pretrained / n = 2 scratch**, screened
with the ad-hoc "gap > 2× larger s.d." criterion, **not** a permutation test:

| metric | pretrained (n=3) | scratch (n=2) | gap | 2×s.d. screen |
|---|---|---|---|---|
| coupling adjacency | 0.9940 ± 0.0028 | 0.8668 ± 0.0434 | 0.1272 | passes |
| clustering correlation | 0.9986 ± 0.0005 | 0.9829 ± 0.0051 | 0.0157 | passes |
| defect-rate error | 0.0037 ± 0.0016 | 0.0079 ± 0.0052 | 0.0043 | fails |
| clustering slope | 0.9512 ± 0.0083 | 0.9611 ± 0.0895 | 0.0100 | fails |
| fault-type TV | 0.0495 ± 0.0164 | 0.0359 ± 0.0040 | 0.0136 | fails |
| SA1:SA0 | 4.82 ± 2.06 | 4.59 ± 0.55 | 0.2216 | fails |

- Exact permutation p per metric: **NOT MEASURED.**
- Gaps reaching p ≤ 0.05: **none can be stated.** At n=3/2 the minimum achievable one-sided p is
  1/10 = 0.10, so **no gap in this table can reach p ≤ 0.05.**
- Per-seed values: not dumped anywhere (the edit that prints them never completed a run).
- Convergence-speed claim: `seeds.convergence_claim_survives = false` (stopping epochs 40/17/26 vs 38/32) → cut.

### c. Shape coverage at matched statistics — MEASURED

Banks `gen_dr0.1_cl0.4` vs `sim_dr0.1` (both defect rate ≈ 0.10), restricted to maps with Moran's I
in [0.315, 0.496]: 300 generator maps, 97 simulator maps.

| statistic | generator (mean ± s.d.) | simulator (mean ± s.d.) | generator broader? |
|---|---|---|---|
| blobs | 36.785 ± 7.903 | 24.217 ± 9.478 | no |
| mean_size | 2.899 ± 0.875 | 5.042 ± 3.037 | no |
| largest | 0.387 ± 0.131 | 0.504 ± 0.178 | no |
| elong | 2.077 ± 2.781 | 3.620 ± 5.672 | no |
| row_I | 0.375 ± 0.057 | 0.387 ± 0.149 | no |
| col_I | 0.357 ± 0.056 | 0.397 ± 0.148 | no |

Generator spread is broader on **0/6** statistics. The generator makes more, smaller, rounder blobs;
the simulator spans a wider range on every statistic.

**Verdict: capability claim NOT SUPPORTED.**

---

## 3. The downstream result as it now stands

MNIST MLP, clean accuracy 97.88%. 9 clustering levels × 500 maps, 12 repeats, paired design.
Slope = accuracy points per unit **per-map** Moran's I (not effective — see 2a). Bootstrap 95% CIs.

| | dr 0.05 floor | dr 0.05 fault-aware | dr 0.10 floor | dr 0.10 fault-aware |
|---|---|---|---|---|
| fault-aware clean acc | — | 97.31% | — | 96.59% |
| slope | −23.00 [−32.30, −14.27] ✅ | −7.42 [−11.52, −4.01] ✅ | −7.30 [−19.42, +2.41] ❌ | −4.63 [−7.26, −2.19] ✅ |
| paired Δ (0.40 − 0.00) | −4.78 [−8.73, −0.98] ✅ | −1.58 [−3.05, −0.40] ✅ | −5.74 [−10.58, −1.11] ✅ | −2.63 [−4.05, −1.16] ✅ |
| diff-of-diffs, abs | −3.19 [−7.05, +0.35] ❌ | | −3.11 [−7.97, +1.57] ❌ | |
| diff-of-diffs, rel | −3.85 [−8.43, +0.39] ❌ | | −6.11 [−14.07, +1.53] ❌ | |

✅ = CI excludes 0. **Clustering lowers accuracy within each scheme; it does not change the ranking
between schemes (diff-of-diffs n.s. at both rates).**

Caveats on disk:
- **dr 0.10 floor slope CI includes zero.**
- **dr 0.10 numbers exist only as report text** (`sprint/PILOT_REPORT_dr010.md`). `pilot.py` wrote a
  fixed filename and the dr 0.05 run overwrote the dr 0.10 arrays. NUMBERS.json `pilot.*` holds dr 0.05 only.
- Only dr 0.05 was independently re-verified (exact match to 2 decimals, same bootstrap seed — confirms
  implementation, not method).
- **Neither trend is monotone.** dr 0.05 floor means: 83.71 · 83.16 · 85.49 · 82.01 · 78.98 · 79.99 ·
  76.84 · 76.05 · 78.93. dr 0.10 floor: 60.77 · 58.63 · 61.54 · 57.96 · 58.49 · 58.43 · 61.47 · 59.59 · 55.03.
- Reference banks: dr 0.05 iid 86.62 ± 4.26, sim 82.12 ± 6.76; dr 0.10 iid 64.25 ± 7.31, sim 41.50 ± 11.97.
- Rank-trend statistic (reviewer rec. 7): NOT MEASURED.

**Third scheme (remapping): CUT.** The Yadav grouping remap was excluded from the pilot because the
harness never reproduced Yadav's published floors (matches at 5% +0.49, diverges +34 pts at 20%; gate
closed unresolved, `phaseb.gate_closed = true`).

---

## 4. Remaining items from the fix list

**3 — inert faults per class: DONE.**

| class | share of faults | inert fraction |
|---|---|---|
| SA0 | 0.0371 | 0.5004 |
| SA1 | 0.2246 | 0.0000 |
| SA2 | 0.0127 | 0.0000 |
| SA3 | 0.0148 | 0.0000 |
| SW_slow | 0.1373 | 0.0000 |
| SW_fast | 0.2330 | 0.0000 |
| Deep0 | 0.0330 | 0.0000 |
| Deep3 | 0.1795 | 0.0000 |
| Coupling | 0.1280 | 0.0000 |

Write/deep faults are 0 by construction (mapping excludes "nearest wrong level = current"). Effective-only
Moran's I given in 2a. Note the reviewer's point stands: the earlier ~56%-inert / 0.44-effective result
validates the implementation against our own fault mix, not hardware.

**4 — 12% clustering under-shoot: DONE.** Multi-seed slope 0.879 ± 0.024 (r 0.9952 ± 0.0018);
defect-rate slope 0.972 ± 0.004 (r 0.9992 ± 0.0011). Relationship is **affine, not proportional**:

| requested | produced | shortfall |
|---|---|---|
| 0.00 | 0.030 | −0.030 (over-delivers) |
| 0.10 | 0.110 | −0.010 |
| 0.20 | 0.191 | +0.009 |
| 0.30 | 0.288 | +0.012 |
| 0.40 | 0.380 | +0.020 |

Max abs error 0.030, at the zero end. Inverse calibration `request = 1.135·target − 0.027`; residual
max 0.0088, mean 0.0044. The previously quoted 0.903 slope was a single checkpoint selected on a
clustering probe — do not quote it.

**5 — FiLM / label-fix confound: DISCLOSED, NOT RESOLVED.** Slope 0.263 → 0.903 bundles per-block FiLM
and the on-disc relabel. No FiLM-with-old-labels run exists. Arithmetic (not a run) suggests relabelling
alone → slope ≈ 0.31. Paper must say the two are confounded.

**6 — citation: DONE.** L. Chen, J. Li, Y. Chen, Q. Deng, J. Shen, X. Liang, L. Jiang, "Accelerator-friendly
neural-network training: Learning variations and defects in RRAM crossbar," DATE 2017. 9.04% SA1 /
1.75% SA0 (ratio 5.17); generator produces 5.08.

**7b — simulator harshness gap: DONE (descriptive).** The 13.5-pt gap is dr 0.10 floor: gen cl 0.40
55.03 vs sim 41.50.

| bank | defect rate | Moran's I | line-defect cells/map | SA1 share | SA0 share | coupling share |
|---|---|---|---|---|---|---|
| gen_dr0.1_cl0.4 | 0.1003 | 0.376 | 0.01 | 0.228 | 0.039 | 0.125 |
| iid_dr0.1 | 0.0996 | −0.002 | 0.00 | 0.226 | 0.036 | 0.128 |
| sim_dr0.1 | 0.0996 | 0.344 | 0.51 | 0.293 | 0.053 | 0.136 |

The simulator carries ~50× more line-defect cells and a higher SA1/SA0 share. **No ablation attributes
the 13.5 pts to either factor** — the table is correlational.

---

## 5. `paper/NUMBERS.json` (verbatim, 59 keys)

Note: `seeds.table` and `seeds.gaps_surviving_error_bars` are the stale 27 Sep n=3/2 values;
`independence.scratch_*` is n=2 scratch; `pilot.*` is dr 0.05 only.

```json
{
  "acceptance.night1_defect_rate_dr0.10": {
    "clustering": [
      0.0,
      0.1,
      0.2,
      0.3,
      0.4
    ],
    "commit": "04087e43ec",
    "value": [
      0.1011,
      0.101,
      0.101,
      0.1007,
      0.1009
    ],
    "written": "2026-09-25 13:02"
  },
  "acceptance.night1_morans_dr0.10": {
    "commit": "04087e43ec",
    "value": [
      0.0213,
      0.0976,
      0.1875,
      0.2845,
      0.3705
    ],
    "written": "2026-09-25 13:02"
  },
  "coverage.matched_shape_stats": {
    "commit": "0f4511cbf6",
    "n_broader": 0,
    "value": {
      "blobs": {
        "gen_broader": false,
        "gen_mean": 36.78507323194182,
        "gen_std": 7.902754895227148,
        "sim_mean": 24.21669698807358,
        "sim_std": 9.478284055253914
      },
      "col_I": {
        "gen_broader": false,
        "gen_mean": 0.356888918326227,
        "gen_std": 0.05614286985994711,
        "sim_mean": 0.396881222410918,
        "sim_std": 0.1483254878771452
      },
      "elong": {
        "gen_broader": false,
        "gen_mean": 2.0773471644015506,
        "gen_std": 2.7812424405293554,
        "sim_mean": 3.6202666179994822,
        "sim_std": 5.672321898407584
      },
      "largest": {
        "gen_broader": false,
        "gen_mean": 0.38692573712797423,
        "gen_std": 0.13124968834045483,
        "sim_mean": 0.5039417828987266,
        "sim_std": 0.17751560288559423
      },
      "mean_size": {
        "gen_broader": false,
        "gen_mean": 2.8994454073002567,
        "gen_std": 0.8748740163882462,
        "sim_mean": 5.041991134430328,
        "sim_std": 3.0372094187202245
      },
      "row_I": {
        "gen_broader": false,
        "gen_mean": 0.3745852091748285,
        "gen_std": 0.056814166190106874,
        "sim_mean": 0.38707730084229053,
        "sim_std": 0.14884826722466046
      }
    },
    "written": "2026-09-30 07:14"
  },
  "forensics.bank_comparison": {
    "commit": "0f4511cbf6",
    "value": {
      "gen_dr0.1_cl0.4": {
        "I": 0.3764142310343169,
        "coup": 0.1246690546643825,
        "dr": 0.100328125,
        "lines": 0.015,
        "sa0": 0.03907101697554898,
        "sa1": 0.22782666251362715
      },
      "iid_dr0.1": {
        "I": -0.0016565478616049317,
        "coup": 0.1281372549019608,
        "dr": 0.099609375,
        "lines": 0.0,
        "sa0": 0.03556862745098039,
        "sa1": 0.22572549019607843
      },
      "sim_dr0.1": {
        "I": 0.3441348661779455,
        "coup": 0.13623529411764707,
        "dr": 0.099609375,
        "lines": 0.51,
        "sa0": 0.05349019607843137,
        "sa1": 0.2928235294117647
      }
    },
    "written": "2026-09-30 07:14"
  },
  "forensics.inert_per_class": {
    "commit": "0f4511cbf6",
    "value": {
      "Coupling": 0.0,
      "Deep0": 0.0,
      "Deep3": 0.0,
      "SA0": 0.5004145408163265,
      "SA1": 6.3775510204081635e-06,
      "SA2": 0.0,
      "SA3": 6.3775510204081635e-06,
      "SW_fast": 0.0,
      "SW_slow": 0.0
    },
    "written": "2026-09-30 07:14"
  },
  "forensics.morans_effective_only": {
    "commit": "0f4511cbf6",
    "value": {
      "all": [
        0.022323366658196182,
        0.09427943282144134,
        0.18869871739635927,
        0.28029536562963775,
        0.3764142310343169
      ],
      "effective": [
        0.02258857577982444,
        0.09366718981164883,
        0.18427193606160422,
        0.27458940271393645,
        0.36670926640960927
      ],
      "requested": [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4
      ]
    },
    "written": "2026-09-30 07:14"
  },
  "gate.floor_ours": {
    "commit": "04087e43ec",
    "rates": [
      0.05,
      0.1,
      0.15,
      0.2
    ],
    "std": [
      0.34,
      1.25,
      2.22,
      3.5
    ],
    "value": [
      85.14,
      83.5,
      80.62,
      77.06
    ],
    "written": "2026-09-25 13:02"
  },
  "gate.floor_yadav": {
    "commit": "04087e43ec",
    "source": "Yadav 2023 Table 4, Net1 C2",
    "value": [
      84.65,
      69.59,
      53.15,
      42.84
    ],
    "written": "2026-09-25 13:02"
  },
  "gate.noop_fraction": {
    "commit": "04087e43ec",
    "predicted": 0.56,
    "rates": [
      0.05,
      0.2
    ],
    "value": [
      0.559,
      0.57
    ],
    "written": "2026-09-25 13:02"
  },
  "harness.dose_response": {
    "commit": "04087e43ec",
    "rates": [
      0.0,
      0.02,
      0.05,
      0.1,
      0.2
    ],
    "value": [
      97.2,
      89.24,
      72.03,
      54.41,
      27.67
    ],
    "written": "2026-09-25 13:02"
  },
  "harness.identity_max_abs_diff": {
    "commit": "04087e43ec",
    "value": 2.98e-08,
    "written": "2026-09-25 13:02"
  },
  "harness.tests_passed": {
    "commit": "04087e43ec",
    "n_checks": 11,
    "value": true,
    "written": "2026-09-25 13:02"
  },
  "independence.clustering_asked": {
    "commit": "0f4511cbf6",
    "value": [
      0.0,
      0.1,
      0.2,
      0.3,
      0.4
    ],
    "written": "2026-09-28 07:19"
  },
  "independence.iid_defect_produced": {
    "commit": "0f4511cbf6",
    "value": [
      0.099609375,
      0.099609375,
      0.099609375,
      0.099609375,
      0.099609375
    ],
    "written": "2026-09-28 07:19"
  },
  "independence.iid_moran_produced": {
    "commit": "0f4511cbf6",
    "value": [
      0.004530023237807239,
      -0.00015138189719477054,
      0.013573605217050084,
      -0.002117974519362477,
      -0.009049527491821491
    ],
    "written": "2026-09-28 07:19"
  },
  "independence.pretrained_defect_produced": {
    "commit": "0f4511cbf6",
    "n_seeds": 3,
    "std": [
      0.0017928289541946968,
      0.0037728599502416856,
      0.005508263952472681,
      0.0024576283968980304,
      0.006583251437551
    ],
    "value": [
      0.10069444444444443,
      0.1017795138888889,
      0.1032986111111111,
      0.10091145833333333,
      0.10221354166666667
    ],
    "written": "2026-09-28 07:19"
  },
  "independence.pretrained_moran_produced": {
    "commit": "0f4511cbf6",
    "n_seeds": 3,
    "std": [
      0.010908630281845673,
      0.02500777261164562,
      0.003570122219024191,
      0.0117275733479943,
      0.02097677612931005
    ],
    "value": [
      0.030094377590284976,
      0.10993400265637608,
      0.19126030600288954,
      0.2884775388068743,
      0.3804776574906315
    ],
    "written": "2026-09-28 07:19"
  },
  "independence.requested_defect_rate": {
    "commit": "0f4511cbf6",
    "value": 0.1,
    "written": "2026-09-28 07:19"
  },
  "independence.scratch_defect_produced": {
    "commit": "0f4511cbf6",
    "n_seeds": 2,
    "value": [
      0.10009765625,
      0.10335286458333334,
      0.10693359375,
      0.10904947916666666,
      0.10205078125
    ],
    "written": "2026-09-28 07:19"
  },
  "independence.scratch_moran_produced": {
    "commit": "0f4511cbf6",
    "n_seeds": 2,
    "value": [
      0.026082607455945157,
      0.06718425425846757,
      0.2268702845398134,
      0.2950311292893483,
      0.3699075702263851
    ],
    "written": "2026-09-28 07:19"
  },
  "independence.simulator_defect_produced": {
    "commit": "0f4511cbf6",
    "value": [
      0.099609375,
      0.099609375,
      0.099609375,
      0.099609375,
      0.099609375
    ],
    "written": "2026-09-28 07:19"
  },
  "independence.simulator_moran_produced": {
    "commit": "0f4511cbf6",
    "value": [
      0.0898060528062133,
      0.23001404513009927,
      0.3439492747160675,
      0.4556060009430498,
      0.5898904333501179
    ],
    "written": "2026-09-28 07:19"
  },
  "knob.clustering_asked": {
    "commit": "0f4511cbf6",
    "value": [
      0.0,
      0.1,
      0.2,
      0.3,
      0.4
    ],
    "written": "2026-09-28 07:19"
  },
  "knob.clustering_corr": {
    "commit": "0f4511cbf6",
    "std": 0.0017963528088627433,
    "value": 0.9951925219750031,
    "written": "2026-09-28 07:19"
  },
  "knob.clustering_got": {
    "commit": "0f4511cbf6",
    "n_seeds": 3,
    "std": [
      0.010908630281845673,
      0.02500777261164562,
      0.003570122219024191,
      0.0117275733479943,
      0.02097677612931005
    ],
    "value": [
      0.030094377590284976,
      0.10993400265637608,
      0.19126030600288954,
      0.2884775388068743,
      0.3804776574906315
    ],
    "written": "2026-09-28 07:19"
  },
  "knob.clustering_slope": {
    "commit": "0f4511cbf6",
    "std": 0.023988006604853812,
    "value": 0.8793100959511913,
    "written": "2026-09-28 07:19"
  },
  "knob.clustering_undershoot_pct": {
    "commit": "0f4511cbf6",
    "value": 12.068990404880875,
    "written": "2026-09-30 07:12"
  },
  "knob.defect_asked": {
    "commit": "0f4511cbf6",
    "value": [
      0.05,
      0.1,
      0.15,
      0.2,
      0.25
    ],
    "written": "2026-09-28 07:19"
  },
  "knob.defect_corr": {
    "commit": "0f4511cbf6",
    "std": 0.0011234189128191958,
    "value": 0.9992349364506065,
    "written": "2026-09-28 07:19"
  },
  "knob.defect_got": {
    "commit": "0f4511cbf6",
    "n_seeds": 3,
    "std": [
      0.006861723851459363,
      0.0021345828529628955,
      0.009174453048579851,
      0.007064627087959213,
      0.003977930290760279
    ],
    "value": [
      0.05523003472222222,
      0.10026041666666667,
      0.15310329861111113,
      0.19986979166666666,
      0.2484809027777778
    ],
    "written": "2026-09-28 07:19"
  },
  "knob.defect_slope": {
    "commit": "0f4511cbf6",
    "std": 0.003701979624399306,
    "value": 0.9722222222222222,
    "written": "2026-09-28 07:19"
  },
  "knob.inverse_calibration": {
    "commit": "0f4511cbf6",
    "note": "request = a*target + b, fitted on the existing sweep, no new data",
    "value": {
      "a": 1.1352288952217322,
      "b": -0.027101151547238297
    },
    "written": "2026-09-30 07:12"
  },
  "phaseb.effective_rate_diff": {
    "commit": "3790970128",
    "rates": [
      0.05,
      0.1,
      0.15,
      0.2
    ],
    "value": [
      1.6999430034080423,
      1.6837468974964178,
      1.6433708563275922,
      1.5971862921101443
    ],
    "written": "2026-09-26 15:37"
  },
  "phaseb.effective_rate_diff_corrected": {
    "commit": "3790970128",
    "rates": [
      0.05,
      0.1,
      0.15,
      0.2
    ],
    "supersedes": "phaseb.effective_rate_diff (buggy, divided by one plane)",
    "value": [
      0.8618345463652831,
      0.8464520491554696,
      0.8157856249182143,
      0.7998787452136819
    ],
    "written": "2026-09-27 06:20"
  },
  "phaseb.effective_rate_single": {
    "commit": "3790970128",
    "rates": [
      0.05,
      0.1,
      0.15,
      0.2
    ],
    "value": [
      0.44642857142857145,
      0.44642857142857145,
      0.43265306122448977,
      0.4386479591836735
    ],
    "written": "2026-09-26 15:37"
  },
  "phaseb.effective_rate_single_extreme": {
    "commit": "3790970128",
    "rates": [
      0.05,
      0.1,
      0.15,
      0.2,
      0.5,
      0.8
    ],
    "value": [
      0.43724489795918364,
      0.4341836734693877,
      0.4331632653061225,
      0.4488520408163265,
      0.4471428571428572,
      0.4392538265306123
    ],
    "written": "2026-09-27 06:20"
  },
  "phaseb.floor_diff_pair": {
    "commit": "3790970128",
    "rates": [
      0.05,
      0.1,
      0.15,
      0.2
    ],
    "value": [
      69.43399906158447,
      36.77999973297119,
      29.63800013065338,
      22.777999937534332
    ],
    "written": "2026-09-26 15:37"
  },
  "phaseb.floor_single_array": {
    "commit": "3790970128",
    "rates": [
      0.05,
      0.1,
      0.15,
      0.2
    ],
    "value": [
      83.70199918746948,
      80.13200163841248,
      80.16599893569946,
      78.90599846839905
    ],
    "written": "2026-09-26 15:37"
  },
  "phaseb.floor_single_extreme": {
    "commit": "3790970128",
    "rates": [
      0.05,
      0.1,
      0.15,
      0.2,
      0.5,
      0.8
    ],
    "value": [
      83.6240005493164,
      82.52399921417236,
      78.78000140190125,
      77.42800116539001,
      50.93199849128723,
      29.221999943256378
    ],
    "written": "2026-09-27 06:20"
  },
  "phaseb.gate_closed": {
    "commit": "3790970128",
    "note": "cause of the growing gap not isolated; external-match claim dropped",
    "value": true,
    "written": "2026-09-27 06:20"
  },
  "phaseb.lrs_fraction": {
    "commit": "3790970128",
    "his": 0.6,
    "value": 0.5994897959183674,
    "written": "2026-09-26 15:37"
  },
  "phaseb.single_class_floor_pct": {
    "commit": "3790970128",
    "value": 11.349999904632568,
    "written": "2026-09-27 06:20"
  },
  "phaseb.yadav_clean_acc": {
    "commit": "3790970128",
    "his": 90.65,
    "value": 85.21000146865845,
    "written": "2026-09-26 15:37"
  },
  "pilot.any_effect": {
    "commit": "0f4511cbf6",
    "value": true,
    "written": "2026-09-29 20:57"
  },
  "pilot.clean_accuracy": {
    "commit": "0f4511cbf6",
    "value": 97.87999987602234,
    "written": "2026-09-29 20:57"
  },
  "pilot.fault_aware_mean": {
    "commit": "0f4511cbf6",
    "std": [
      0.9098898269900157,
      0.9915842809871173,
      0.6742460363382886,
      1.5424329904393652,
      2.250293210386032,
      1.3745184400389987,
      2.4187577614803795,
      3.920580791695952,
      2.243246239172324
    ],
    "value": [
      93.89499723911285,
      92.93249845504761,
      94.10416434208553,
      93.37583084901173,
      91.85749888420105,
      92.08499789237976,
      92.00499802827835,
      90.42333016792934,
      92.31083144744237
    ],
    "written": "2026-09-29 20:57"
  },
  "pilot.floor_mean": {
    "commit": "0f4511cbf6",
    "std": [
      4.778674858551441,
      4.655192009518244,
      3.1713061749046463,
      5.197881220127181,
      4.0702673890907075,
      4.884837049730883,
      7.284200916768321,
      6.491910918623188,
      6.82686189448946
    ],
    "value": [
      83.70666454235713,
      83.15999805927277,
      85.49249718586604,
      82.01249837875366,
      78.98416519165039,
      79.99333093563716,
      76.83749745289485,
      76.04999790589015,
      78.93166442712148
    ],
    "written": "2026-09-29 20:57"
  },
  "pilot.produced_morans": {
    "commit": "0f4511cbf6",
    "requested": [
      0.0,
      0.05,
      0.1,
      0.15,
      0.2,
      0.25,
      0.3,
      0.35,
      0.4
    ],
    "value": [
      0.024504286092358985,
      0.059060584623248376,
      0.09751605230732117,
      0.14879365793410676,
      0.18784521357736877,
      0.2319698495698698,
      0.27595600733729303,
      0.3233759550684785,
      0.3681190728334887
    ],
    "written": "2026-09-29 20:57"
  },
  "pilot.reference_banks": {
    "commit": "0f4511cbf6",
    "value": {
      "iid_dr0.05": [
        86.61916454633077,
        4.262706131961208
      ],
      "sim_dr0.05": [
        82.12166478236516,
        6.763105035048837
      ]
    },
    "written": "2026-09-29 20:57"
  },
  "pilot.stats": {
    "commit": "0f4511cbf6",
    "defect_rate": 0.05,
    "repeats": 12,
    "value": {
      "difference_of_differences": {
        "absolute": -3.190834323565165,
        "absolute_ci": [
          -7.050165832042694,
          0.34927014261484085
        ],
        "relative": -3.84643206169986,
        "relative_ci": [
          -8.426396196037155,
          0.38922386180062685
        ],
        "significant_both_forms": false
      },
      "fault_aware": {
        "ci": [
          -11.515285370882614,
          -4.005233852429514
        ],
        "excludes_zero": true,
        "paired_ci": [
          -3.0450403317809105,
          -0.3982495516538625
        ],
        "paired_diff": -1.5841657916704814,
        "paired_excludes_zero": true,
        "slope": -7.418167105894951
      },
      "floor": {
        "ci": [
          -32.30393354392329,
          -14.265941930791532
        ],
        "excludes_zero": true,
        "paired_ci": [
          -8.728354138632616,
          -0.9836665416757293
        ],
        "paired_diff": -4.775000115235646,
        "paired_excludes_zero": true,
        "slope": -22.999234965024865
      }
    },
    "written": "2026-09-29 20:57"
  },
  "seeds.convergence_claim_survives": {
    "commit": "0f4511cbf6",
    "value": false,
    "written": "2026-09-27 07:16"
  },
  "seeds.epochs_pretrained": {
    "commit": "0f4511cbf6",
    "value": [
      40,
      17,
      26
    ],
    "written": "2026-09-27 07:16"
  },
  "seeds.epochs_scratch": {
    "commit": "0f4511cbf6",
    "value": [
      38,
      32
    ],
    "written": "2026-09-27 07:16"
  },
  "seeds.gaps_surviving_error_bars": {
    "commit": "0f4511cbf6",
    "value": [
      "coupling_adjacency",
      "clustering_corr"
    ],
    "written": "2026-09-27 07:16"
  },
  "seeds.table": {
    "commit": "0f4511cbf6",
    "n_pretrained": 3,
    "n_scratch": 2,
    "note": "seed_scr_2 crashed (CUDA error); retry stopped to free the GPU",
    "value": {
      "clustering_corr": {
        "pretrained_mean": 0.9986496854031225,
        "pretrained_std": 0.0005321963272821962,
        "scratch_mean": 0.9829494726945692,
        "scratch_std": 0.005081238157414406
      },
      "clustering_slope": {
        "pretrained_mean": 0.9511819004398153,
        "pretrained_std": 0.00830978195306416,
        "scratch_mean": 0.9611457284006102,
        "scratch_std": 0.08949891300867789
      },
      "coupling_adjacency": {
        "pretrained_mean": 0.994033191324213,
        "pretrained_std": 0.0028228667831401814,
        "scratch_mean": 0.866839037943572,
        "scratch_std": 0.04343768526251896
      },
      "defect_rate_error": {
        "pretrained_mean": 0.0036588541666666644,
        "pretrained_std": 0.0016375736339731505,
        "scratch_mean": 0.007916666666666652,
        "scratch_std": 0.005248058141618903
      },
      "fault_type_tv": {
        "pretrained_mean": 0.04953189834691838,
        "pretrained_std": 0.016378162646735833,
        "scratch_mean": 0.03590747546731585,
        "scratch_std": 0.004009417029514792
      },
      "sa1_sa0": {
        "pretrained_mean": 4.81533144742034,
        "pretrained_std": 2.055432692055056,
        "scratch_mean": 4.593707640721981,
        "scratch_std": 0.5481502664174237
      }
    },
    "written": "2026-09-27 07:16"
  },
  "throughput.best_maps_per_s": {
    "at_batch": 1,
    "commit": "04087e43ec",
    "value": 0.084,
    "written": "2026-09-25 13:02"
  },
  "throughput.oom_batch": {
    "commit": "04087e43ec",
    "value": 64,
    "written": "2026-09-25 13:02"
  },
  "throughput.table": {
    "commit": "04087e43ec",
    "note": "one generate() call each, clean GPU, 32x32 maps, RTX 3050 4.29GB",
    "value": {
      "batch_1": {
        "maps_per_s": 0.084,
        "peak_gb": 0.2,
        "wall_s": 11.8
      },
      "batch_32": {
        "maps_per_s": 0.017,
        "peak_gb": 4.85,
        "wall_s": 1828.8
      },
      "batch_64": {
        "status": "AcceleratorError (OOM point)"
      },
      "batch_8": {
        "maps_per_s": 0.032,
        "peak_gb": 1.25,
        "wall_s": 247.2
      }
    },
    "written": "2026-09-25 13:02"
  },
  "tiling.effective_morans": {
    "assemblies": 20,
    "commit": "0f4511cbf6",
    "note": "layer-level Moran's I as the harness assembles it, not per-map",
    "shape": [
      200,
      784
    ],
    "tiles": 175,
    "value": {
      "dr0.05": {
        "effective_pair": [
          0.02520607822053913,
          0.05500293112664385,
          0.09492251152640206,
          0.14257685637918446,
          0.18494686030398538,
          0.2296173675392076,
          0.27204093987054995,
          0.3183250060111032,
          0.35937147210375847
        ],
        "effective_tiled": [
          0.025464157583231152,
          0.056234901410642094,
          0.0974812637591297,
          0.1460619044471597,
          0.18723972787062582,
          0.23292407372252377,
          0.27500589346217685,
          0.3214332856776746,
          0.3620681345918276
        ],
        "per_map": [
          0.02521721283587711,
          0.05860771313234062,
          0.0983968749022147,
          0.14922484940112377,
          0.18779909174625348,
          0.23271214013078845,
          0.2785119049160783,
          0.32213505271322646,
          0.3669969002941182
        ],
        "range_retained_pair_pct": 97.77216322255781,
        "range_retained_tiled_pct": 98.48565884996398,
        "requested": [
          0.0,
          0.05,
          0.1,
          0.15,
          0.2,
          0.25,
          0.3,
          0.35,
          0.4
        ]
      },
      "dr0.1": {
        "effective_pair": [
          0.02104399653805252,
          0.0517525428883298,
          0.08988612461869519,
          0.13341312624420523,
          0.177293042626942,
          0.22578670733323342,
          0.2694276187648891,
          0.3188204759132654,
          0.36209267872468004
        ],
        "effective_tiled": [
          0.021508065281811865,
          0.05367520586488127,
          0.09386592700812882,
          0.13907094356025215,
          0.18479653585737832,
          0.23422123684369903,
          0.2765017416072578,
          0.3265267579939318,
          0.36975208928531034
        ],
        "per_map": [
          0.022323366658196182,
          0.05233737496658811,
          0.09427943282144134,
          0.13935516938065046,
          0.18869871739635927,
          0.2359160515510906,
          0.28029536562963775,
          0.3261045152332093,
          0.3764142310343169
        ],
        "range_retained_pair_pct": 96.31671316556769,
        "range_retained_tiled_pct": 98.34877401230784,
        "requested": [
          0.0,
          0.05,
          0.1,
          0.15,
          0.2,
          0.25,
          0.3,
          0.35,
          0.4
        ]
      }
    },
    "written": "2026-09-30 06:56"
  }
}```

---

## 6. Figure inventory

```
total 352
drwxr-xr-x 3 rishie rishie   4096 Sep 29 19:17 .
drwxr-xr-x 4 rishie rishie   4096 Sep 28 06:55 ..
-rw-r--r-- 1 rishie rishie    109 Sep 27 07:11 CAPTIONS.md
-rw-r--r-- 1 rishie rishie      0 Sep 27 07:11 __init__.py
drwxr-xr-x 2 rishie rishie   4096 Sep 27 07:11 __pycache__
-rw-r--r-- 1 rishie rishie 159657 Sep 27 06:20 fig_nominal_vs_effective.png
-rw-r--r-- 1 rishie rishie  90438 Sep 29 20:57 fig_pilot.png
-rw-r--r-- 1 rishie rishie  81587 Sep 27 07:16 fig_seeds.png
-rw-r--r-- 1 rishie rishie   5938 Sep 27 07:11 make_paper_figures.py
```

| file | shows | producer | current? |
|---|---|---|---|
| `fig_nominal_vs_effective.png` (27 Sep 06:20) | nominal vs effective fault rate, single array vs differential pair | `benchmark/phase_b_close.py` | Matches `phaseb.*` keys (written 27 Sep, unchanged since). Not drawn from NUMBERS.json — drawn by the measuring script. |
| `fig_pilot.png` (29 Sep 20:57) | accuracy vs clustering, floor and fault-aware | `benchmark/pilot.py` | **dr 0.05 only** (dr 0.10 version overwritten). x-axis is per-map Moran's I, **not** effective. Stale w.r.t. task 2a. |
| `fig_seeds.png` (27 Sep 07:16) | pretrained vs scratch per metric | `benchmark/aggregate_seeds.py` | **STALE** — n=3/2, from the run before the third scratch seed. |
| `CAPTIONS.md` (27 Sep 07:11) | draft captions | `make_paper_figures.py` | **Empty** — written before knob/independence keys existed. |
| `fig2_knob_tracking.png` | knob tracking | `make_paper_figures.py` | **DOES NOT EXIST** — never generated, though its keys are now in NUMBERS.json. |
| `fig3_knob_independence.png` | defect rate while clustering sweeps | `make_paper_figures.py` | **DOES NOT EXIST.** ⚠ Its caption code still asserts scratch "silently changes how many faults it produces" framing; check against §8 before using. |

No figure for tiling (2a), coverage (2c), inert faults or bank forensics.

---

## 7. Claim ledger — `paper/RESULTS.md` verbatim

⚠ **This file is stale** (last edited 28 Sep 06:55). It predates the 28 Sep knob/independence results,
the pilot, and all 30 Sep fixes. Corrections are listed after it, not applied to it.

````markdown
# Claim ledger

Every claim the paper may make, with the `NUMBERS.json` key backing it.
**A claim with no key gets cut.** Regenerate keys by running the producing
script; never type a number into the paper by hand.

Status: ✅ backed · ⏳ key pending a re-run · ❌ cut

---

## Backed claims

| # | claim | key | status |
|---|---|---|---|
| 1 | Produced defect rate holds within 0.0011 of target across the clustering sweep | `acceptance.night1_defect_rate_dr0.10` | ✅ |
| 2 | Produced Moran's I rises monotonically 0.021 → 0.371 over the same sweep | `acceptance.night1_morans_dr0.10` | ✅ |
| 3 | Harness identity: all-healthy maps leave weights unchanged to 2.98e-08 | `harness.identity_max_abs_diff` | ✅ |
| 4 | Harness dose response falls 97.20 → 27.67% across 0–20% faults | `harness.dose_response` | ✅ |
| 5 | All 11 harness unit tests pass | `harness.tests_passed` | ✅ |
| 6 | Only ~0.44 of injected faults change an effective weight (single array) | `phaseb.effective_rate_single_extreme` | ✅ |
| 7 | The effective fraction is flat across nominal rate (drift 0.014) | `phaseb.effective_rate_single_extreme` | ✅ |
| 8 | Differential-pair effective fraction is 0.80–0.86 | `phaseb.effective_rate_diff_corrected` | ✅ |
| 9 | Our single-array floor falls to 29.22% at 80% nominal, well above the 11.35% single-class floor | `phaseb.floor_single_extreme`, `phaseb.single_class_floor_pct` | ✅ |
| 10 | Batch 1 is optimal on a 4.29 GB card at 0.084 maps/s; batch 64 OOMs | `throughput.table`, `throughput.oom_batch` | ✅ |

## Pending a re-run

These were measured but predate `NUMBERS.json`, so the producing script must be
re-run before the number may be quoted. Both need the GPU; both are minutes.

| # | claim | key | producer |
|---|---|---|---|
| 11 | Clustering knob tracks at slope 0.903, r 0.993 | `knob.clustering_slope`, `knob.clustering_corr` | `scripts/sweep.py` ⏳ |
| 12 | Defect-rate knob tracks at slope 0.999, r 0.999 | `knob.defect_slope`, `knob.defect_corr` | `scripts/sweep.py` ⏳ |
| 13 | **Headline:** defect rate stays within 0.004 of request while clustering sweeps; scratch drifts 0.125–0.156 | `independence.*` | `scripts/compare_arms.py` ⏳ |
| 14 | Pretrained vs scratch table, mean ± s.d. | `seeds.table` | ✅ |
| 15 | Which pretrained-vs-scratch gaps survive the error bars | `seeds.gaps_surviving_error_bars` | ✅ |

## Seed results — most of the pretrained advantage did not survive

Run 2026-09-27, n = 3 pretrained and n = 2 scratch. Criterion: the gap must
exceed twice the larger standard deviation. At this n that is a crude screen,
not a test, and the paper should say so.

| metric | pretrained | scratch | gap | survives |
|---|---|---|---|---|
| **coupling adjacency** | 0.9940 ± 0.0028 | 0.8668 ± 0.0434 | 0.1272 | ✅ |
| **clustering correlation** | 0.9986 ± 0.0005 | 0.9829 ± 0.0051 | 0.0157 | ✅ |
| defect-rate error | 0.0037 ± 0.0016 | 0.0079 ± 0.0052 | 0.0043 | ❌ |
| clustering slope | 0.9512 ± 0.0083 | 0.9611 ± 0.0895 | 0.0100 | ❌ |
| fault-type TV | 0.0495 ± 0.0164 | 0.0359 ± 0.0040 | 0.0136 | ❌ |
| SA1:SA0 | 4.82 ± 2.06 | 4.59 ± 0.55 | 0.2216 | ❌ |

**The single-seed table overstated the case.** At n = 1 the defect-rate error
read 0.0012 vs 0.0106 and was described as "8.8x better"; across seeds it is
0.0037 ± 0.0016 vs 0.0079 ± 0.0052 and sits inside the noise. That claim is cut.

Both surviving gaps concern *fidelity to the conditioning* rather than matching
the data distribution. Scratch's apparent advantage on fault-type TV also fails
the screen, so neither arm wins that column.

## Explicitly NOT claimed

Tested and failed. Each is recorded so it is not reintroduced by accident.

| claim | why it is cut | evidence |
|---|---|---|
| Pretraining transfers clustering ability | Artefact of a simulator that produced almost no clustered maps (mean Moran's I 0.097). Widened to 0.328 and the from-scratch control matched or beat it (slope 1.031 vs 0.907). | `RETROSPECTIVE.md` §4.1 |
| Coupling adjacency 0.95 vs 0.51 | The early-stopping probe was blind to coupling, so the control was cut off before it had reason to learn bridges. Fairly stopped it reaches 0.859. | `RETROSPECTIVE.md` §4.2 |
| Generated maps are more realistic than simulated ones | Against a per-map-fitted simulator the model leads on 4 of 7 higher-order statistics — a tie. | `RETROSPECTIVE.md` §4.3 |
| The model reproduces wafer defect patterns | Flat radial profile in all eight pattern classes; 0.207 in the innermost ring against a real 0.801 for Center. | `RETROSPECTIVE.md` §4.4 |
| Our harness reproduces Yadav's published floors | Matches at 5% (+0.49), diverges to +34 at 20%. Cause not isolated after three nights; gate closed. | `sprint/PHASEB_CLOSED.md` |
| Pretrained converges faster than scratch | Stopping epochs spread 40/17/26 vs 38/32. Pending the ±1 s.d. overlap check in 2a — **drop unless the intervals are disjoint**. | `seeds.convergence_claim_survives` ⏳ |

## Claims with no downstream evidence yet

| claim | blocker |
|---|---|
| Clustering changes how fault-tolerance schemes perform | The pilot has not run. Night 1's attempt was p = 0.285, n = 5, on unsound 40-map banks. Needs the rebuilt banks. |
| Controllable generation is *useful*, not merely accurate | Same blocker. Until the pilot runs, the paper demonstrates a capability without demonstrating a use for it. |

---

## Standing limitations for the paper

1. **All RRAM data is self-generated.** Every RRAM number traces to
   `data/generator.py`, calibrated to published stuck-at ratios but never
   validated against measured silicon. The wafer maps are the only real-fab
   data in the pipeline.
2. **Nominal fault rates are not comparable across setups** (claims 6–8). This
   is itself a contribution and is the subject of `fig_nominal_vs_effective`.
3. **n is small.** Three pretrained seeds, two scratch.
````

### Ledger corrections from what is on disk (not applied to the file)

| # | claim in ledger | status now | n |
|---|---|---|---|
| 1–10 | as listed | backed, unchanged | — |
| 11 | clustering slope 0.903, r 0.993 | **weakened** → 0.879 ± 0.024, r 0.9952 ± 0.0018; affine under-shoot (§4 item 4) | 3 seeds |
| 12 | defect slope 0.999, r 0.999 | **weakened** → 0.972 ± 0.004, r 0.9992 ± 0.0011 | 3 seeds |
| 13 | Headline: generator holds defect rate, scratch drifts 0.125–0.156 | **CUT.** Simulator and i.i.d. hold it to 0.0004, generator to 0.0033; scratch drift measured 0.1001–0.1090 (max dev 0.0090), not 0.125–0.156. Replacement claim: *generator takes the target statistic as input; simulator exposes only a proxy that must be inverted by search* (sim Moran's I 0.090 → 0.590 across its parameter). | 3 pre / 2 scr |
| 14–15 | seed table / survivors | **weakened** — n=3/2, ad-hoc screen, p floor 0.10; n=3/3 exact test failed | 3 / 2 |
| — | convergence-speed | **CUT** (`seeds.convergence_claim_survives = false`) | 3 / 2 |
| — | "Clustering changes how schemes perform" | **backed within-scheme** at dr 0.05 (both) and dr 0.10 (fault-aware slope, both paired Δ); **not backed between schemes** (diff-of-diffs n.s.) | 12 repeats |
| — | Generator covers shapes the simulator cannot | **CUT** (0/6, §2c) | 300 / 97 maps |
| — | Clustering survives tiling to the layer | **backed** (96.3–98.5% range retained) | 20 assemblies |
| — | 9%/1.75% split is measured | **backed** with Chen et al. DATE 2017 | — |
| — | FiLM causes the conditioning gain | **cannot be claimed** (confounded) | 1 |
| — | Limitation "n is small: three pretrained, two scratch" | still true on disk — a third scratch checkpoint exists but was never evaluated | — |

---

## 8. Anything that changed since 30 Sep

**Nothing on disk is dated after 30 Sep 07:31.** Failures, partials and discoveries from 28–30 Sep not
covered above:

1. **n=3/3 seed aggregation crashed (OOM)** on the local 4 GB GPU, 30 Sep 07:12–07:31. The third
   scratch checkpoint (`checkpoints/seed_scr_2/`, 40 epochs) exists and is unevaluated.
2. **Contradictory records of seed_scr_2:** `CONSOLIDATION_30SEP.md` (05:44) says "never started";
   `ARENA_REVIEW.md` (06:47) says it "completed on the remote A40"; the checkpoint dir is local, created
   05:53. Two dead dirs remain: `seed_scr_2_crashed` (1 epoch), `seed_scr_2_partial_killed` (3 epochs).
3. **dr 0.10 pilot arrays lost** (overwritten by dr 0.05). Report text is the only record. Filename bug fixed.
4. **The 28 Sep independence script printed a conclusion its own table refutes** ("simulator defect rate
   moves"). Headline claim 13 cut as a result (§7).
5. **Reviews (30 Sep):** three independent reviewers (opus/sonnet/fable) each scored **5/10**,
   borderline/weak reject. Shared objections: harness failed its only external check (Yadav, +34 pts at
   20%); pretraining unsupported; downstream shows fault physics, not that *this generator* was needed;
   clustering does not change scheme ranking. Listed out-of-scope limitations: silicon calibration, Yadav
   divergence, ≥5 seeds, FiLM-only ablation, cluster-aware tiling, **correlated differential-pair faults**
   (pair arrays get independent maps — direction of bias unknown), second mitigation, wafer pattern fidelity.
6. **Reviewer recommendations not executed:** #5 argue paired design cancels harness bias (writing only),
   #7 rank-trend statistic (NOT MEASURED), #8 feature table vs Yadav/Vatti (not on disk), #9 state one
   mitigation tested (writing only).
7. **Task C (fresh-eyes draft read) blocked** — no draft exists.
8. **Uncommitted work** in four files (see header). `CLAUDECODE_REVIEW_FIXES.md`,
   `CLAUDECODE_REVIEWER_AUDIT.md` and `CLAUDECODE_FINAL_GAPS.md` are referenced but absent.
9. **`PILOT_REPORT.md` holds both runs back to back** (dr 0.10 from line 1, dr 0.05 from line 64) — read
   with care; `PILOT_REPORT_dr010.md` is the clean dr 0.10 copy.
