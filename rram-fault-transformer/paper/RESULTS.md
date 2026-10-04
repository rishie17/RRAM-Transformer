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

## Knob and seed claims (re-measured 28 Sep – 4 Oct)

| # | claim | key | status |
|---|---|---|---|
| 11 | Clustering knob tracks at slope **0.879 ± 0.024**, r **0.9952 ± 0.0018** (3 seeds). Affine, not proportional: over-delivers at 0 (0.030), under-delivers at 0.40 (0.380); inverse calibration `request = 1.135·target − 0.027`, residual max 0.0088. The earlier 0.903 was a single checkpoint selected on a clustering probe — do not quote it. | `knob.clustering_slope`, `knob.clustering_corr`, `knob.inverse_calibration` | ✅ weakened |
| 12 | Defect-rate knob tracks at slope **0.972 ± 0.004**, r **0.9992 ± 0.0011** (3 seeds) | `knob.defect_slope`, `knob.defect_corr` | ✅ weakened |
| 14 | Pretrained vs scratch table, n = 3/3, exact permutation p | `seeds.table` | ✅ (see below) |
| 15 | Gaps reaching one-sided p ≤ 0.05 | `seeds.gaps_p_le_0.05` | ✅ (see below) |

Claim 13 (headline: "defect rate stays within 0.004 while clustering sweeps; scratch drifts
0.125–0.156") is **deleted** — see *Explicitly NOT claimed*.

## Seed results — gate (b), n = 3 / 3, exact permutation test

Run 2026-10-04 on the A40 (`sprint/GATE_B.md`). Same probe as 27 Sep (`metrics_for`, 3 samples
per clustering level, `rram_finetune_v2.pkl`); third scratch seed now included. Test: all
C(6,3) = 20 splits, one-sided in a direction fixed before the run ("pretrained better"),
minimum achievable p = 0.05. No multiple-comparison correction — 7 tests at the p floor.

| metric | pretrained (n=3) | scratch (n=3) | better arm | p one-sided | p ≤ 0.05 |
|---|---|---|---|---|---|
| **defect-rate error** | 0.0031 ± 0.0018 | 0.0075 ± 0.0029 | pre | **0.050** | ✅ |
| **coupling adjacency** | 0.9972 ± 0.0049 | 0.9046 ± 0.0159 | pre | **0.050** | ✅ |
| clustering correlation | 0.9934 ± 0.0073 | 0.9925 ± 0.0033 | pre | 0.400 | ❌ |
| clustering slope (vs 1.0) | 0.8935 ± 0.0461 | 0.8365 ± 0.0673 | pre | 0.150 | ❌ |
| fault-type TV | 0.0592 ± 0.0222 | 0.0453 ± 0.0047 | scratch | 0.800 | ❌ |
| SA1:SA0 (vs 5.17) | 5.78 ± 2.49 | 4.09 ± 0.34 | scratch | 1.000 | ❌ |
| epochs to stop | 27.7 ± 11.6 | 36.7 ± 4.2 | pre | 0.200 | ❌ |

- **Coupling adjacency survives** (p = 0.050, the floor): every pretrained seed exceeds every scratch seed.
- **Defect-rate error now survives** (p = 0.050); at n = 3/2 it did not.
- **Clustering correlation no longer survives** (p = 0.40); it passed the old 2× s.d. screen.
- Both survivors sit exactly at the minimum achievable p. **Under any correction for 7 tests, none survive.**
- Re-evaluating the same five 27 Sep checkpoints gave different values (sampling is unseeded,
  15 maps per checkpoint), so evaluation noise is part of the per-seed spread.
- Convergence-speed claim: ±1 s.d. intervals overlap → **dropped** (`seeds.convergence_claim_survives = false`).

## Explicitly NOT claimed

Tested and failed. Each is recorded so it is not reintroduced by accident.

| claim | why it is cut | evidence |
|---|---|---|
| Pretraining transfers clustering ability | Artefact of a simulator that produced almost no clustered maps (mean Moran's I 0.097). Widened to 0.328 and the from-scratch control matched or beat it (slope 1.031 vs 0.907). | `RETROSPECTIVE.md` §4.1 |
| Coupling adjacency 0.95 vs 0.51 | The early-stopping probe was blind to coupling, so the control was cut off before it had reason to learn bridges. Fairly stopped it reaches 0.859. | `RETROSPECTIVE.md` §4.2 |
| Generated maps are more realistic than simulated ones | Against a per-map-fitted simulator the model leads on 4 of 7 higher-order statistics — a tie. | `RETROSPECTIVE.md` §4.3 |
| The model reproduces wafer defect patterns | Flat radial profile in all eight pattern classes; 0.207 in the innermost ring against a real 0.801 for Center. | `RETROSPECTIVE.md` §4.4 |
| Our harness reproduces Yadav's published floors | Matches at 5% (+0.49), diverges to +34 at 20%. Cause not isolated after three nights; gate closed. | `sprint/PHASEB_CLOSED.md` |
| Pretrained converges faster than scratch | Stopping epochs 40/17/26 vs 38/40/32; ±1 s.d. intervals overlap, exact p = 0.20. | `seeds.convergence_claim_survives` = false |
| Generator holds defect rate while the simulator cannot (old claim 13) | Simulator and i.i.d. hold it to 0.0004, generator to 0.0033; scratch drift measured 0.1001–0.1090, not 0.125–0.156. Defensible replacement: the generator takes the target Moran's I as input; the simulator exposes only a proxy (Moran's I 0.090 → 0.590 across its parameter) that must be inverted by search. | `independence.*` |
| Generator covers cluster shapes the simulator cannot | Broader spread on 0/6 shape statistics at matched defect rate and Moran's I. | `coverage.matched_shape_stats` |
| FiLM causes the conditioning gain | FiLM and the on-disc relabel changed in the same revision; no separating run. | `sprint/REVIEW_FIXES.md` Task 5 |
| Clustering changes the ranking between schemes | Difference-of-differences CI includes 0 at both defect rates. | `pilot.stats` |

## Downstream and review-fix claims (30 Sep)

| claim | status | key |
|---|---|---|
| Clustering lowers accuracy within each scheme | ✅ dr 0.05: floor slope −23.00 [−32.30, −14.27], fault-aware −7.42 [−11.52, −4.01]. dr 0.10: fault-aware slope and both paired Δ exclude 0; floor slope does not. dr 0.10 arrays lost — text only. Slopes are per unit **per-map** Moran's I. | `pilot.stats` (dr 0.05 only) |
| Requested clustering survives tiling into the layer | ✅ 96.3–98.5% of the per-map range retained after tiling and the differential pair | `tiling.effective_morans` |
| 9.04% / 1.75% stuck-at split is measured | ✅ Chen et al., DATE 2017 | — |
| Clustering holds over effective (non-inert) faults only | ✅ 97.2% of range retained | `forensics.morans_effective_only` |

---

## Standing limitations for the paper

1. **All RRAM data is self-generated.** Every RRAM number traces to
   `data/generator.py`, calibrated to published stuck-at ratios but never
   validated against measured silicon. The wafer maps are the only real-fab
   data in the pipeline.
2. **Nominal fault rates are not comparable across setups** (claims 6–8). This
   is itself a contribution and is the subject of `fig_nominal_vs_effective`.
3. **n is small.** Three pretrained seeds, three scratch; the smallest achievable p is 0.05.
