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
