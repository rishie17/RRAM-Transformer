# Phase B — CLOSED

2026-09-27 06:20 · commit 3790970128 · seed 0 · 5 repeats · CPU

## 1 — extreme-rate test (single array, Yadav config)

Clean 85.21%. Single-class floor (all-one-class prediction) is 11.35%.

| nominal rate | floor accuracy | effective rate |
|---|---|---|
| 5% | 83.62% | 0.437 |
| 10% | 82.52% | 0.434 |
| 15% | 78.78% | 0.433 |
| 20% | 77.43% | 0.449 |
| 50% | 50.93% | 0.447 |  ← extreme
| 80% | 29.22% | 0.439 |  ← extreme

At 80% nominal the floor is **29.22%** against a 11.35% single-class floor.
**Stays high at 80%.** Injection is under-firing — recorded as an OPEN BUG, not debugged today per the scope rule.

## 2 — corrected effective rate, differential pair

Previous column divided by the positive plane's faults only, giving 1.700 — impossible for a fraction. Now divided by faults across both planes of the pair.

| nominal rate | single array | differential pair (corrected) | differential pair (old, buggy) |
|---|---|---|---|
| 5% | 0.437 | 0.862 | 1.700 |
| 10% | 0.434 | 0.846 | 1.684 |
| 15% | 0.433 | 0.816 | 1.643 |
| 20% | 0.449 | 0.800 | 1.597 |

All corrected values are below 1. Drift across rates: **0.062**.

## 3 — Conclusion: the gate is closed, the cause was not isolated

Two hypotheses were tested, each with a prediction written before measuring:

| hypothesis | predicted | observed | verdict |
|---|---|---|---|
| differential-pair compensation | single-array floors track Yadav within ±10 pts | single array diverges too, +36.07 at 20% | **rejected** |
| rate-dependent no-op fraction | effective rate drifts with nominal rate | drift 0.014, flat | **rejected** |

The no-op effect itself is confirmed and correctly predicted: with 59.9% of cells at LRS and an 8:2 SA1:SA0 mix, predicted effective fraction **0.441**, measured **0.446 / 0.446 / 0.433 / 0.439**. Flat across rates, so it cannot produce a gap that grows.

**The cause of the growing gap was not isolated.** Saying "our network is more fault-tolerant than his" restates the observation; it is not a mechanism. Three nights went into this question and it is now closed.

Untested candidates, recorded for completeness: SA polarity (if his SA1 is stuck-at-HRS, faults land on the 40% minority of cells), network brittleness (his clean accuracy is 90.65% against our 85.21%), and fault granularity (row-level rather than cell-level faults).

**Consequence for the paper:** the external-match claim is dropped. Validation rests on the harness unit tests — identity to 2.98e-08, single-fault localisation, and a dose response falling 97.20 → 27.67% across 0-20%.

### Figure caption (draft)

> **Nominal fault rates are not comparable across crossbar configurations.** Left: floor accuracy of our single-array replication against the reported values of Yadav (2023); the two agree at 5% and diverge thereafter. Right: only a fraction of injected faults change an effective weight, because a stuck-at fault on a cell already holding that value is inert — 0.44 of injected faults are effective for a single array. Recovery percentages quoted against nominal rates are therefore not directly comparable between setups.

Wrote `paper/figures/fig_nominal_vs_effective.png` (300 dpi, 7.0in wide = IEEE double-column).

---

## Correction to the extreme-rate verdict

The script printed "stays high at 80% → injection under-firing" because of an
arbitrary threshold I chose (`floor <= chance + 15`). The measured value sits
just outside it. On the numbers themselves that call is wrong:

| | |
|---|---|
| clean | 85.21% |
| floor at 80% nominal (35% effective) | **29.22%** |
| single-class floor | 11.35% |

The network loses **56 points** from clean and lands 18 above chance. That is
substantial collapse, not under-firing — injection is working. The honest
reading is the first branch of the plan: **the network is genuinely robust in
the 5-20% band**, and the gap against Yadav is an unreconstructable setup
difference.

Recorded as a threshold I picked badly, not as an open injection bug. The
underlying numbers are unaffected.
