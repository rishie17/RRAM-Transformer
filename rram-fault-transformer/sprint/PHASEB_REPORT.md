
# Phase B — validation gate cause

2026-09-26 15:37 · commit 3790970128 · seed 0 · 5 repeats · device CPU

## B3 — LRS fraction
- Our Yadav network: **59.9%** of cells at LRS (he reports ~60%)
- Clean accuracy: **85.21%** (he reports 90.65%)
- MLP clean accuracy: **97.72%**

## B1 — single array vs differential pair

| rate | single-array floor | our diff-pair floor | Yadav Table 4 | single Δ | diff Δ |
|---|---|---|---|---|---|
| 5% | 83.70% | 69.43% | 84.65% | -0.95 | -15.22 |
| 10% | 80.13% | 36.78% | 69.59% | +10.54 | -32.81 |
| 15% | 80.17% | 29.64% | 53.15% | +27.02 | -23.51 |
| 20% | 78.91% | 22.78% | 42.84% | +36.07 | -20.06 |

## B2 — effective fault rate (fraction of injected faults that change a weight)

| rate | single array | differential pair |
|---|---|---|
| 5% | 0.446 | 1.700 |
| 10% | 0.446 | 1.684 |
| 15% | 0.433 | 1.643 |
| 20% | 0.439 | 1.597 |

Drift across rates: single **0.014**, diff-pair **0.103**. Predicted constant is 0.56 for the single array.

## Diagnosis

- single-array gap vs Yadav: [-0.95, 10.54, 27.02, 36.07]
- diff-pair gap vs Yadav:    [-15.22, -32.81, -23.51, -20.06]

**If differential-pair compensation were the cause**, the single-array floors would track Yadav's within ±10 points while the diff-pair floors diverge. Single-array within ±10 at every rate: **NO**.

So differential-pair compensation is **not** the whole story — the single-array config diverges too. The remaining candidate is the no-op effect being rate-dependent in a way a constant 0.56 hides: see the drift figures above.

Degenerate-output guard (rule 2): **PASS** (single floors std 1.79 pts)

Wrote `paper/figures/fig_nominal_vs_effective.png`

---

## Corrections to the above

**1. The single-array effective rate MATCHES its prediction — I misread it.**
Predicted no-op fraction with 59.9% LRS and an 8:2 SA1:SA0 mix is
`0.8*0.599 + 0.2*0.401 = 0.559`, so the predicted *effective* fraction is
**0.441**. Measured: **0.446, 0.446, 0.433, 0.439**. The prediction holds to
within 0.005 and is flat across rates (drift 0.014).

That is the decisive point: **the no-op effect is real, correctly predicted, and
rate-independent — so it cannot explain a gap that grows from -0.95 to +36.07.**

**2. The differential-pair effective rate of ~1.7 is a measurement bug**, not a
finding. A fraction cannot exceed 1. `effective_rate` divides the count of
changed effective weights by the faults in the *positive* plane only, while a
differential pair injects into two planes. The true value is roughly half the
printed figure. This column should not be used until fixed.

## Where the gate question now stands

Two hypotheses tested, both rejected with numbers:

| hypothesis | prediction | result |
|---|---|---|
| differential-pair compensation | single-array floors track Yadav within ±10 | **NO** — single array diverges too (+36.07 at 20%) |
| rate-dependent no-op fraction | effective rate drifts with nominal rate | **NO** — drift 0.014, flat |

What the data does say: our single-array network degrades from 83.70% to 78.91%
across 5-20% nominal, a 4.8-point fall, where Yadav's falls 41.8 points over the
same nominal range. Our network is simply far more fault-tolerant than his.

Comparing at *effective* rather than nominal rate shrinks but does not close the
discrepancy: our 10% nominal is ~4.4% effective and scores 80.13%, against his
69.59% at 10% nominal. That supports reporting nominal and effective rates
separately, which was the point of `fig_nominal_vs_effective`.

**Remaining candidates, untested:**

1. **SA polarity.** If his SA1 means stuck at HRS rather than LRS, faults would
   land on the 40% minority of cells instead of the 60% majority, changing both
   the no-op fraction and which weights break. This is the cheapest to test and
   would flip the arithmetic.
2. **Network brittleness.** His clean accuracy is 90.65% against our 85.21% on
   the same architecture. A better-fit single layer may have less redundancy to
   lose.
3. **Fault granularity.** If his faults hit whole rows or the input side rather
   than individual cells, the same nominal rate does far more damage.

Per the sprint's fallback ladder, the honest move is to report floors for both
configurations, drop the external-match claim, and lean on the harness unit
tests as validation evidence.
