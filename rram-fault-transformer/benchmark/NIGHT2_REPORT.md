
## Step 4 — validation gate, 2026-09-22 05:40 (commit 29a75f8dc8, seed 0, repeats 5)

Yadav 784x10 binary, clean accuracy **86.97%** (he reports 90.65%); 59.9% of cells at R_LRS (he says ~60%)
Faults are injected into the DEPLOYED binary conductance array. The Night 1 gate injected into `fc.weight` after clipping it non-negative, which left 68.5% of each row at zero, put the per-row 40% quantile at 0.0, and binarised every cell to 1 — all ten classes then scored the same pixel sum and the net answered 0 for everything (9.80%).

| fault rate | floor | his Table 4 | Δ | recovery | his Fig 8 | Δ |
|---|---|---|---|---|---|---|
| 5% | 85.14% ± 0.34 | 84.65% | +0.49 | 35.5% ± 37.0 | 99.5% | -64.0 |
| 10% | 83.50% ± 1.25 | 69.59% | +13.91 | -25.5% ± 66.6 | 98.6% | -124.1 |
| 15% | 80.62% ± 2.22 | 53.15% | +27.47 | -28.8% ± 54.2 | 96.0% | -124.8 |
| 20% | 77.06% ± 3.50 | 42.84% | +34.22 | 18.4% ± 24.1 | 95.1% | -76.7 |

- **FAIL** floor within ±10 pts of Table 4 — [85.14, 83.5, 80.62, 77.06]
- **PASS** floor strictly declining — [85.14, 83.5, 80.62, 77.06]
- **FAIL** recovery within ±5 pts of Fig 8 — [35.5, -25.5, -28.8, 18.4]
- **FAIL** recovery declining — [35.5, -25.5, -28.8, 18.4]
- **PASS** non-degenerate (rule 2) — floor std 3.07 pts

**GATE: FAIL**
Per spec: exclude the Yadav scheme from the pilot, run the other schemes, report the numbers, do not tune toward his values.

### Why the gate fails — fault-rate definitions differ, harness is sound

Predicted before measuring (rule 3): an SA1 fault forces a cell to LRS, so it
does nothing to a cell already at LRS; likewise SA0 on a cell already at HRS.
With 80% of faults SA1 and ~60% of cells at LRS, the expected no-op fraction is
`0.8*0.6 + 0.2*0.4 = 0.56`.

Measured: **55.9%** of injected faults at 5%, **57.0%** at 20%, change no cell.

So our nominal 20% fault rate perturbs only ~8.6% of cells. That is why our
floor declines from 85.1% to 77.1% where Yadav's declines from 84.65% to 42.84%.
The harness is behaving correctly — a cell stuck at the value it already held is
genuinely harmless — but **our fault rate and his are not the same quantity**.
Ours counts faults injected; his degradation implies faults that manifest.

This is a definitional mismatch with the reference, not a bug, and it cannot be
fixed by tuning. Options, none taken tonight: report both nominal and effective
rates everywhere, or redefine the injection to sample only cells the fault would
actually change and state the deviation.

The recovery column is separately unusable: at 5% faults the clean-faulty gap is
under 2 points, so recovery = (after-faulty)/(clean-faulty) divides by noise —
hence ±37 to ±67 point standard deviations and negative values. The spec's own
flag for "clean - faulty < 2 points" applies to every row here.

**Consequence per spec:** the Yadav scheme is excluded from the pilot. Floor and
fault-aware training remain.

### Additional defect found

`deploy()` stored `binary()`'s straight-through value `w + (b - w).detach()`,
which cancels only to float precision and left ~6.7% of the deployed array at
neither exactly 0 nor exactly 1 (53.2% at 1, 40.1% at 0). Now fixed to store the
hard threshold. The gate numbers above predate this fix.

### Step 1 — throughput (finally measured properly)

One `generate()` call per batch size, 1024 sequential steps each:

| batch | wall s | maps/s | peak GB |
|---|---|---|---|
| **1** | 11.8 | **0.084** | 0.20 |
| 8 | 247.2 | 0.032 | 1.25 |
| 32 | 1828.8 | 0.017 | 4.85 |
| 64 | — | AcceleratorError | — |

**Batching makes throughput worse on this GPU.** Batch 32 peaks at 4.85 GB on a
4.29 GB card and thrashes host memory; batch 8 is already 2.6x slower per map
than batch 1. Batch 1 is optimal at 0.084 maps/s.

Two earlier claims were wrong and are corrected here. The Night 1 banks were
built at batch 8 — the slowest setting tried — and the "~100 hours for Step 5"
figure extrapolated from that. The follow-up guess that a larger batch would fix
it was also wrong, in the opposite direction.

**Corrected projection: 7,200 maps at batch 1 is ~24 hours.** Step 5 is feasible
without a KV cache, so the cache is a speedup, not a blocker. It would still
help a great deal — the uncached path recomputes full attention every step, so
cost grows with position — but it is no longer on the critical path.

KV cache status: **not attempted** on either night. Night 1 deprioritised it
behind the banks; Night 2 spent its budget on Steps 0-4.

### Step 5 — launched
9 clustering levels {0.00 … 0.40} x 2 defect rates x 400 maps, batch 1.
Night 1's 40-map banks preserved at `benchmark/banks_night1_40/`.
