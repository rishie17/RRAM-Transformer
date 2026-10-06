
## Run 2026-09-21 23:05 (commit af7c07244b)

MNIST: 60000 train / 10000 test

### Step 4 — networks
- MLP 784-200-10 clean accuracy: **97.88%**
- Yadav 784x10 binary clean accuracy: **88.32%** (he reports 90.65%)

### Step 6 — validation gate (Yadav Net1/C2, uniform faults, SA1:SA0 8:2)
| fault rate | floor acc | Yadav Table 4 | recovery | his Fig 8 |
|---|---|---|---|---|
| 5% | 9.80% | 84.65% | 0.0% | 99.5% |
| 10% | 9.80% | 69.59% | 0.0% | 98.6% |
| 15% | 9.80% | 53.15% | 0.0% | 96.0% |
| 20% | 9.80% | 42.84% | 0.0% | 95.1% |

Floor degrades monotonically with fault rate: **PASS**
Bar is directional agreement, not matching his numbers.

### Step 7 — pilot grid (MLP, defect rate 0.1)
| bank | requested clustering | floor acc | yadav acc | recovery |
|---|---|---|---|---|
| gen_dr0.1_cl0.0 | 0.0 | 60.13 ± 1.63 | 61.34 | 3.2% |
| gen_dr0.1_cl0.1 | 0.1 | 63.05 ± 5.92 | 61.89 | -3.3% |
| gen_dr0.1_cl0.2 | 0.2 | 65.69 ± 6.06 | 65.03 | -2.1% |
| gen_dr0.1_cl0.3 | 0.3 | 56.38 ± 7.55 | 62.59 | 15.0% |
| gen_dr0.1_cl0.4 | 0.4 | 52.88 ± 7.19 | 58.16 | 11.7% |
| iid_dr0.1 | — | 66.35 ± 3.96 | 63.94 | -7.7% |
| sim_dr0.1 | — | 40.17 ± 20.21 | 41.72 | 2.7% |

Spearman rho of recovery vs requested clustering: **0.600** (p=0.285, n=5)

Clean MLP accuracy 97.88%. Recovery is unstable when clean-faulty is small; check the floor column before reading it.

---

## CORRECTIONS (added after review)

### Step 6 validation gate is VOID — harness bug, not a physics result

Floor accuracy is 9.80% (chance) at every fault rate, where Yadav reports
84.65% at 5%. Cause: `Yadav.forward` calls `self.binary()`, which re-derives the
binary weights from `self.fc.weight` using a fresh per-row quantile. Writing
faulty conductances into `fc.weight` therefore gets **re-binarised on the next
forward pass**, which restores a clean 60/40 split and erases the injected
faults — then the un-trained-for input distribution collapses the net to chance.

The "Floor degrades monotonically: PASS" line is also a false pass: the check
was `b <= a + 1`, which is satisfied by a flat 9.80 / 9.80 / 9.80 / 9.80.

**Fix:** the Yadav net must evaluate with the faulty binary matrix directly
rather than re-binarising — cache the binarised weights as a buffer and let the
harness overwrite that, or add an `eval_with_matrix` path. Until then Step 6
tells us nothing, and the harness is unvalidated.

### Step 7 shows the expected direction but is not significant

Spearman rho 0.600, **p = 0.285, n = 5** with 3 repeats over 40-map banks. That
is not a result. Floor accuracy does fall from 60.1% (clustering 0.0) to 52.9%
(clustering 0.4), which is the expected direction — clustered damage hurts more
than scattered damage at identical defect rate — but the sweep is not monotonic
(63.1 and 65.7 at 0.1 and 0.2) and per-cell std is 6-7 points.

The simulator bank's floor accuracy is 40.2% ± 20.2 — a std half the size of the
mean, reflecting that its maps vary wildly in clustering with no way to hold it
fixed.

**To turn this into a result:** more repeats (10+), larger banks, and the KV
cache that makes both affordable. The tile-seam artefact in ASSUMPTIONS.md also
biases against the effect, so the true trend may be stronger than measured.
