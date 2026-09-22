# Claude Code — Benchmark, Night 2 (make the harness trustworthy, then rerun)

**Night 1 status**
- PASS: Step 2 acceptance. Generator holds defect rate (0.1007–0.1011) while Moran's I goes
  0.021 → 0.371. Simulator pinned at 0.384, i.i.d. at 0.006. This result stands.
- VOID: validation gate. Floor accuracy 9.80% at every fault rate. 9.80% = MNIST's class-0 share
  (980/10000) → the model predicted "0" for everything → weights collapsed. The Night 1 diagnosis
  ("re-binarisation erased the faults") contradicts this: erased faults would give ~90% clean
  accuracy, not chance. The real root cause is still unknown.
- UNVERIFIED: the harness has never been shown to reproduce clean accuracy, for any network.
- DEVIATION (unreported in spec terms): banks built with 40 maps/condition, not 500. The MLP's first
  layer needs ~350 tile maps per draw, so repeats reused the same maps and weren't independent.
- INCOMPLETE: pilot reports only the floor. Yadav results are invalid (broken path). Fault-aware
  results absent. KV cache status not reported.

## Anti-self-deception rules (new — apply to everything tonight)
1. **Every deviation from this spec goes at the TOP of the report**, with the reason. Silence = none.
2. **No check may pass on degenerate output.** Any test must FAIL if: accuracy is at chance or at a
   single class's frequency (MNIST test: any value in 9.5–11.5%), values are identical/near-identical
   across conditions (std < 0.1 points), or any NaN/inf appears.
3. **A diagnosis must predict its symptom.** Before claiming a root cause, write what that cause
   would produce, then check the actual output matches. If it doesn't, the diagnosis is wrong.
4. **Never print PASS without the numbers next to it.**

Guardrails from Night 1 still apply: archive first, never overwrite, don't modify the generator,
don't tune schemes toward an effect, log assumptions in `benchmark/ASSUMPTIONS.md`, one GPU job at a
time, write the report incrementally to `benchmark/NIGHT2_REPORT.md`, log seeds + commit hash.

**Priority if time runs short:** Steps 0–3 > Step 4 > Step 5 > Step 6 > Step 7 > Step 8.

---

## Step 0 — Archive
Copy all Night 1 benchmark outputs (banks, networks, reports, figures) → `archive/night1/`.

## Step 1 — KV cache: report, then finish
- First, state plainly what happened in Night 1 Step 1b: attempted? equivalence check passed/failed
  (with the max logit diff)? maps/sec for each path?
- If it isn't done and verified: retry, timebox 3h, same mandatory equivalence check (fp32 logits
  max abs diff < 1e-4 at positions 1/100/512/1023, plus matching defect-rate and Moran's I on ~200
  maps). If it still fails, use batched uncached at the largest batch that fits.
- Report maps/sec and the projected time to build Step 5's banks. This decides bank size.

## Step 2 — Harness unit tests (`tests/test_harness.py`) — ALL must pass before Steps 4–6
Run for both the MLP 784-200-10 and Yadav's binary 784×10 network.
a. **Identity:** all-healthy maps → effective weights equal the deployed weights (max abs diff
   < 1e-6) and accuracy EXACTLY equals clean accuracy on the same eval set.
b. **Round trip:** weight → conductance → weight is exact for healthy cells, both arrays of the
   differential pair.
c. **Single fault:** one SA1 at a known (layer, tile, row, col) → exactly one effective weight
   changes, to the expected Gmax-derived value. Same for SA0 (→ Gmin). Also one coupling pair →
   exactly the two expected cells change.
d. **Dose response:** uniform i.i.d. faults at 0 / 2 / 5 / 10 / 20% → accuracy at 0% equals clean;
   accuracy is non-increasing (within 1 point) across rates; total drop 0% → 20% is at least 10
   points; values are not all equal. Must FAIL on a flat line.
e. **Degenerate guard:** the harness itself raises if an evaluation returns chance/single-class
   accuracy (rule 2), so no later step can silently consume a broken result.

## Step 3 — Real root cause + Yadav fix
- Find the actual cause of the 9.80%. Show the evidence (e.g. the unique values of the effective
  weight matrix after injection, before vs after the forward pass). Check it against rule 3.
- Fix the Yadav path so the **deployed binary conductance array is computed once from the trained
  weights and stored**; the harness writes faults into that array; forward uses it and never
  re-derives weights from `fc.weight`.
- Audit the MLP path for the same pattern: any quantisation, clipping, or weight re-derivation
  inside `forward` that could overwrite injected faults.
- Rerun all Step 2 tests.

## Step 4 — Validation gate (rerun)
Yadav's setting, uniform random faults on the full 784×10 array (no tiling), SA1:SA0 = 8:2 (his C2),
at 5/10/15/20%.
- **Floor accuracy vs his Table 4:** 84.65 / 69.59 / 53.15 / 42.84%. Pass: each within ±10 points,
  and declining.
- **Loss recovery vs his Fig. 8:** 99.5 / 98.6 / 96.0 / 95.1%. Pass: each within ±5 points, and
  declining. Recovery = (after − faulty) / (clean − faulty); log that his paper doesn't define it.
- If the gate fails: exclude the Yadav scheme from Step 6, still run the other schemes, and report
  the numbers. Do not tune toward his values.

## Step 5 — Rebuild banks at proper size
- Clustering levels: **9** → {0.00, 0.05, …, 0.40}. Defect rates {0.05, 0.10}.
- **Target 500 maps/condition; hard minimum 400** (must exceed the ~350 tiles drawn per MLP instance).
  If throughput can't reach 400, report it and stop at this step rather than run an unsound pilot.
- i.i.d. bank: fault-type mix matched per condition to what the generator bank actually produced.
- Simulator bank: default params, same defect rates.
- Re-run the Step 2 (Night 1) acceptance on the new generator banks and report the full table.

## Step 6 — Pilot rerun, paired design (MLP/MNIST)
- Schemes: floor · Yadav (only if Step 4 passed) · fault-aware training (ONE network per defect rate,
  trained on i.i.d. faults, evaluated on all banks).
- **Paired design:** for repeat r, fix the network instance and tile positions and seed; across
  conditions, only the bank changes. Within one network instance, draw maps WITHOUT replacement.
- **10 repeats** minimum (more if cheap — MLP eval is fast).
- Report, per scheme and defect rate: clean, faulty, after-scheme accuracies and recovery (flag cells
  where clean − faulty < 2 points).
- **Statistics:** (1) slope of accuracy vs produced Moran's I, fitted on all repeat-level points, with
  a 95% bootstrap CI (resample repeats, 2000 resamples); (2) paired difference clustering 0.40 vs 0.00
  with a 95% bootstrap CI. State whether each CI excludes zero. Drop Spearman over level means.
- Include i.i.d. and simulator as reference points.
- Figure `benchmark/pilot2_accuracy_vs_clustering.png` with CI bands, one line per scheme.

## Step 7 — Night 1 Step 7b, if it didn't run
State whether it ran. If not: simulator clustering-parameter sweep at fixed defect 0.10 (does its
defect rate drift?) and matched-statistics shape coverage (blob count/size/elongation, row- vs
column-wise Moran's I). Same outputs as specified in Night 1.

## Step 8 — Test the tile-seam claim
Night 1 claimed seams bias AGAINST the clustering effect. Measure it: for each generator bank,
compare mean per-tile Moran's I with Moran's I of the assembled layer mosaic. Report the gap per
clustering level. Only then may the claim be used.

## Morning report (`benchmark/NIGHT2_REPORT.md`)
1. Deviations from spec (mandatory first section). 2. KV cache status + throughput. 3. Harness test
results with numbers. 4. Root cause of the 9.80%, with evidence. 5. Validation gate table vs Yadav.
6. Bank stats + acceptance table. 7. Pilot table, slopes and paired differences with CIs, figure.
8. Steps 7–8 results. 9. Anything that looked off.
