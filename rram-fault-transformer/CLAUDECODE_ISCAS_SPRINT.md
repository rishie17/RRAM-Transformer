# Claude Code — ISCAS Sprint (23 Sep → 11 Oct)

**Target:** IEEE ISCAS 2027, Bordeaux. Deadline 13 Oct; we submit **11 Oct**. 4 pages + 1 reference page.
**Paper = the controllable generator + ablations.** The downstream benchmark is an UPGRADE that ships
only if it lands by the freeze. We always have a paper.
**Freeze: 30 Sep.** After that: no new experiments, no retrains (except seeds already queued), figures
and text only.

Terminology: **generator** = trained transformer; **simulator** = `generator.py`.

## Standing rules
1. **Deviations from this plan go at the TOP of every daily report**, with reasons. Silence = none.
2. **No check passes on degenerate output.** Fail on chance/single-class accuracy (MNIST 9.5–11.5%),
   near-identical values across conditions (std < 0.1 pts), NaN/inf.
3. **A diagnosis must predict its symptom.** Write what the cause would produce, check it matches.
4. **Never print PASS without the numbers.**
5. **Single source of truth:** every number that could enter the paper is written to
   `paper/NUMBERS.json` by the script that computed it. Figures and tables read from it. No number is
   ever typed by hand. (The DEMO.md error came from exactly this.)
6. **Every figure is produced by a script in `paper/figures/`**, re-runnable from NUMBERS.json + banks.
7. Daily report → `sprint/DAY_<n>_<date>.md`, written incrementally. Archive before overwriting anything.
8. Log seed + git commit next to every artifact. One GPU job at a time.
9. **Gates marked [HUMAN GATE] stop and wait for Rishie/advisor sign-off.** Everything else: proceed.

---

## Phase A — Throughput & scoping (Day 1, today) [HUMAN GATE at end]
1. **Throughput table:** batch ∈ {1, 8, 32, 64, 128, 256}, one `generate()` call each, clean GPU (no
   concurrent jobs, no broken exception handlers). Report wall time, maps/s, peak VRAM, OOM point.
2. Compute projected build time for the full bank set: 9 clustering × 2 defect × 500 maps = 9,000.
3. **[HUMAN GATE]** Report the table + projection. Scope decision:
   - Banks buildable in ≤ 14h → full plan, downstream is IN.
   - 14–30h → cut to 400/condition and defect 0.10 only.
   - > 30h → attempt KV cache (timebox 4h, mandatory fp32 logit equivalence < 1e-4); if it fails,
     downstream is OUT and the paper is controllability-only. Say so plainly.
4. On sign-off: launch bank build overnight. Then queue **3 seeds × pretrained fine-tune** and
   **3 seeds × scratch** (fixes n=1 on the main table). Banks first, seeds after.

## Phase B — Resolve the validation gate (Days 2–3) [HUMAN GATE at end]
Our floors match Yadav at 5% (+0.49) but diverge to +34 at 20%. A constant 56% no-op rate cannot
produce a gap that grows with fault rate. Find the real cause.
1. **Decisive experiment:** run our harness in Yadav's exact configuration — **single array, no
   differential pair**, his binary weights, his LRS fraction — at 5/10/15/20%. If floors now match,
   the cause is differential-pair compensation. Report both configurations side by side.
2. **Effective fault rate:** fraction of injected faults that actually change an effective weight, per
   rate, for (a) our MLP setup, (b) Yadav's single-array setup. Compare against the predicted 56%.
3. Report our network's actual LRS/HRS fraction vs his ~60%.
4. **[HUMAN GATE]** Present the cause with evidence. If confirmed, **nominal vs effective fault rate**
   becomes a paper contribution: recovery percentages aren't comparable across setups because nominal
   rates count faults that do nothing. Produce `fig_nominal_vs_effective`.

## Phase C — Powered pilot (Days 3–5) [HUMAN GATE at end]
Only after Phase B and with the rebuilt banks.
- Schemes: **floor** · **Yadav grouping** (config from Phase B) · **fault-aware training** (ONE network
  per defect rate, trained on i.i.d. faults, evaluated on every bank).
- 9 clustering levels × defect {0.05, 0.10}. **Paired design:** per repeat, fix network instance, tile
  positions and seed; only the bank changes. Draw maps without replacement within a draw.
- **≥ 10 repeats** (more if cheap).
- Report clean / faulty / after-scheme accuracy and recovery; flag cells where clean − faulty < 2 pts.
- **Statistics:** slope of accuracy vs *produced* Moran's I fitted on repeat-level points with 95%
  bootstrap CI (2,000 resamples over repeats); paired difference 0.40 vs 0.00 with 95% CI. State
  whether each CI excludes zero. No Spearman over level means.
- i.i.d. and simulator as reference points.
- **[HUMAN GATE]** Present the result. **A clean null is a valid outcome** — report it as one and the
  paper stays controllability-first. Do not hunt for a positive by changing conditions.

## Phase D — Supporting results (Days 5–7)
1. **Control head-to-head:** sweep the simulator's clustering parameter at fixed requested defect 0.10;
   does its defect rate drift while the generator's holds? → `fig_control_vs_simulator`.
2. **Shape coverage at matched statistics:** within bins matched on produced defect rate AND Moran's I,
   compare blob count/size/elongation and row- vs column-wise Moran's I, generator vs simulator.
3. **Tile-seam claim:** mean per-tile Moran's I vs mosaic Moran's I per clustering level. Only after
   measuring may the claim be used.
4. **Vatti's hierarchical pipeline:** if his code arrives, wire it in as a fourth scheme and rerun
   Phase C for it only. If it hasn't arrived by **28 Sep**, drop it and note it.

## Phase E — Paper assets (Days 7–9)
1. **3-seed table:** pretrained vs scratch, mean ± std on every metric, including the coupling-adjacency
   gap (1.000 vs 0.859) that currently has no error bars.
2. **Four figures max**, publication quality, colourblind-safe, ≥ 8pt at column width, each with a
   draft caption: (i) architecture + FiLM, (ii) knob tracking, (iii) **knob independence** — defect
   rate flat while Moran's I sweeps (the headline), (iv) downstream sweep *or*, if Phase C is null,
   coverage-vs-simulator.
3. **LaTeX tables** generated from NUMBERS.json.
4. `paper/RESULTS.md`: every claim the paper will make, each with the NUMBERS.json key backing it.
   Any claim without a key gets cut.

## Phase F — Freeze (30 Sep onward)
Experiments stop. Only: figure regeneration, table formatting, and answering reviewer questions from
Rishie/advisor. Any new experiment request after this date must be refused with a pointer to this line.

---

## Fallback ladder (decide fast, don't drift)
- Throughput poor → smaller banks → defect 0.10 only → controllability-only paper.
- Phase B unresolved → report floors for both configurations, drop the external-match claim, keep the
  harness unit tests as validation evidence.
- Phase C null → paper is controllability + ablations + coverage; the null becomes an honest finding.
- Vatti's code late → three schemes instead of four.

## Do NOT
- No architecture changes, no new model variants, no new datasets, no retrains beyond the queued seeds.
- Don't tune any scheme toward a desired result.
- Don't write paper prose — Rishie and the advisor write it; produce numbers, figures, tables, captions.
- Don't start anything not in this plan without asking.
