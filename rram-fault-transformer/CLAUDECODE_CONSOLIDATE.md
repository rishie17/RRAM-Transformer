# Claude Code — Consolidation day (30 Sep). No new experiments.

**State:** controllability result solid; downstream result replicated at two defect rates (7 of 8
CIs exclude zero). Experiments are finished. Today closes loose ends so writing starts tomorrow
with nothing unresolved. **Freeze 3 Oct. Submission 11 Oct.**

**HARD RULE: no new experiments, no new conditions, no new repeats, no re-running anything to get a
better number.** The only compute permitted is Task 1 (if those jobs never landed) and Task 2
(analysis of existing banks). If any task tempts a new run, stop and report instead.

Standing rules: deviations at the TOP of the report · no check passes on degenerate output · never
print PASS without numbers · every paper-eligible number → `paper/NUMBERS.json` via its producing
script, never hand-typed · log seed + commit.

---

## Task 1 — Status check, first (report before doing anything else)
Two GPU jobs were outstanding. State plainly for each: completed / failed / never started.
1. **Multi-seed knob independence** (`benchmark/independence.py`) — this produces the headline
   figure's numbers. If it did not complete, **it is today's top priority** and everything else waits.
2. **Third scratch seed** (`seed_scr_2`) — takes the scratch arm from n=2 to n=3. Coupling adjacency
   is the only surviving pretrained-vs-scratch claim and it currently rests on n=2.

Also report which NUMBERS.json keys are still pending and which script produces each.

## Task 2 — Explain the simulator gap (analysis only, no regeneration)
Floor accuracy: i.i.d. 64.25 ± 7.31 · generator clustered 55.03 ± 8.04 · **simulator 41.50 ± 11.97**.
The simulator is 13.5 points harsher than the *most clustered* generated maps, but the whole
clustering sweep only moves ~5.7 points. Clustering alone cannot explain it.

Compare the existing banks on: produced defect rate · fault-type mix (per class) · Moran's I ·
fraction of faults in whole-row/column line defects · blob-size distribution.

Name the cause, state what it predicts, check the prediction matches (rule: a diagnosis must predict
its symptom). Likely candidates: defect-rate mismatch, SA1-heavy type mix, or line defects.
**If it is a defect-rate or type-mix mismatch, that is a confound and the reference-bank table must
be reframed or dropped** — say so directly rather than keeping a table you cannot defend.

## Task 3 — Written justifications for two omissions
Short, honest, paper-ready paragraphs in `paper/RESULTS.md`:
1. **Yadav's grouping scheme excluded from the pilot** — its validation gate never passed, so it was
   excluded rather than reported unverified. One or two sentences.
2. **Vatti's hierarchical pipeline not benchmarked** — code unavailable. One sentence.
State plainly that only one mitigation strategy (fault-aware training) was tested, not the space.

## Task 4 — Four figures, publication quality
From NUMBERS.json, via re-runnable scripts in `paper/figures/`. Colourblind-safe, ≥8 pt at column
width, draft caption each:
1. Architecture + FiLM conditioning
2. Knob tracking — requested vs produced, both knobs, mean ± s.d. over seeds
3. **Headline: knob independence** — defect rate flat while clustering sweeps 17×, with the
   simulator and i.i.d. as the primary comparison (neither exposes clustering as an input);
   pretrained-vs-scratch is at most a secondary panel
4. Downstream — accuracy vs clustering at fixed defect rate, both schemes, **both defect rates**
   (0.10 and 0.05 side by side, since replication is the point)

Plus LaTeX tables from NUMBERS.json: seed table (with n per arm) and the downstream results table.

## Task 5 — Reviewer audit (only if it never ran)
Per `CLAUDECODE_REVIEWER_AUDIT.md`: three reviewers, claim audit, four-page skeleton test, gap
triage, positioning vs Vatti MWSCAS 2025. Read-only. Recommendations must be achievable before
3 Oct or be labelled out of scope. **Its recommendations do not authorise new experiments.**

## Task 6 — Final claim ledger
Update `paper/RESULTS.md` so every claim is backed / cut, with n stated. Must include:
- Downstream replication across both defect rates
- **DoD reported as observed but not significant** — −3.11 [−7.97, +1.57] at 0.10, −3.19
  [−7.05, +0.35] at 0.05. Near-identical point estimates across independent runs, both CIs crossing
  zero. Exactly one line in the paper; never phrased as a finding.
- The knob-tracking slope labelled as multi-seed mean ± s.d., **not** the single selected checkpoint
  (0.903 came from a checkpoint chosen on a probe that measures clustering — selecting on the
  reported metric)
- All seven dead claims listed as explicitly-not-claimed

---

## Do NOT
- Do not run new experiments, conditions, or repeats. Do not touch the DoD.
- Do not write paper prose — Rishie writes the paper. Produce numbers, figures, tables, captions,
  and the justification paragraphs only.
- Do not change any analysis to improve a result.

## Report → `sprint/CONSOLIDATION_30SEP.md`
Deviations first · Task 1 job status + pending keys · simulator gap cause with evidence and whether
the reference table survives · figures generated · audit outcome · final ledger summary (claims
backed / cut, with n).
