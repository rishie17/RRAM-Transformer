# Multi-model review — 30 Sep

## Plugin capabilities (Task 0)

**The arena plugin is not installed.** `~/.claude/plugins/cache/` holds only
`claude-plugins-official` and `ponytail`. Inspected the repo
(`Jakeschincariol/arena-skill`, MIT, valid plugin structure) without installing.

**What it actually does:** spins up N sub-agents of the **same model**, each with
a different *strategy card*, then runs a single-elimination bracket where they
attack and revise each other until one answer survives. Default 100 agents /
595 sub-agent calls; `--quick` = 16.

**That is strategy diversity within one model, not multi-model fan-out.** This
brief asks for "one reviewer per model rather than three personas from one" —
which is exactly what arena cannot give. Used the Agent tool's model override
instead: independent agents on **opus, sonnet and fable**, separate contexts, no
project history.

Two referenced files do not exist in the repo: `CLAUDECODE_REVIEWER_AUDIT.md`,
`CLAUDECODE_FINAL_GAPS.md`.

---

## Task A — independent statistical verification

**No discrepancies.** Exact agreement to two decimals on all four figures.

| quantity | ours | independent | match |
|---|---|---|---|
| floor, paired Δ (dr 0.05) | −4.78 [−8.73, −0.98] | −4.78 [−8.73, −0.98] | ✅ |
| fault-aware, paired Δ | −1.58 [−3.05, −0.40] | −1.58 [−3.05, −0.40] | ✅ |
| floor, slope | −23.00 [−32.30, −14.27] | −23.00 [−32.30, −14.27] | ✅ |
| fault-aware, slope | −7.42 [−11.52, −4.01] | −7.42 [−11.52, −4.01] | ✅ |

**Two caveats on how much this is worth.** The verifier used the same bootstrap
seed and resampling scheme, so it confirms the implementation matches the
description — it cannot catch a shared methodological error. And **only dr 0.05
was verifiable**: `pilot.py` wrote to a fixed filename, so the 0.05 run
overwrote the 0.10 arrays. The dr 0.10 figures (−5.74, −2.63) now exist only as
report text. Filename fixed so it cannot recur; the data is gone.

It independently confirmed the degenerate-output check (no at-chance values) and
flagged that **neither trend is monotone** — floor column means run
83.71 · 83.16 · **85.49** · 82.01 · 78.98 · 79.99 · 76.84 · 76.05 · **78.93**,
with a peak at column 2 and a rebound at column 8.

---

## Task B — three reviews, three models

| reviewer | model | score |
|---|---|---|
| Sceptic | opus | **5/10** |
| RRAM domain expert | sonnet | **5/10** |
| Generative models | fable | **5/10** |

Unanimous borderline / weak reject, reached independently.

### Objections raised by more than one reviewer

**1. Everything rests on a harness that failed its only external check.**
(Sceptic O1, domain O2.) The Yadav reproduction matched at 5% and diverged +34
points at 20%, cause never isolated. The Sceptic's sharpest form: *a harness
whose error grows with defect rate is being used to compare conditions that
differ in defect rate.* Internal unit tests show the code does what we wrote,
not that it models a crossbar.

**2. Pretraining is unsupported and is the distinguishing contribution.**
(All three.) The ML reviewer states the hard limit: **with n=3 vs n=2 the
smallest achievable one-sided permutation p is 1/10 = 0.10** — no rank test can
reach 0.05. The "gap > 2× larger s.d." screen is ad-hoc and uncorrected across
6 metrics. Of the two survivors, clustering correlation (0.9986 vs 0.9829) is at
the ceiling and practically meaningless, and coupling adjacency's scratch s.d.
of 0.043 suggests one weak seed rather than a method gap.

**3. The downstream result does not demonstrate the generator was needed.**
(Sceptic O1, ML O1.) "Clustered faults hurt more" is a statement about fault
physics. A simulator set to the same Moran's I would show it too. The result
motivates *controlling* clustering; it is not evidence for *this generator*.

**4. Limitation 4 undercuts the stated motivation.** (Sceptic.) The paper
concedes clustering does not change scheme ranking, so the tool as demonstrated
changes no design decision.

### Findings raised by one reviewer, both serious

**The network never experiences the clustering we request.** (Domain.) Weight
matrices are tiled with independently sampled 32×32 maps — layer 1 is 175 tiles,
doubled for the differential pair — which cuts clusters at every seam. **The
effective Moran's I at the layer level is never measured or reported.** We
control the statistic at map level and present it as the experimental variable.
`ASSUMPTIONS.md` asserts seams bias *against* the effect; that was a guess, never
measured. This is Night-2 Task 8, which never ran.

**Differential-pair arrays get independent fault maps.** (Domain.) Physically
both arrays share process, litho and thermal gradients, so clustering would be
correlated across the pair. Direction of bias unknown.

**The 56%-inert result validates the implementation, not the model.** (Domain.)
The 0.441 prediction comes from our own fault mix and cell distribution; the
0.446 measurement confirms the code implements it. It is not a hardware finding.

**The FiLM ablation is confounded.** (ML.) The 0.263 → 0.88 jump changed FiLM
*and* the on-disc label fix simultaneously. No label-fix-only run exists, so the
gain cannot be attributed to FiLM.

**The clustering knob systematically under-shoots 12%.** (ML.) Slope 0.879;
r = 0.995 measures linearity, not accuracy of hitting the requested value.

### Consolidated recommendations, all IN SCOPE before 3 Oct

Re-analysis or writing only. No new experiments.

1. **Rescope the paper to the controllable generator.** Downstream becomes a
   single illustrative case study, not a fault-tolerance evaluation method.
   (Sceptic 1, ML 3.)
2. **Measure effective Moran's I after tiling and after the differential pair**,
   from existing banks. This patches the hole under the main claim. (Domain 2.)
3. **Demote pretraining to a secondary, null-leaning observation.** Report
   per-seed values, not mean ± s.d., and state the exact permutation floor.
   (All three.)
4. **Report the 12% under-shoot directly**, with an inverse calibration fitted
   on existing sweep data. (ML 4.)
5. **Report the Yadav divergence in the body**, and argue explicitly that the
   paired matched-defect-rate design cancels absolute harness bias — or concede
   it does not. (Sceptic 2.)
6. **Disclose the FiLM / label-fix confound.** (ML 5.)
7. **Publish the full per-condition curve** and a rank-trend statistic rather
   than endpoint CIs alone; the current presentation is a two-endpoint contrast
   shown as a sweep. (Sceptic 3.)
8. **Cite the device and source for the 9% / 1.75% stuck-at split**, currently
   uncited, and add a feature table against Yadav and Vatti. (Domain 4.)
9. **State plainly that one mitigation was tested, not the space.**

### Out of scope, name them as limitations

Silicon calibration · resolving the Yadav divergence · ≥5 seeds per arm ·
FiLM-only ablation · cluster-aware tiling · correlated differential-pair faults ·
a second mitigation · wafer pattern-class fidelity.

---

## One development the reviews did not have

**The third scratch seed completed on the remote A40 after these reviews were
briefed.** The scratch arm is now **n = 3, not n = 2**.

That directly addresses the ML reviewer's hardest constraint: at n=3 vs n=3 the
exact permutation floor drops from **1/10 = 0.10** to **1/20 = 0.05**. A
one-sided test can now reach significance where before it was arithmetically
impossible. Recommendation 3 should be executed with the seed table rebuilt at
n=3/n=3 and an exact permutation p reported — not the 2× s.d. screen.

## Task C — fresh-eyes draft read

**Blocked.** No draft exists. Run once Rishie has written one.
