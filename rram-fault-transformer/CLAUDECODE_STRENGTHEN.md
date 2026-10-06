# Claude Code — Strengthen the ISCAS paper (5 → 8 Oct)

Repo: `~/projects/memrooster/rram-fault-transformer/`. Submission deadline **13 Oct**; paper freeze
**Sat 10 Oct**. This lifts the experiment freeze for the items below **only**.

The draft (`iscas_draft_v5.tex`) now leads with the generative model as the method and a *graded*
clustering measurement as the claim. A literature check found that Yadav et al. (2023) already reported
that faults concentrated in whole rows/columns degrade accuracy more than random ones, and Xia et al.
(JETCAS 2018) that non-uniform densities raise redundancy needs. Our claim is therefore narrower: the
**dose–response** (clustering as a continuous variable at fixed fault count), under fault-aware training,
verified through tiling. Everything below either fills a blank in that claim or defends it.

## Rules — absolute
- **Pre-registered.** Analyses are fixed here, before results exist. No re-running for a better number,
  no new endpoints, no changing a test after seeing data. If a result weakens a claim, the claim weakens.
- Every number goes into `paper/NUMBERS.json` via a producing script. Byte-compare NUMBERS.json before and
  after; report any key that changed.
- Prefer the local machine. If you use the A40, the containment rules in `CLAUDECODE_REMOTE_RUN.md` apply
  verbatim: touch nothing outside this project, read nothing else on that server.
- Deviations first in every report. Never print PASS/MATCH without numbers.

---

## Part A — Lookups (no compute). Do these first. → `paper/strengthen/LOOKUPS.md`
Each answer: the value **and** its source (file:line, config key, or NUMBERS key).
1. **Conditioning at fine-tune**: the paper says it widens to 7 dimensions. Name and define the 4 added ones.
2. **Fault classes in the harness**: for each of the 10 classes (none, SA0–SA3, SW_slow, SW_fast, Deep0,
   Deep3, Coupling), one line on exactly how it changes the stored conductance/weight.
3. **Tiling retention (96–98.5%)**: the exact formula behind this number. The draft says "96–98.5% of the
   per-map clustering range is retained at the layer level" — confirm or give the correct wording.
4. **Effective faults in the main setting**: on the pilot's generator banks at dr 0.05 and 0.10, in the
   pilot harness (differential pair), the fraction of injected faults that change a stored weight —
   overall and per class.
5. **Training details the draft states** — confirm each against the code/configs used for `seed_pre_*`,
   `seed_scr_*` and `ft_lrbody_1e4`, or say what differs: body/FiLM/positional embeddings transferred;
   new fault-class embeddings = wafer faulty embedding + mutually orthogonal offsets; new conditioning
   columns start at zero; FiLM output projection zero-initialised; checkpoint chosen by generation probe
   (defect-rate error, clustering error, coupling adjacency), not validation loss.
6. **Simulator**: one-line definition of the parametric hotspot simulator used for the shape-coverage
   comparison (its parameters and how it samples).
7. **Radial-profile check**: which MixedWM38 pattern classes were examined, maps per class, which model.
8. **Fault-aware training recipe** for each pilot run: injection rate and fault types used in training
   at the dr 0.05 run and at the dr 0.10 run.
9. **Chen et al. 2015 (IEEE Trans. Comput.)**: if the repo has the PDF or a note with the 9.04% / 1.75%
   figures and a page/table reference, quote it. If not, say "not on disk".
10. Regenerate `harness.tests_passed` in NUMBERS.json with the producing script (script now has 13 checks).

---

## Part B — Experiments, in priority order. → `paper/strengthen/RESULTS.md`, updated incrementally

### E1. Uniform baseline in the same harness — FIRST (inference only)
Why: the paper contrasts clustered faults with *uniform testing*, but the "scattered" condition is the
generator at requested I = 0, not uniform injection. A reviewer will ask whether they are the same.
- Banks `iid` at dr 0.05 and 0.10 already exist. Run them through the identical pilot protocol (same
  networks, tile positions, per-repeat seeds 1000+r, 12 repeats, both schemes).
- Report accuracy mean ± 95% bootstrap CI for iid vs generator I = 0.00, and the **paired** difference
  (iid − gen I=0) with CI, per scheme, per rate. Also produced Moran's I of the iid banks.
- Pre-registered reading: CI of the difference includes zero → "generator I≈0 is equivalent to uniform
  injection in this harness". Excludes zero → report it as a finding; do not adjust anything.

### E2. Re-run the dr = 0.10 pilot with data retained
Why: the 0.10 replication exists only as text; its raw arrays were overwritten.
- Identical settings to the original 0.10 run (same banks, seeds, networks, FAT recipe from A8).
  **Save raw per-repeat arrays to a new file** (`benchmark/pilot_raw_dr010.npz`), never overwrite.
- Report the same statistics as the original: paired Δ (0.40 − 0.00) per scheme with CI, slopes with CI,
  difference-of-differences. Put them side by side with the recorded −5.74 [−10.58, −1.11],
  −2.63 [−4.05, −1.16], −3.11 [−7.97, +1.57]. **If they differ, report both**; the paper will use the
  re-run (it has data) and state the discrepancy.
- Regenerate `fig_main.pdf` as two panels: (a) dr 0.05 (unchanged data), (b) dr 0.10 (re-run), same style,
  3.5 in wide, TrueType fonts (`pdf.fonttype = 42`).

### E3. Second dataset: Fashion-MNIST
Why: "one network, one dataset" is the most predictable rejection reason, and Yadav et al. evaluated
MNIST, FMNIST and CIFAR-10. Our evaluation is currently narrower than the paper we build on.
- Same MLP (784–200–10), same training recipe; clean network + fault-aware network (same FAT recipe as
  the dr 0.05 MNIST run). Same banks (the maps are dataset-independent), same 12-repeat paired protocol,
  dr 0.05. Add dr 0.10 if time allows.
- Report the same statistics as the MNIST pilot. Clean accuracies too.
- Produce `fig_fmnist.pdf` in the same style (one panel per rate run).

### E4. Simulator controllability (generation only, no training)
Why: once the paper leads with the generative model, the first question is "why not a simulator with a
calibrated knob?" This answers it with data — whichever way it comes out.
- Sweep the simulator's parameters over a grid that spans its range (say 6×6, 100 maps per setting).
  Record produced defect rate and Moran's I per setting.
- Report: (a) does produced defect rate stay within ±0.0012 of 0.10 while produced I varies across
  0.02–0.37, as the generator's banks do? (b) how many settings must be searched to hit each target
  I ∈ {0.0, 0.1, 0.2, 0.3, 0.4} at dr 0.10 within ±0.02 / ±0.002?
- If the simulator **can** hold dr fixed and hit targets with a 1-D lookup, say so plainly. The paper will
  then state that, and narrow the generator's case to typed/coupled faults and the learned prior.

### E5. (Only if E1–E4 are done by Wed 7 Oct night and GPUs are idle) n = 5 per arm
Why: with n = 3 per arm the minimum exact p is 0.05, so no pretraining result can survive correction.
With n = 5 it is 1/252 ≈ 0.004.
- Train 2 more pretrained and 2 more scratch fine-tunes, identical recipe and early stopping, new seeds.
- Re-run the probe for **all 10** checkpoints with **fixed** evaluation seeds and 20 maps per level
  (5 levels).
- Exact one-sided permutation test over all C(10,5) = 252 splits, same pre-declared directions as before,
  **Holm correction across the 7 metrics**. Report every p, raw and corrected.
- If not done by **Thu 8 Oct 23:59 IST**, stop and report what exists.

### Not doing
- **Remapping baseline.** The Yadav replication gate failed three times; a new remapping harness cannot be
  validated in this window. The paper keeps "one mitigation strategy" as a stated limitation.
- No new clustering levels, defect rates or statistics beyond the above.

---

## Deliver
`paper/strengthen/` containing `LOOKUPS.md`, `RESULTS.md`, `REPORT.md` (deviations first), new figures
(PDF + 200-dpi PNG previews), and any updated `table_*.tex`. Then copy to the Windows Desktop:
```bash
D="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")/Desktop/memrooster_paper2"
mkdir -p "$D" && cp -r paper/strengthen/* "$D"/ && ls -la "$D"
```
Commit scripts and outputs. Do not write paper prose.
