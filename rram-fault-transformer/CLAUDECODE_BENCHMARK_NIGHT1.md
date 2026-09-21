# Claude Code — Benchmark Infrastructure, Night 1

**Context:** the conditional generator (wafer-pretrained, RRAM fine-tuned transformer) is done.
The paper now needs a downstream result: **at a fixed defect rate, does a fault-tolerance scheme's
accuracy recovery depend on spatial clustering, and does the scheme ranking change?** Only our
generator can hold defect rate fixed while sweeping clustering. Tonight builds the infrastructure
and a first pilot. Terminology: **generator** = trained transformer; **simulator** = `generator.py`.

**Hard guardrails**
- Archive first. Never overwrite existing checkpoints, caches or figures. New artifacts → new paths.
- Do NOT modify the generator model or its training code.
- Do NOT tune any scheme to produce an effect. Report whatever direction the data goes.
- Every modelling assumption goes in `benchmark/ASSUMPTIONS.md` (these become questions for Vatti).
- Stop and report on any failed acceptance check. One pilot grid only, not the full benchmark.

**Operating rules**
- **Priority if time runs short:** Steps 0–3 and 6 > Step 7 > Step 7b > Step 8 > Step 7c.
- **One GPU job at a time.** The 3050 can't share; run jobs sequentially.
- **Write the morning report incrementally** — append each step's result to
  `benchmark/NIGHT1_REPORT.md` as it finishes, so a crash mid-night still leaves a usable report.
- **Reproducibility:** fix RNG seeds; log git commit hash + full config next to every artifact.
- **One Moran's I implementation everywhere:** the same function used for the PAPER.md numbers (rook
  4-neighbour adjacency, live cells only, NO wrap-around). Do not write a second version. The earlier
  DEMO.md error came from exactly this.

---

## Step 0 — Archive
Copy current best fine-tuned checkpoint, scratch checkpoint, `rram_finetune_v2.pkl`, `PAPER.md`,
`figures/` → `archive/pre_benchmark/`. Confirm copies exist.

## Step 1 — Batched sampling + KV cache + throughput
- Current sampling is batch-1, ~11 s per 32×32 map.
- **1a. Batched generation** (as many maps per forward pass as VRAM allows; start 256, halve on OOM).
- **1b. KV cache**, as a NEW sampling function alongside the existing one — do not replace or delete
  the uncached path, do not change weights. The model uses `nn.TransformerEncoder`, which has no cache
  support: write a cached forward that reuses the SAME weights (same state_dict), applies FiLM
  scale/shift per block exactly as the uncached path does, and keeps the prefix conditioning token.
- **Equivalence check (mandatory):** in fp32, for the same conditioning and the same prefix, cached vs
  uncached next-token logits must match (max abs diff < 1e-4) at several positions (e.g. 1, 100, 512,
  1023). Then generate ~200 maps each way with the same conditioning: defect rate and Moran's I must
  agree within sampling noise.
- **Timebox 1b to ~2 hours.** If the equivalence check can't be made to pass, discard the cached path,
  use batching only, note it in the report, and move on. Do not let this block Steps 2–7.
- Use whichever verified path is fastest for the banks.
- Report maps/second: batch-1 uncached, batched uncached, batched cached.

## Step 2 — Map banks (pre-generated, sampled with replacement later)
Conditions: defect_rate ∈ {0.05, 0.10} × clustering ∈ {0.0, 0.1, 0.2, 0.3, 0.4}.
- **Generator bank:** 500 maps per condition (use the fine-tuned pretrained model).
- **i.i.d. bank:** uniform random faults at the same defect rates (field-standard /
  Vatti-MWSCAS-2025 baseline). **Match the fault-type mix to what the generator bank ACTUALLY
  produced at that condition, not the target mix** — otherwise recovery differences could come from
  type mix (e.g. SA1-heavy is harsher) rather than clustering. Record both mixes.
- **Simulator bank:** `generator.py` at the same defect rates, default params.
- Save to `benchmark/banks/`. Print a stats table per bank/condition: produced defect rate, produced
  Moran's I, fault-type mix.
- **Acceptance:** within the generator bank, produced defect rate stays within ±0.01 of target across
  the whole clustering sweep, and produced Moran's I increases monotonically. This is the property the
  whole benchmark rests on. If it fails, STOP.

## Step 3 — Crossbar injection harness (`evaluation/validate.py`)
Implement the stub's interface. Given a trained network + a bank:
- Tile each layer's weight matrix onto 32×32 crossbars. Sample one fault map per tile from the bank.
- Weight → conductance: linear map to [Gmin, Gmax]; handle signs with differential pairs (two
  crossbars per weight matrix, each with its own fault map). Document the choice.
- Fault-type → effect (simplest defensible, document it): SA0 → Gmin, SA1 → Gmax, SA2/SA3 → stuck at
  that level, coupling → both cells of the pair stuck, slow/fast-write and deep faults → stuck at the
  nearest wrong level. Log every mapping in ASSUMPTIONS.md.
- Return faulty effective weights; evaluate accuracy.
- Scheme-agnostic: schemes plug in as `scheme.apply(model, fault_maps) -> recovered model`.
- **Tile seams:** independently sampled 32×32 maps create artificial cluster breaks at tile borders.
  Accept it for now, log it in ASSUMPTIONS.md, and report the tile count per layer.
- **Remapping scope (decide + log):** treat each layer's tile mosaic as one physical array and let
  row permutations range over the whole layer (most permissive = best case for remapping). With
  differential pairs, a remap must move the same logical row in BOTH arrays; cost is summed over both.

## Step 4 — Networks
- MLP 784-200-10 on MNIST (primary for tonight).
- Also Yadav's setting for the validation gate: single-layer 784×10 on MNIST with **two weight states
  only (R_LRS / R_HRS, i.e. binary)**, trained with his constraints (non-negative, fixed range). He
  reports ~60% of cells set to R_LRS and an ideal (fault-free) accuracy of 90.65%. See Step 6.
- Train each once, save to `benchmark/networks/`. CIFAR-10 CNN is **not** tonight.

## Step 5 — Schemes
1. **Floor:** no mitigation.
2. **Yadav 2023 grouping remap:** implement Algorithm 1 (grouping rows by ≥40% R_LRS / R_HRS weights
   and ≥40% SA1 / SA0 faults, sorted ascending/descending) and Algorithm 2 (MAP with binary cost,
   ±10% tolerance). Row permutation only, no retraining.
3. **Fault-aware training:** retrain the network with i.i.d. fault injection each batch at the target
   defect rate (the scheme most exposed to a wrong fault assumption). Document epochs/LR.
- Vatti's hierarchical pipeline is **not** tonight (code may arrive; reimplement later if not).

## Step 6 — Validation gate (before trusting any clustered result)
Reproduce Yadav's own setting under **uniform random** faults, applied directly to the full 784×10
array (no 32×32 tiling, matching his setup), SA1:SA0 = 8:2 (his crossbar type C2), faults at
5/10/15/20%. Two checks against his MNIST Net1, C2 numbers:
- **Floor (no mitigation) accuracy**, Table 4: 84.65 / 69.59 / 53.15 / 42.84 %.
- **Loss recovery after his remap**, Fig. 8: 99.5 / 98.6 / 96.0 / 95.1 %.
His paper does not define "loss recovery" explicitly; use (after − faulty) / (clean − faulty) and log
it. Directional agreement is the bar: floor degrading with fault rate in the same ballpark, recovery
high at low rates and declining. If it clearly fails, STOP and report. Do not tune toward his numbers.

## Step 7 — Pilot grid (MLP/MNIST only)
- Schemes {floor, Yadav, fault-aware} × banks {i.i.d., simulator, generator sweep} × defect_rate 0.10.
- **Fault-aware training: train ONE network per defect rate on i.i.d. faults, then evaluate it across
  all banks.** That's the scheme's real use (hardened before deployment on an assumed distribution).
  Do not retrain per cell.
- 3 repeats per cell (different bank samples); 5 if the whole grid runs fast. Report mean ± std.
- Metric: clean accuracy, accuracy after faults, accuracy after scheme, and **recovery** =
  (after − faulty) / (clean − faulty). **Always report absolute accuracies too** — recovery is
  unstable when clean − faulty is small; flag any cell where that gap is < 2 points.
- Per scheme, report Spearman ρ of recovery vs requested clustering (does it trend, and which way).
- Output `benchmark/pilot_recovery_vs_clustering.png` (x = requested clustering, one line per scheme,
  i.i.d. and simulator as reference markers) + a printed table.

## Step 7b — Generator vs simulator: control + coverage (analysis only, no training)
Cheap, uses banks + CPU. Do after the pilot, before Step 8.
- **Controllability head-to-head:** at fixed requested defect_rate 0.10, sweep the simulator's
  clustering/contiguity parameter over ~6 values (100 maps each). Plot produced defect rate and
  produced Moran's I vs the parameter. Put it next to the generator's clustering sweep from Step 2.
  Question answered: does the simulator's defect rate drift when you turn its clustering knob, while
  the generator's holds? Save `benchmark/control_generator_vs_simulator.png`.
- **Shape coverage at matched statistics:** select generator and simulator maps whose produced
  defect rate AND Moran's I fall in the same bins. Within matched bins, compare distributions of:
  blob count, blob size, largest blob, blob elongation (major/minor axis ratio), and row-wise vs
  column-wise Moran's I. Question answered: does the generator cover more cluster shapes than the
  simulator at identical headline statistics? Save `benchmark/coverage_matched.png` + table.
- Report both honestly, whichever way they come out.

## Step 8 — Only if GPU time remains
Two extra seeds of the pretrained fine-tune (same config) for error bars on the generator table.
Do NOT start scratch-arm seeds tonight.

## Step 7c — Optional harness cross-check (lowest priority, timebox 1h)
Our injection harness is hand-written; reviewers trust established frameworks more. If time remains:
`pip install memtorch`, and on the same trained MLP compare MemTorch's own device-failure injection
(stuck at HRS/LRS, same fault proportion and SA1:SA0 ratio, uniform random) against our harness's
floor accuracy under the i.i.d. bank. Agreement within a few points = harness validated. If install
or API friction eats the hour, drop it and note it.

## Morning report (write to `benchmark/NIGHT1_REPORT.md`)
Throughput before/after · bank stats tables · Step 2 acceptance result · validation gate result ·
pilot table + figure · every assumption made · anything that failed or looked off.
