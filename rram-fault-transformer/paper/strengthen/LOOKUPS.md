# Part A — lookups (5 Oct 2026)

Each answer gives the value and its source. A4 and A10 needed a computation; both were written to
NUMBERS.json by a script.

## A1. Conditioning: 3 → 7 dimensions at fine-tune
`config.RRAM_COND_KEYS` (`config.py`). The first three match the wafer stage, and the four added ones
are computed per training map in `data/generator.py:318-326`. In each case n_faulty is the number of
non-"none" cells in the map.

| # | key | definition |
|---|---|---|
| 1 | defect_rate | n_faulty / 1024 (wafer stage) |
| 2 | clustering_strength | Moran's I of the binary faulty mask (wafer stage) |
| 3 | sa1_ratio | SA1 cells / n_faulty (wafer stage). This is a *share*, despite its name |
| 4 | **coupling_ratio** | Coupling cells / n_faulty |
| 5 | **line_ratio** | cells in whole-row/column line defects / n_faulty |
| 6 | **sw_ratio** | (SW_slow + SW_fast) cells / n_faulty |
| 7 | **deep_ratio** | (Deep0 + Deep3) cells / n_faulty |

## A2. How each class changes the stored value (pilot harness)
Source: `benchmark/inject.py:24-82` (`apply_faults`).
- **How weights become conductances.** Each array (the positive part max(W, 0) and the negative part
  max(−W, 0)) is mapped linearly to g ∈ [0, 1] using its own min and max. Healthy cells keep their
  continuous g; there is no quantisation. After faults are applied, g is mapped back.
- **The levels.** `LEVELS` = {0, 1/3, 2/3, 1}.

| class | effect on g |
|---|---|
| none | unchanged |
| SA0 | g → 0 (G_min) |
| SA1 | g → 1 (G_max) |
| SA2 | g → 2/3 |
| SA3 | g → 1 (G_max). **Identical to SA1 in this harness** |
| SW_slow | g → `LEVELS[alt]`, where `want` = nearest level to g and `alt = 1 if want == 0 else want − 1`, i.e. **one level below the nearest level** (level 1 when nearest is 0) |
| SW_fast | same rule as SW_slow (no difference in the harness) |
| Deep0 | same rule as SW_slow |
| Deep3 | same rule as SW_slow |
| Coupling | both cells of the pair → 1/3 (`LEVELS[1]`) |

Note: the comment calls the SW/Deep rule "nearest wrong level". The code always steps down one level,
which is not always the nearest wrong level (from level 1, level 2 can be nearer than level 0).

## A3. Tiling retention: formula and wording
Source: `benchmark/tiling_check.py:76-101`; key `tiling.effective_morans`.
- I_map(c) = mean Moran's I over the first 200 maps of bank `gen_dr{dr}_cl{c}`.
- I_layer(c) = mean over 20 assemblies of the Moran's I of a full 200×784 layer mask, built from
  7×25 = 175 independently drawn tiles.
- I_pair(c) = the same, on the union (a OR b) of two independently tiled arrays. A weight is counted
  faulty if either array of its differential pair is.
- **retained % = 100 · [I_layer(0.40) − I_layer(0.00)] / [I_map(0.40) − I_map(0.00)]**, and the same
  ratio with I_pair.
- Values: tiled 98.49 % (dr 0.05), 98.35 % (dr 0.10); after the pair 97.77 %, 96.32 %.
- **Wording:** the draft's "96–98.5% of the per-map clustering range is retained at the layer level"
  merges the two stages. Accurate: *the span of layer-level Moran's I between requested 0.00 and 0.40
  is 98.3–98.5 % of the per-map span after tiling, and 96.3–97.8 % after combining the differential
  pair.* It is a ratio of endpoint spans, not a per-level retention.

## A4. Effective faults in the main setting
Producer: `python -m benchmark.effective_faults` → `effective_faults.pilot_banks`.
- **Network.** The pilot's unmitigated MNIST MLP, retrained with the pilot's seed. Clean accuracy is
  asserted equal to `pilot.clean_accuracy` (97.88 %).
- **Setting.** Both layers and both arrays of the differential pair. The pilot's own draws: seed
  1000 + r, 12 repeats, all 9 clustering banks.
- **Definition.** A fault cell is effective when its forced conductance differs from its healthy conductance.

| | dr 0.05 | dr 0.10 |
|---|---|---|
| **overall effective fraction** | **0.9829** | **0.9821** |
| injected faults counted | 1,800,120 | 3,475,562 |
| SA0 (share 0.034 / 0.036) | 0.4987 | 0.5021 |
| SA1, SA2, SA3, SW_slow, SW_fast, Deep0, Deep3, Coupling | 1.0000 each | 1.0000 each |

- **Why SA0 is about half inert.** About half the cells of each array hold g = 0: the positive array
  stores 0 wherever the weight is negative, and vice versa.
- **Not measured for the fault-aware network.** Its training is not bit-reproducible (see RESULTS E2).
- **This is not the 0.44 figure.** The draft's 0.441 / 0.446 effective fraction comes from the
  Yadav-replication setup (binary weights, uniform 8:2 stuck-at faults; `phase_b_close.py`). In the
  main setting the fraction is about 0.98. The earlier `forensics.inert_per_class` (SA0 0.50, others 0)
  used a synthetic Gaussian weight matrix and agrees in pattern.

## A5. Training details vs code
Sources: `scripts/finetune_rram.py:67-130` (`warm_start`), `:216-218`, `model/transformer.py:32,46-47`,
`training/trainer.py:233-262`, and run logs `logs/seed_*.log`.

| draft claim | verdict |
|---|---|
| body/FiLM/positional embeddings transferred | **Confirmed.** Every wafer tensor whose shape matches is copied (109 tensors, per `logs/seed_pre_1.log`), including all blocks, FiLM and positional embeddings |
| new fault-class embeddings = wafer faulty embedding + mutually orthogonal offsets | **Confirmed.** QR-orthogonal offsets scaled by spread·std·√d, seeded by `--seed`. Also: `none` takes the wafer `healthy` row, the output head is seeded the same way, and the head bias is copied from healthy/faulty |
| new conditioning columns start at zero | **Confirmed** for `param_embed.proj.0.weight` and `film.proj.0.weight` (columns 4–7 zero, columns 1–3 copied); biases copied |
| FiLM output projection zero-initialised | **True at model construction only** (`transformer.py:46-47`), i.e. for wafer pretraining and the scratch arm. **In the pretrained fine-tune it is copied from the wafer checkpoint, not zero** |
| checkpoint chosen by generation probe (defect-rate error, clustering error, coupling adjacency), not validation loss | **Confirmed.** selector = d_err + clust_err + (1 − coupling adjacency), at 3 conditioning points with 1 sample each, run every 3 epochs. It also drives early stopping (patience 6). The checkpoint field is still named `best_val_loss` but holds the probe score |

**Difference not in the draft: the two arms used different body learning rates.**

| run | body lr | head lr | body frozen |
|---|---|---|---|
| seed_pre_1..3 | **1e-4** | 3e-4 | first 2 epochs |
| seed_scr_1, 2 (30 Sep, A40), 3 | **3e-5** | 3e-4 | no |
| ft_lrbody_1e4 (bank model) | 1e-4 (per its name; no log on disk) | — | — |

Sources: the `discriminative LR` line in each `logs/seed_*.log`, and the remote `~/memrooster/logs/seed_scr_2.log`.
**The gate (b) pretrained-vs-scratch comparison is therefore confounded with a 3.3× body learning rate.**

## A6. The simulator
`data/generator.py:215-327` (`generate_rram_map`):
1. Draws the budget round(dr · 1024), with dr pinned to the target, so the rate is exact.
2. With probability 0.35, places 1–2 whole-row or whole-column line defects (SA1 or SA0 at the 5.14:1 ratio).
3. Builds a hotspot weight map: uniform background mixed (weight ~U(0.15, 0.98)) with 1–5 Gaussian
   hotspots (sigma ~U(1, 7)) and a ×1.3 edge boost.
4. Spends a ~U(0, 0.35) share of the remaining budget on adjacent coupling pairs, placed by hotspot weight.
5. Splits the remaining single-cell faults: a ~U(0, 1) `cluster_frac` take the highest-weight free
   cells (contiguous); the rest are uniform random.
6. Draws cell types from the calibrated mix.

Banks `sim_dr*` use every parameter at its default range (`benchmark/banks.py:47`).

## A7. Radial-profile check
Source: `scripts/pattern_check.py`; result in commit 7eb07f4 / `RETROSPECTIVE.md` §4.4.
- **Pattern classes.** The 8 pure single-pattern MixedWM38 classes: Center, Donut, Edge-Loc,
  Edge-Ring, Loc, Near-Full, Scratch, Random. The reported table shows 4: Center, Donut, Edge-Ring, Near-Full.
- **Maps.** 8 held-out (test-split) maps per class (`--per-pattern 8`), 5 radial bands.
- **Model.** The wafer-pretrained model `checkpoints/pretrain_v2/best.pt` (the script default),
  conditioned on each real map's [defect_rate, clustering, sa1].

## A8. Fault-aware training recipe
Source: `benchmark/pilot.py:136-178`. The recipe is identical at both rates except for the bank:
- Starts from the clean network (8 epochs, Adam 1e-3, batch 128, seed 0).
- Then 4 epochs of noisy-forward training (Adam 1e-3, batch 128). For every mini-batch, fresh fault
  maps are drawn for both arrays of fc1 and fc2 from bank **`iid_dr0.05`** (dr 0.05 run) or
  **`iid_dr0.1`** (dr 0.10 run). The forward and backward passes run on the faulted weights; the clean
  weights are restored before the optimiser step.
- **Fault types.** The iid bank's mix, which was copied from the generator's produced mix at requested
  clustering 0.20 (`banks.py:109-112`). So all 9 classes are used, in the generator's proportions
  (SA1 ≈ 0.23, SW_fast ≈ 0.235, Deep3 ≈ 0.18–0.19, …). Faults are uniformly placed, with no clustering.
- Biases are never faulted.

## A9. Chen et al. 2015 (IEEE Trans. Comput.)
**Not on disk.** There is no PDF or note giving a page or table reference. The only record is
`sprint/REVIEW_FIXES.md` (Task 6), which attributes 9.04 % / 1.75 % to **L. Chen et al., DATE 2017**,
"Accelerator-friendly neural-network training…". The draft (`ISCAS_2027.pdf`) cites that DATE 2017
paper. `config.py` uses 9.0 / 1.75 (= 5.14) and attributes it to "Chen".

## A10. `harness.tests_passed`
NUMBERS.json previously held a hand-seeded entry (25 Sep, `n_checks` 11); no script produced it.
`tests/test_harness.py` now writes the key itself. Regenerated today: **value true, n_checks 13,
n_failed 0** (producer `python tests/test_harness.py`).
