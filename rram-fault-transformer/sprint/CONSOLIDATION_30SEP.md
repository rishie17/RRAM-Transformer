# Consolidation — 30 Sep

## Deviations (rule 1)

1. **The third scratch seed has not been run.** `seed_scr_2` crashed with a CUDA
   error on 27 Sep and its retry was killed at the user's request to free the
   GPU. Two dead directories remain (`seed_scr_2_crashed`, 2 epochs;
   `seed_scr_2_partial_killed`, 3 epochs). The scratch arm is **n = 2**. Task 1
   permits this compute; not started without asking, given the user's repeated
   objections to unannounced GPU jobs.
2. **The 0.05 pilot appended to the 0.10 report** rather than starting a new
   file. `sprint/PILOT_REPORT.md` holds both runs back to back — 0.10 from
   line 1, 0.05 from line 64. The 0.10 copy is preserved at
   `PILOT_REPORT_dr010.md`. No data problem; a reading hazard.

## Task 1 — outstanding job status

| job | status | evidence |
|---|---|---|
| Multi-seed knob independence | **completed** 28 Sep | `sprint/DAY_6_2026-09-28.md`, 10 `independence.*` keys in NUMBERS.json |
| Third scratch seed | **never started** | see deviation 1 |

**All NUMBERS.json keys the figures and tables need are present** (52 keys).
Spot-checked: `knob.clustering_slope`, `knob.defect_slope`,
`independence.simulator_defect_produced`, `independence.iid_defect_produced`,
`seeds.table`, `pilot.stats` — all populated. Nothing is blocked on a re-run.

---

## ⚠ The headline framing is wrong and must change

`benchmark/independence.py` completed, and **its own output contradicts the
sentence it printed.** From `DAY_6_2026-09-28.md`:

| source | produced defect rate across the clustering sweep | max deviation |
|---|---|---|
| generator (pretrained) | 0.1007 · 0.1018 · 0.1033 · 0.1009 · 0.1022 | 0.0033 |
| **simulator** | 0.0996 · 0.0996 · 0.0996 · 0.0996 · 0.0996 | **0.0004** |
| i.i.d. | 0.0996 · 0.0996 · 0.0996 · 0.0996 · 0.0996 | **0.0004** |

**The simulator holds its defect rate better than the generator does**, by an
order of magnitude. The script nonetheless concluded "its defect rate moves
while it does", which its own table refutes. That sentence was written into the
script before the measurement existed and was never checked against it.

The cause is not subtle: `simulator_sweep()` pins
`RRAM_DEFECT_RATE_RANGE = (0.10, 0.10)` and the simulator places an exact fault
budget, so its rate cannot drift. The generator's 0.0033 is sampling noise from
3 maps per point; at 500 maps per condition the banks show 0.0012.

**Consequence: "the generator holds defect rate while the simulator cannot" is
not defensible and must not appear in the paper.** Both hold it.

### What survives, and it is still the right claim

The real distinction is in the second table:

| source | produced Moran's I across the sweep | range |
|---|---|---|
| generator | 0.030 · 0.110 · 0.191 · 0.288 · 0.380 | 0.350 |
| simulator | 0.090 · 0.230 · 0.344 · 0.456 · 0.590 | 0.500 |
| i.i.d. | 0.005 · −0.000 · 0.014 · −0.002 · −0.009 | 0.023 |

The generator's produced Moran's I **tracks the requested value** — ask 0.20,
get 0.191. The simulator's contiguity parameter spans a comparable range but is
*not the statistic*: the same parameter values give 0.090 … 0.590, so obtaining
a specified Moran's I requires generating, measuring and searching. The i.i.d.
baseline cannot vary clustering at all.

**Defensible claim:** *the generator accepts the target statistic as an input;
the simulator exposes only a proxy parameter that must be inverted by search.*

That is the same argument made earlier by a different route — making the
simulator competitive in the realism test required fitting it per map using each
map's own Moran's I, which is unavailable when generating a novel map to
specification.

### Knob-tracking numbers, corrected to multi-seed

| knob | single best checkpoint (previously quoted) | multi-seed mean ± s.d. |
|---|---|---|
| clustering slope | 0.903 | **0.879 ± 0.024** |
| clustering r | 0.993 | **0.9952 ± 0.0018** |
| defect-rate slope | 0.999 | **0.972 ± 0.004** |
| defect-rate r | 0.999 | **0.9992 ± 0.0011** |

The 0.903 came from a checkpoint selected on a probe that measures clustering —
selection on the reported metric. The multi-seed figures are the ones to quote.
