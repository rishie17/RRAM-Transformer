# Modelling assumptions — benchmark night 1

Every choice below is a judgement call, not a derivation. These are the
questions for Vatti.

## Fault-to-effect mapping (`benchmark/inject.py`)

| fault | modelled effect | note |
|---|---|---|
| SA0 | conductance forced to Gmin | short to ground |
| SA1 | forced to Gmax | open/high-resistance; the dominant RRAM failure |
| SA2 | forced to level 2/3 | intermediate MLC level, q=4 |
| SA3 | forced to Gmax | top level coincides with Gmax at q=4 |
| SW_slow, SW_fast, Deep0, Deep3 | stuck at the **nearest wrong** level | write faults land adjacent to the intended state rather than at a rail |
| Coupling | both cells of the pair forced to the mid level | a bridge ties two cells to a shared conductance |

**Open question:** modelling write/deep faults as "nearest wrong level" is the
simplest defensible choice; the physical outcome depends on the write sequence
(Kannan's sensitisation), which is not simulated here.

## Weight → conductance

- Linear map from the layer's own `[min, max]` to `[Gmin, Gmax]`, per layer.
- **Differential pairs:** each weight matrix uses two crossbars, one for the
  positive part and one for the negative part, each with an **independently
  sampled** fault map. Effective weight is the difference.
- **Open question:** per-layer normalisation means the same conductance means
  different weights in different layers. A global scale may be more realistic.

## Tiling

- Weight matrices are tiled with independently sampled 32×32 fault maps.
- **Known artefact:** this breaks clusters at tile seams, so a large cluster can
  never span a tile boundary. It biases *against* the clustering effect being
  measured, so a positive result survives it; a null result may not.
- MLP 784-200-10 layer 1 is 25×7 = 175 tiles; layer 2 is 7×1 = 7 tiles. Doubled
  for differential pairs.

## Remapping scope

- Row permutations range over the whole layer (the tile mosaic is treated as one
  physical array). This is the **most permissive** setting and therefore the
  best case for remapping.
- A remap moves the same logical row in both arrays of a differential pair.

## Bank construction

- **i.i.d. bank fault-type mix is copied from what the generator actually
  produced** at the mid-clustering condition, not from the target mix. Otherwise
  a recovery difference could come from a harsher type mix rather than from
  spatial arrangement.
- Simulator bank uses `generator.py` at default parameters with the defect rate
  pinned.

## Deviations from the brief

- **Generator bank is 100 maps per condition, not 500.** Sampling has no KV
  cache and measured ~0.03 maps/s at batch 6; 5,000 maps is roughly 14 hours,
  which does not fit alongside the rest of the night. Banks are sampled with
  replacement downstream, so 100 distinct maps per condition still supports the
  pilot's repeats.
- **KV cache (Step 1b) not implemented.** `nn.TransformerEncoder` exposes no
  cache, and the brief timeboxes this behind the banks and the pilot.
