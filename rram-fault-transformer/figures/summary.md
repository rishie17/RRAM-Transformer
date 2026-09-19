# Wafer pretraining — summary

| Item | Value |
|---|---|
| Source | MixedWM38, 37,943 wafer maps |
| Resolution | 32x32 (1024 tokens/map) |
| Classes | {0: 'no-cell', 1: 'healthy', 2: 'faulty'} |
| Conditioning | ['defect_rate', 'clustering_strength', 'sa1_ratio'] |
| Dead conditioning | ['sa1_ratio'] (constant sentinel) |
| Train / val / test | 242,832 / 30,360 / 30,352 (8x dihedral, split by source wafer) |
| Parameters | 7,506,435 (d_model=256, layers=8) |
| Loss | class-weighted CE, no-cell masked via ignore_index |

Splits are grouped by source wafer, so no rotation of a training map appears in validation.
