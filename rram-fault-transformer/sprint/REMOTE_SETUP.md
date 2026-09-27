# Remote GPU setup — banks build

Goal: build the pilot's map banks on a machine that isn't the 3050. Target is
**4,500 maps** (defect 0.10, 9 clustering levels, 500 each). On the 3050 that is
~15h; on anything with ≥16 GB it should be far less, because batching stops
being counterproductive.

## What to upload

Only four things are needed. Everything else in the repo is irrelevant to this job.

| item | size | where |
|---|---|---|
| the repo | ~2 MB of code | `git clone` |
| `checkpoints/ft_lrbody_1e4/best.pt` | 90 MB | **upload manually — gitignored** |
| `data_generated/rram_finetune_v2.pkl` | 11 MB | **upload manually — gitignored** |
| `requirements.txt` | — | in repo |

Checkpoints and `.pkl` files are gitignored, so cloning alone is not enough.

## Commands, in order

```bash
git clone https://github.com/rishie17/memrooster.git
cd memrooster/rram-fault-transformer

# torch FIRST, matched to the box's CUDA — do not take it from requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy matplotlib

mkdir -p checkpoints/ft_lrbody_1e4 data_generated
# ...upload best.pt and rram_finetune_v2.pkl into those two directories...

# 1. find the fastest batch size on THIS card before committing 15h to it
python - <<'EOF'
import sys, time, torch, numpy as np; sys.path.insert(0,'.')
from benchmark.sampling import load_generator, sample
dev = torch.device('cuda'); m = load_generator('checkpoints/ft_lrbody_1e4/best.pt', dev)
base = [0.10, 0.20, 0.23, 0.15, 0.0, 0.34, 0.19]
for b in (1, 8, 32, 64, 128, 256):
    try:
        c = np.array([base]*b, dtype=np.float32)
        torch.cuda.synchronize(); t0 = time.time()
        sample(m, c, 32, dev, batch=b)
        torch.cuda.synchronize(); el = time.time()-t0
        print(f'batch {b:4d}: {b/el:.3f} maps/s  peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB')
        torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
    except Exception as e:
        print(f'batch {b:4d}: {type(e).__name__}'); break
EOF

# 2. build the banks with whichever batch won
python -m benchmark.banks --per-condition 500 --defect-rates 0.10 --batch <BEST>
```

**On the 3050 the best batch was 1** (0.084 maps/s; batch 8 was 0.032, batch 32
thrashed at 4.85 GB, batch 64 failed). Do not assume that carries over — a
bigger card should prefer a much larger batch, and that is the whole reason for
moving the job.

## Resuming (Kaggle's 12h cap)

`benchmark/banks.py` writes each condition to `benchmark/banks/parts/<key>.npy`
as it finishes, and loads an existing part instead of regenerating it. To resume:

1. Download `benchmark/banks/parts/` before the session dies.
2. Next session, restore that directory and rerun the identical command.

Completed conditions are skipped. With 9 conditions at ~1.7h each on the 3050,
expect roughly 7 per 12h session.

## Env vars (only if paths differ)

| var | default |
|---|---|
| `RRAM_WAFER_CACHE` | `~/memrooster/Preprocessing-wafer/outputs/wafer_pretrain_v2.pkl` |
| `RRAM_MNIST_DIR` | `~/.cache/mnist` |

Neither is needed for the banks build — it reads only the checkpoint and the
RRAM pkl, both passed by flag.

## What comes back

`benchmark/banks/banks.pkl` (~5 MB) plus `stats.json` and `acceptance.txt`.
Download all three. The pilot then runs locally on CPU.

**Check `acceptance.txt` first.** It must say PASS: produced defect rate within
±0.01 of target across the whole clustering sweep, and produced Moran's I
monotonic. If it says FAIL, the banks are unusable and nothing downstream is
valid.
