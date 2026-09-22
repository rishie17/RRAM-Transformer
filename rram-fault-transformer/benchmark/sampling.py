"""Batched sampling for the fine-tuned generator, plus the shared Moran's I.

Step 1a only. The KV-cache path (1b) is not implemented: nn.TransformerEncoder
has no cache support, and the brief timeboxes it behind the banks and the pilot.
Batching alone is the cheap win, since the cost per step is dominated by the
forward pass, not by the batch dimension.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from model.transformer import FaultDistributionTransformer

NONE_IDX = config.FAULT_TYPE_TO_IDX["none"]


def morans_i(faulty: np.ndarray) -> float:
    """Rook adjacency, live cells only, no wrap-around.

    The single implementation for every benchmark number. A second, wrap-around
    variant is what put wrong figures in DEMO.md earlier; do not add another.
    """
    f = faulty.astype(np.float64)
    dev = f - f.mean()
    den = (dev ** 2).sum()
    if den == 0:
        return float("nan")
    num = (dev[:, :-1] * dev[:, 1:]).sum() + (dev[:-1, :] * dev[1:, :]).sum()
    r, c = f.shape
    return float((f.size / (r * (c - 1) + (r - 1) * c)) * (num / den))


def load_generator(ckpt_path: str, device: torch.device, n_cond: int | None = None):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    d = sd["ln_f.weight"].shape[0]
    n_layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("blocks.layers."))
    n_classes = sd["head.proj.bias"].shape[0]
    n_cond = n_cond or sd["param_embed.proj.0.weight"].shape[1]
    model = FaultDistributionTransformer(
        num_fault_types=n_classes, num_cond_params=n_cond,
        d_model=d, n_layers=n_layers, n_heads=8 if d >= 256 else 4,
    ).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model


@torch.no_grad()
def sample(model, cond: np.ndarray, size: int, device: torch.device,
           batch: int = 128, temperature: float = 1.0, verbose: bool = False):
    """Generate one map per row of `cond`, in chunks, halving batch on OOM."""
    out = []
    i = 0
    while i < len(cond):
        b = min(batch, len(cond) - i)
        while True:
            try:
                c = torch.tensor(cond[i:i + b], dtype=torch.float32, device=device)
                g = model.generate(c, size, size, greedy=False, temperature=temperature)
                out.append(g.cpu().numpy().reshape(b, size, size).astype(np.int8))
                break
            # WSL2 surfaces generation memory exhaustion as AcceleratorError
            # ("device not ready") rather than a clean OutOfMemoryError, so
            # catching only the latter lets the run die instead of backing off.
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if b == 1:
                    raise
                torch.cuda.empty_cache()
                b = max(b // 2, 1)
                if verbose:
                    print(f"    {type(e).__name__}, batch -> {b}", flush=True)
        i += b
        if verbose:
            print(f"    {i}/{len(cond)}", flush=True)
    return np.concatenate(out)


def bank_stats(maps: np.ndarray) -> dict:
    faulty = maps != NONE_IDX
    counts = np.bincount(maps[faulty].ravel().astype(np.int64),
                         minlength=config.NUM_FAULT_TYPES).astype(float)
    return {
        "defect_rate": float(faulty.mean()),
        "morans_i": float(np.nanmean([morans_i(f) for f in faulty])),
        "type_mix": (counts / max(counts.sum(), 1)).tolist(),
    }
