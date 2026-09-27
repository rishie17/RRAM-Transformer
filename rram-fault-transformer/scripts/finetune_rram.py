"""Fine-tune the wafer-pretrained model on typed RRAM faults, or train from scratch.

    python scripts/finetune_rram.py --pretrained checkpoints/pretrain_v2/best.pt \
        --checkpoint-dir checkpoints/finetune_pretrained
    python scripts/finetune_rram.py --scratch --checkpoint-dir checkpoints/scratch
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from model.transformer import FaultDistributionTransformer
from training.losses import WeightedCrossEntropyLoss, class_weights_from_counts
from training.trainer import Trainer, TrainerConfig

NONE_IDX = config.FAULT_TYPE_TO_IDX["none"]


class RRAMDataset(Dataset):
    def __init__(self, tokens: np.ndarray, cond: np.ndarray):
        self.tokens = tokens
        self.cond = np.ascontiguousarray(cond, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, i: int):
        return {
            "conditioning": torch.from_numpy(self.cond[i]),
            "target": torch.from_numpy(self.tokens[i].astype(np.int64)),
        }


def coupling_adjacency(m: np.ndarray) -> float:
    """Share of Coupling cells touching another Coupling cell; a bridge joins
    two neighbours, so isolated ones are physically impossible."""
    c = m == config.FAULT_TYPE_TO_IDX["Coupling"]
    if c.sum() == 0:
        return float("nan")
    p = np.pad(c, 1)
    nb = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return float((nb & c).sum() / c.sum())


def morans_i(faulty: np.ndarray) -> float:
    f = faulty.astype(np.float64)
    dev = f - f.mean()
    den = (dev ** 2).sum()
    if den == 0:
        return 0.0
    num = (dev[:, :-1] * dev[:, 1:]).sum() + (dev[:-1, :] * dev[1:, :]).sum()
    r, c = f.shape
    return float((f.size / (r * (c - 1) + (r - 1) * c)) * (num / den))


def warm_start(model: nn.Module, ckpt_path: str, spread: float = 1.0,
               seed: int = 0) -> None:
    """Carry the wafer model into the RRAM vocabulary and conditioning.

    Blocks, FiLM body and positional embeddings transfer unchanged. The pieces
    whose shapes changed are seeded rather than reset: RRAM `none` is the same
    physical state as wafer `healthy`, and every fault subtype starts from the
    wafer model's single generic `faulty` vector plus noise, so the fault/no-fault
    boundary it already learned survives the vocabulary swap.
    """
    old = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    new = model.state_dict()
    W_HEALTHY, W_FAULTY = 1, 2
    copied, seeded = [], []

    for k, v in old.items():
        if k in new and new[k].shape == v.shape:
            new[k] = v.clone()
            copied.append(k)

    def seed_rows(dst_key: str, src: torch.Tensor) -> None:
        """Seed each fault subtype from the wafer model's generic `faulty` row.

        The offsets are mutually orthogonal and scaled to the source tensor's
        own spread. Seeding all nine subtypes from the same vector plus tiny
        noise leaves them nearly identical, and they stayed that way: the v1
        fine-tune put SA1:SA0 at 11.2 against a 5.14 target and sat 3x further
        from the real type distribution than the scratch control.
        """
        dst = new[dst_key].clone()
        dst[NONE_IDX] = src[W_HEALTHY]
        rows = [i for i in range(dst.shape[0]) if i != NONE_IDX]
        d = dst.shape[1]
        q, _ = torch.linalg.qr(torch.randn(d, len(rows)))
        # A unit vector spreads its norm over d elements, so rescale by sqrt(d)
        # to make the per-element perturbation comparable to src's own std.
        offsets = q.T[: len(rows)] * (spread * src.std() * d ** 0.5)
        for n, i in enumerate(rows):
            dst[i] = src[W_FAULTY] + offsets[n]
        new[dst_key] = dst
        seeded.append(dst_key)

    torch.manual_seed(seed)  # reproducible subtype offsets, varied across seeds
    seed_rows("token_embed.token_embed.weight", old["token_embed.token_embed.weight"])
    seed_rows("head.proj.weight", old["head.proj.weight"])
    hb = new["head.proj.bias"].clone()
    hb[NONE_IDX] = old["head.proj.bias"][W_HEALTHY]
    hb[[i for i in range(hb.shape[0]) if i != NONE_IDX]] = old["head.proj.bias"][W_FAULTY]
    new["head.proj.bias"] = hb
    seeded.append("head.proj.bias")

    # Conditioning inputs widen 3 -> 7: the shared first three columns keep
    # their trained weights, the four new mechanism knobs start at zero so they
    # contribute nothing until the fine-tune gives them a meaning.
    for key in ("param_embed.proj.0.weight", "film.proj.0.weight"):
        w = new[key].clone()
        w.zero_()
        w[:, : old[key].shape[1]] = old[key]
        new[key] = w
        seeded.append(key)
    for key in ("param_embed.proj.0.bias", "film.proj.0.bias"):
        new[key] = old[key].clone()
        copied.append(key)

    model.load_state_dict(new)
    print(f"warm start: {len(copied)} tensors copied, {len(seeded)} reshaped/seeded")
    print(f"  seeded: {', '.join(seeded)}")


def make_probe(device, size, n_rep=1, every=3):
    """Lower is better: how far generated maps miss the conditioning asked for.

    Sampling has no KV cache, so each call is size**2 sequential forwards —
    measured at 195s for a batch of 6, which dominated the epoch. One sample
    per point every few epochs keeps the selector honest without paying that
    every time.
    """
    points = [(0.06, 0.05), (0.14, 0.20), (0.22, 0.35)]
    cond = torch.tensor(
        [[d, c, 0.23, 0.15, 0.0, 0.34, 0.19] for d, c in points for _ in range(n_rep)],
        dtype=torch.float32, device=device,
    )
    blank = {"d_err": float("nan"), "clust_err": float("nan"),
             "coup_gap": float("nan"), "clust_hi": float("nan")}
    state = {"calls": 0, "last": (float("inf"), blank)}

    def probe(model):
        state["calls"] += 1
        if (state["calls"] - 1) % every != 0:
            return state["last"]
        was_training = model.training
        model.eval()
        g = model.generate(cond, size, size, greedy=False, temperature=1.0)
        g = g.cpu().numpy().reshape(len(points), n_rep, size, size)
        d_err, m_err, morans, coup = [], [], [], []
        for (d_ask, c_ask), maps in zip(points, g):
            faulty = maps != NONE_IDX
            d_err.append(abs(faulty.mean() - d_ask))
            mi = float(np.mean([morans_i(f) for f in faulty]))
            morans.append(mi)
            m_err.append(abs(mi - c_ask))
            coup.append(np.nanmean([coupling_adjacency(x) for x in maps]))
        if was_training:
            model.train()
        # Coupling adjacency belongs in the selector, not just the report: an
        # earlier run stopped both arms on a criterion blind to it, then claimed
        # a difference in it. Target is 1.0, so the gap below 1 is the penalty.
        coup_gap = float(1.0 - np.nanmean(coup)) if not np.all(np.isnan(coup)) else 1.0
        detail = {"d_err": float(np.mean(d_err)), "clust_err": float(np.mean(m_err)),
                  "coup_gap": coup_gap, "clust_hi": morans[-1]}
        state["last"] = (detail["d_err"] + detail["clust_err"] + coup_gap, detail)
        return state["last"]

    return probe


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data_generated/rram_finetune.pkl")
    p.add_argument("--pretrained", default="checkpoints/pretrain_v2/best.pt")
    p.add_argument("--scratch", action="store_true", help="random init, no wafer weights")
    p.add_argument("--checkpoint-dir", default="checkpoints/finetune_pretrained")
    p.add_argument("--log-dir", default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--freeze-epochs", type=int, default=2)
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--lr-body", type=float, default=3e-5)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--probe-every", type=int, default=3)
    p.add_argument("--seed", type=int, default=0,
                   help="seeds torch and the subtype warm-start offsets")
    p.add_argument("--seed-spread", type=float, default=1.0,
                   help="how far apart fault subtypes start, in units of the "
                        "source embedding's std; 0 reproduces the v1 behaviour")
    p.add_argument("--class-weighting", action="store_true",
                   help="inverse-frequency weights; distorts the generated distribution")
    args = p.parse_args()

    with open(args.data, "rb") as f:
        cache = pickle.load(f)
    size = cache["meta"]["size"]
    train_ds = RRAMDataset(cache["train"]["tokens"], cache["train"]["conditioning"])
    val_ds = RRAMDataset(cache["val"]["tokens"], cache["val"]["conditioning"])
    print(f"{args.data}: train={len(train_ds)} val={len(val_ds)} at {size}x{size}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = FaultDistributionTransformer(
        num_fault_types=config.NUM_FAULT_TYPES,
        num_cond_params=config.RRAM_NUM_COND_PARAMS,
        d_model=256, n_layers=8, n_heads=8,
    ).to(dev)
    print(f"{sum(q.numel() for q in model.parameters()):,} parameters")

    if args.scratch:
        print("SCRATCH: random init, no wafer weights (this is the control arm)")
    else:
        warm_start(model, args.pretrained, spread=args.seed_spread,
                   seed=args.seed)

    # Unweighted on purpose. This model is sampled from, not argmaxed, so the
    # objective should reproduce the data distribution rather than boost rare
    # classes. Inverse-frequency weights here span 555:1 against `none` and
    # made the model generate 44% faulty cells against the data's 14%, with
    # SA2 over-produced 25x. Rare-class weighting is a classification tool.
    weights = None
    if args.class_weighting:
        counts = torch.from_numpy(
            np.bincount(train_ds.tokens.ravel().astype(np.int64),
                        minlength=config.NUM_FAULT_TYPES)
        )
        weights = class_weights_from_counts(counts, dev, ignore_index=-100)
        print(f"class weights: {np.round(weights.cpu().numpy(), 3).tolist()}")
    else:
        print("unweighted cross-entropy (generative objective matches the data)")
    loss_fn = WeightedCrossEntropyLoss(weights)

    body = [q for n, q in model.named_parameters()
            if n.startswith(("blocks.", "pos_encoding.")) or n.startswith("film.proj.2")]
    body_ids = {id(q) for q in body}
    head = [q for q in model.parameters() if id(q) not in body_ids]
    optimizer = torch.optim.AdamW(
        [{"params": head, "lr": args.lr_head},
         {"params": body, "lr": args.lr_body}],
        weight_decay=config.WEIGHT_DECAY,
    )
    print(f"discriminative LR: head/embeddings {args.lr_head}, body {args.lr_body}")

    def on_epoch_start(trainer, epoch):
        # The freshly seeded head would otherwise push large gradients through
        # the pretrained body in the first epochs and wash out what transferred.
        if args.scratch or args.freeze_epochs == 0:
            return
        frozen = epoch < args.freeze_epochs
        for q in body:
            q.requires_grad_(not frozen)
        if epoch == 0:
            print(f"  body frozen for {args.freeze_epochs} epoch(s)")
        elif epoch == args.freeze_epochs:
            print(f"  body unfrozen at lr {args.lr_body}")

    cfg = TrainerConfig(
        batch_size=args.batch_size, num_epochs=args.epochs,
        rows=size, cols=size, none_idx=NONE_IDX,
        class_names=config.FAULT_TYPE_TO_IDX,
        early_stop_patience=args.patience,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir or args.checkpoint_dir.replace("checkpoints", "runs"),
        warmup_steps=200,
    )
    trainer = Trainer(model, train_ds, val_ds, cfg, loss_fn=loss_fn,
                      optimizer=optimizer,
                      probe_fn=make_probe(dev, size, every=args.probe_every),
                      on_epoch_start=on_epoch_start)
    print(f"device {trainer.device}; best checkpoint selected by probe, not loss")
    trainer.fit()


if __name__ == "__main__":
    main()
