"""CLI to pretrain the fault distribution transformer on cached wafer maps.

Stage 1 of two: learn spatial defect structure from MixedWM38 wafer maps
(32x32, 3 classes) before fine-tuning on RRAM crossbar faults. The cache is
built by ~/memrooster/Preprocessing-wafer.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data.dataset import load_wafer_pretrain, wafer_class_counts
from model.transformer import FaultDistributionTransformer
from training.losses import WeightedCrossEntropyLoss, class_weights_from_counts
from training.trainer import Trainer, TrainerConfig

DEFAULT_CACHE = os.environ.get("RRAM_WAFER_CACHE", os.path.expanduser(
    "~/memrooster/Preprocessing-wafer/outputs/wafer_pretrain.pkl"
))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=DEFAULT_CACHE)
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--d-model", type=int, default=config.D_MODEL)
    parser.add_argument("--n-layers", type=int, default=config.N_LAYERS)
    parser.add_argument("--n-heads", type=int, default=config.N_HEADS)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="train on only the first N samples of each split (smoke runs)",
    )
    parser.add_argument("--warmup-steps", type=int, default=config.WARMUP_STEPS)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="last",
        default=None,
        help="resume from <checkpoint-dir>/<tag>.pt (default tag: last)",
    )
    parser.add_argument("--checkpoint-dir", type=str, default=config.CHECKPOINT_DIR)
    parser.add_argument("--log-dir", type=str, default=config.LOG_DIR)
    args = parser.parse_args()

    datasets, meta = load_wafer_pretrain(args.data)
    size = meta["size"]
    train_ds, val_ds = datasets["train"], datasets["val"]

    counts = wafer_class_counts(train_ds, config.WAFER_NUM_CLASSES)
    total = counts.sum().item()
    print(f"Loaded {args.data}")
    print(f"  {size}x{size}, train={len(train_ds)} val={len(val_ds)}")
    for name, idx in config.WAFER_CLASSES.items():
        print(f"  class {idx} {name:>8}: {counts[idx].item() / total:.4f} of tokens")
    if meta["dead_cond_columns"]:
        print(
            f"  NOTE: conditioning {meta['dead_cond_columns']} is constant in this "
            f"cache — carries no signal, kept only so the 3-dim head matches the "
            f"RRAM fine-tune stage."
        )

    if args.limit:
        train_ds = Subset(train_ds, range(min(args.limit, len(train_ds))))
        val_ds = Subset(val_ds, range(min(args.limit // 4 or 1, len(val_ds))))
        print(f"  --limit: train={len(train_ds)} val={len(val_ds)}")

    model = FaultDistributionTransformer(
        num_fault_types=config.WAFER_NUM_CLASSES,
        num_cond_params=config.WAFER_NUM_COND_PARAMS,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters "
          f"(d_model={args.d_model} n_layers={args.n_layers} n_heads={args.n_heads})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = class_weights_from_counts(
        counts, device, ignore_index=config.WAFER_IGNORE_INDEX
    )
    print(f"  class weights (no-cell masked out): {weights.tolist()}")
    loss_fn = WeightedCrossEntropyLoss(
        weights, ignore_index=config.WAFER_IGNORE_INDEX
    )

    trainer_cfg = TrainerConfig(
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        rows=size,
        cols=size,
        warmup_steps=args.warmup_steps,
        ignore_index=config.WAFER_IGNORE_INDEX,
        class_names=config.WAFER_CLASSES,
        none_idx=config.WAFER_HEALTHY_IDX,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
    )
    trainer = Trainer(model, train_ds, val_ds, trainer_cfg, loss_fn=loss_fn)
    if args.resume:
        trainer.load_checkpoint(os.path.join(args.checkpoint_dir, f"{args.resume}.pt"))
    print(f"Training on device: {trainer.device}")
    trainer.fit()


if __name__ == "__main__":
    main()
