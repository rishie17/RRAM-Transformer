"""CLI to train the fault distribution transformer on a generated dataset."""

from __future__ import annotations

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from data.dataset import FaultDistributionDataset, split_dataset
from model.transformer import FaultDistributionTransformer
from training.trainer import Trainer, TrainerConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(config.DATA_DIR, "fault_distributions.pkl"),
    )
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    with open(args.data, "rb") as f:
        samples = pickle.load(f)
    print(f"Loaded {len(samples)} samples from {args.data}")

    train_samples, val_samples, _test_samples = split_dataset(samples)
    train_ds = FaultDistributionDataset(train_samples, augment=not args.no_augment)
    val_ds = FaultDistributionDataset(val_samples, augment=False)
    print(f"train={len(train_ds)} val={len(val_ds)}")

    model = FaultDistributionTransformer()

    trainer_cfg = TrainerConfig(
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        rows=samples[0].rows,
        cols=samples[0].cols,
    )
    trainer = Trainer(model, train_ds, val_ds, trainer_cfg)
    print(f"Training on device: {trainer.device}")
    trainer.fit()


if __name__ == "__main__":
    main()
