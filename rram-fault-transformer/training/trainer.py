"""Standard PyTorch training loop for the fault distribution transformer."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import config
from training.losses import WeightedCrossEntropyLoss, class_weights_from_config
from training.metrics import defect_rate_error, fault_type_accuracy


@dataclass
class TrainerConfig:
    batch_size: int = config.BATCH_SIZE
    learning_rate: float = config.LEARNING_RATE
    num_epochs: int = config.NUM_EPOCHS
    weight_decay: float = config.WEIGHT_DECAY
    warmup_steps: int = config.WARMUP_STEPS
    grad_clip_norm: float = config.GRAD_CLIP_NORM
    early_stop_patience: int = config.EARLY_STOP_PATIENCE
    checkpoint_dir: str = config.CHECKPOINT_DIR
    log_dir: str = config.LOG_DIR
    use_amp: bool = True
    rows: int = config.CROSSBAR_ROWS
    cols: int = config.CROSSBAR_COLS
    # Scoring vocabulary. Defaults describe the RRAM fault taxonomy; the wafer
    # pretraining stage overrides all three (see scripts/pretrain_wafer.py).
    ignore_index: int = -100
    class_names: Optional[dict] = None
    none_idx: Optional[int] = None


def _cosine_warmup_lr(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_dataset,
        val_dataset,
        trainer_config: TrainerConfig = TrainerConfig(),
        device: Optional[str] = None,
        loss_fn: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        probe_fn: Optional[callable] = None,
        on_epoch_start: Optional[callable] = None,
    ):
        # probe_fn(model) -> (score, dict); LOWER is better. When given, it
        # selects the best checkpoint instead of val loss, because a
        # conditional generator can improve its held-out likelihood while
        # getting worse at actually honouring the conditioning it is handed.
        self.probe_fn = probe_fn
        self.on_epoch_start = on_epoch_start
        self.model = model
        self.cfg = trainer_config
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)

        self.train_loader = DataLoader(
            train_dataset, batch_size=self.cfg.batch_size, shuffle=True, drop_last=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=self.cfg.batch_size, shuffle=False
        )

        if loss_fn is None:
            loss_fn = WeightedCrossEntropyLoss(
                class_weights_from_config(self.device),
                ignore_index=self.cfg.ignore_index,
            )
        self.loss_fn = loss_fn.to(self.device)

        self.optimizer = optimizer or torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )

        total_steps = len(self.train_loader) * self.cfg.num_epochs
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: _cosine_warmup_lr(step, self.cfg.warmup_steps, total_steps),
        )

        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.cfg.use_amp and self.device.type == "cuda"
        )
        self.writer = SummaryWriter(self.cfg.log_dir)

        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        self._global_step = 0
        self._epoch = 0
        self._best_val_loss = float("inf")
        self._epochs_without_improvement = 0

    def _run_batch(self, batch: dict, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
        params = batch["conditioning"].to(self.device)
        target = batch["target"].to(self.device)

        with torch.autocast(
            device_type=self.device.type,
            enabled=self.cfg.use_amp and self.device.type == "cuda",
        ):
            logits = self.model(params, target, self.cfg.rows, self.cfg.cols)
            loss = self.loss_fn(logits, target)

        return logits, loss

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            self.optimizer.zero_grad(set_to_none=True)
            logits, loss = self._run_batch(batch, train=True)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            self.writer.add_scalar("train/loss", loss.item(), self._global_step)
            self.writer.add_scalar(
                "train/lr", self.scheduler.get_last_lr()[0], self._global_step
            )
            total_loss += loss.item()
            self._global_step += 1

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0
        total_dre = 0.0
        for batch in self.val_loader:
            logits, loss = self._run_batch(batch, train=False)
            target = batch["target"].to(self.device)
            total_loss += loss.item()
            total_acc += fault_type_accuracy(
                logits,
                target,
                class_names=self.cfg.class_names,
                ignore_index=self.cfg.ignore_index,
            )["overall"]
            total_dre += defect_rate_error(
                logits,
                target,
                none_idx=self.cfg.none_idx,
                ignore_index=self.cfg.ignore_index,
            )

        n = len(self.val_loader)
        return {
            "loss": total_loss / n,
            "accuracy": total_acc / n,
            "defect_rate_error": total_dre / n,
        }

    def save_checkpoint(self, tag: str) -> str:
        path = os.path.join(self.cfg.checkpoint_dir, f"{tag}.pt")
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "global_step": self._global_step,
                "epoch": self._epoch,
                "best_val_loss": self._best_val_loss,
            },
            path,
        )
        return path

    def load_checkpoint(self, path: str) -> None:
        """Restore a run in place: weights, optimizer, LR schedule and epoch.

        Resuming from only the weights silently restarts the cosine schedule
        and the early-stop counter, which quietly undoes most of a long run.
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self._global_step = ckpt["global_step"]
        self._epoch = ckpt["epoch"] + 1
        self._best_val_loss = ckpt["best_val_loss"]
        print(
            f"resumed {path} at epoch {self._epoch} "
            f"(step {self._global_step}, best val {self._best_val_loss:.4f})"
        )

    def _log_epoch(self, epoch: int, train_loss: float, val: dict) -> None:
        """Append one row to metrics.csv — the source for the report figures."""
        path = os.path.join(self.cfg.checkpoint_dir, "metrics.csv")
        new = not os.path.exists(path)
        with open(path, "a") as f:
            if new:
                f.write("epoch,train_loss,val_loss,val_acc,defect_rate_err,probe\n")
            f.write(
                f"{epoch},{train_loss:.6f},{val['loss']:.6f},"
                f"{val['accuracy']:.6f},{val['defect_rate_error']:.6f},"
                f"{val.get('probe', float('nan')):.6f}\n"
            )

    def fit(self) -> None:
        for epoch in range(self._epoch, self.cfg.num_epochs):
            if self.on_epoch_start is not None:
                self.on_epoch_start(self, epoch)
            train_loss = self.train_epoch()
            val_metrics = self.validate()

            probe_note = ""
            if self.probe_fn is not None:
                score, detail = self.probe_fn(self.model)
                val_metrics["probe"] = score
                probe_note = " | probe " + " ".join(
                    f"{k} {v:.4f}" for k, v in detail.items()
                )

            print(
                f"epoch {epoch:3d} | train_loss {train_loss:.4f} | "
                f"val_loss {val_metrics['loss']:.4f} | "
                f"val_acc {val_metrics['accuracy']:.4f} | "
                f"defect_rate_err {val_metrics['defect_rate_error']:.4f}"
                f"{probe_note}"
            )
            self.writer.add_scalar("val/loss", val_metrics["loss"], epoch)
            self.writer.add_scalar("val/accuracy", val_metrics["accuracy"], epoch)
            self._epoch = epoch
            self._log_epoch(epoch, train_loss, val_metrics)

            selector = val_metrics.get("probe", val_metrics["loss"])
            if selector < self._best_val_loss:
                self._best_val_loss = selector
                self._epochs_without_improvement = 0
                self.save_checkpoint("best")
            else:
                self._epochs_without_improvement += 1

            self.save_checkpoint("last")

            if self._epochs_without_improvement >= self.cfg.early_stop_patience:
                print(f"early stopping at epoch {epoch} (no improvement for "
                      f"{self.cfg.early_stop_patience} epochs)")
                break

        self.writer.close()
