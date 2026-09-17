"""Loss functions for fault-type prediction.

The "no fault" class dominates (e.g. ~98% of cells at a 2% defect rate), so
plain cross-entropy would let the model collapse to predicting "no fault"
everywhere. Two options are provided: class-weighted CE (simple, stable)
and focal loss (down-weights easy/majority examples more aggressively).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


def class_weights_from_config(
    device: torch.device,
    none_weight: float = 1.0,
    fault_weight: float = 10.0,
) -> torch.Tensor:
    """Flat weighting: the 'none' class gets `none_weight`, every fault
    type gets `fault_weight`. Simple starting point — tune against the
    actual class frequencies in the generated dataset (see
    training/metrics.py's per-class accuracy) rather than guessing.
    """
    weights = torch.full((config.NUM_FAULT_TYPES,), fault_weight, device=device)
    weights[config.FAULT_TYPE_TO_IDX["none"]] = none_weight
    return weights


def class_weights_from_counts(
    counts: torch.Tensor,
    device: torch.device,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Inverse-frequency weights normalized to mean 1.0 over the scored
    classes. `ignore_index`, and any class absent from `counts`, gets
    weight 0 so a miscounted class can never silently dominate.

    Preferred over `class_weights_from_config` when real label counts are
    available: the wafer stage's healthy/faulty split is ~68/32, where the
    10x fault weight tuned for sparse RRAM defects would badly over-predict.
    """
    counts = counts.to(device=device, dtype=torch.float)
    scored = counts > 0
    if 0 <= ignore_index < counts.numel():
        scored[ignore_index] = False

    weights = torch.zeros_like(counts)
    weights[scored] = 1.0 / counts[scored]
    weights[scored] /= weights[scored].mean()
    return weights


class WeightedCrossEntropyLoss(nn.Module):
    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """logits: (batch, seq_len, num_fault_types), target: (batch, seq_len)"""
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1),
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al. 2017): down-weights well-classified
    (typically majority "none") examples via (1-p_t)^gamma."""

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: torch.Tensor | None = None,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("class_weights", class_weights)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.reshape(-1, logits.shape[-1])
        target = target.reshape(-1)

        keep = target != self.ignore_index
        if not keep.any():
            return logits.sum() * 0.0
        logits = logits[keep]
        target = target[keep]

        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        target_log_probs = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(1, target.unsqueeze(1)).squeeze(1)

        focal_term = (1 - target_probs) ** self.gamma
        loss = -focal_term * target_log_probs

        if self.class_weights is not None:
            loss = loss * self.class_weights[target]

        return loss.mean()


class DefectRateConsistencyLoss(nn.Module):
    """Auxiliary loss: the model's predicted defect rate (fraction of
    non-'none' predictions) should match the input conditioning defect_rate."""

    def __init__(self, none_idx: int = config.FAULT_TYPE_TO_IDX["none"]):
        super().__init__()
        self.none_idx = none_idx

    def forward(self, logits: torch.Tensor, target_defect_rate: torch.Tensor) -> torch.Tensor:
        """logits: (batch, seq_len, num_fault_types),
        target_defect_rate: (batch,) in [0, 1]"""
        probs = F.softmax(logits, dim=-1)
        p_fault = 1 - probs[..., self.none_idx]  # (batch, seq_len)
        predicted_rate = p_fault.mean(dim=1)  # (batch,)
        return F.mse_loss(predicted_rate, target_defect_rate)
