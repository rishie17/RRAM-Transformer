"""Evaluation metrics for fault-type prediction."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import config


@torch.no_grad()
def fault_type_accuracy(logits: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Overall and per-class accuracy.

    logits: (batch, seq_len, num_fault_types), target: (batch, seq_len)
    Returns {'overall': ..., 'SA0': ..., 'SA1': ..., ...} (NaN for classes
    absent from this batch).
    """
    preds = logits.argmax(dim=-1)
    correct = preds == target

    result = {"overall": correct.float().mean().item()}
    for name, idx in config.FAULT_TYPE_TO_IDX.items():
        mask = target == idx
        if mask.sum() == 0:
            result[name] = float("nan")
        else:
            result[name] = correct[mask].float().mean().item()
    return result


@torch.no_grad()
def defect_rate_error(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Mean absolute error between predicted and target defect rate
    (fraction of non-'none' cells), averaged over the batch."""
    none_idx = config.FAULT_TYPE_TO_IDX["none"]
    preds = logits.argmax(dim=-1)

    pred_rate = (preds != none_idx).float().mean(dim=1)
    target_rate = (target != none_idx).float().mean(dim=1)

    return (pred_rate - target_rate).abs().mean().item()


@torch.no_grad()
def fault_type_kl_divergence(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    """KL(target_dist || predicted_dist) over the fault-type marginal
    distribution, pooled across the whole batch. Measures whether the
    model's overall fault-type mix matches the data, independent of
    per-cell spatial accuracy."""
    num_classes = logits.shape[-1]
    preds = logits.argmax(dim=-1).reshape(-1)
    target = target.reshape(-1)

    pred_counts = torch.bincount(preds, minlength=num_classes).float()
    target_counts = torch.bincount(target, minlength=num_classes).float()

    pred_dist = pred_counts / pred_counts.sum().clamp_min(eps)
    target_dist = target_counts / target_counts.sum().clamp_min(eps)

    return F.kl_div(
        (pred_dist + eps).log(), target_dist + eps, reduction="sum"
    ).item()


@torch.no_grad()
def spatial_cluster_score(fault_map: torch.Tensor) -> float:
    """Fraction of faulty cells that have at least one faulty
    4-neighbor — a cheap proxy for 'do faults cluster' (higher = more
    clustered) usable during training without full spatial-stats machinery.

    fault_map: (rows, cols) int tensor of fault-type codes (single sample).
    """
    none_idx = config.FAULT_TYPE_TO_IDX["none"]
    faulty = fault_map != none_idx
    if faulty.sum() == 0:
        return float("nan")

    padded = F.pad(faulty.float(), (1, 1, 1, 1))
    neighbor_faulty = (
        padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
    )
    has_faulty_neighbor = (neighbor_faulty > 0) & faulty

    return has_faulty_neighbor.float().sum().item() / faulty.float().sum().item()
