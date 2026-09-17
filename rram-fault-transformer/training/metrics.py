"""Evaluation metrics for fault-type prediction."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import config


@torch.no_grad()
def fault_type_accuracy(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_names: dict[str, int] | None = None,
    ignore_index: int = -100,
) -> dict[str, float]:
    """Overall and per-class accuracy.

    logits: (batch, seq_len, num_fault_types), target: (batch, seq_len)
    Returns {'overall': ..., 'SA0': ..., 'SA1': ..., ...} (NaN for classes
    absent from this batch). Positions equal to `ignore_index` are excluded,
    so 'overall' matches whatever the loss actually scored.
    """
    if class_names is None:
        class_names = config.FAULT_TYPE_TO_IDX

    preds = logits.argmax(dim=-1)
    correct = preds == target
    scored = target != ignore_index

    result = {
        "overall": correct[scored].float().mean().item()
        if scored.any()
        else float("nan")
    }
    for name, idx in class_names.items():
        mask = (target == idx) & scored
        if mask.sum() == 0:
            result[name] = float("nan")
        else:
            result[name] = correct[mask].float().mean().item()
    return result


@torch.no_grad()
def defect_rate_error(
    logits: torch.Tensor,
    target: torch.Tensor,
    none_idx: int | None = None,
    ignore_index: int = -100,
) -> float:
    """Mean absolute error between predicted and target defect rate
    (fraction of scored cells that are not `none_idx`), averaged over the
    batch. Positions equal to `ignore_index` are excluded from both the
    numerator and the denominator, so a map's rate is measured over real
    cells rather than diluted by masked-out padding."""
    if none_idx is None:
        none_idx = config.FAULT_TYPE_TO_IDX["none"]
    preds = logits.argmax(dim=-1)

    scored = (target != ignore_index).float()
    denom = scored.sum(dim=1).clamp_min(1.0)

    pred_rate = (((preds != none_idx).float()) * scored).sum(dim=1) / denom
    target_rate = (((target != none_idx).float()) * scored).sum(dim=1) / denom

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
