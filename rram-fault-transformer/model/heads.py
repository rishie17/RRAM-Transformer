"""Output heads for the fault distribution transformer."""

from __future__ import annotations

import torch
import torch.nn as nn

import config


class FaultTypeHead(nn.Module):
    """Classification head: predicts fault type logits for each position."""

    def __init__(self, d_model: int = config.D_MODEL, num_fault_types: int = config.NUM_FAULT_TYPES):
        super().__init__()
        self.proj = nn.Linear(d_model, num_fault_types)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: (batch, seq_len, d_model) -> (batch, seq_len, num_fault_types)"""
        return self.proj(hidden)


class SeverityHead(nn.Module):
    """Optional auxiliary head: predicts a scalar fault severity/magnitude
    per cell (e.g. how far off the resistance state is). Not used by the
    primary loss; wire in via training/losses.py if/when severity labels
    are available from the generator."""

    def __init__(self, d_model: int = config.D_MODEL):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: (batch, seq_len, d_model) -> (batch, seq_len)"""
        return self.proj(hidden).squeeze(-1)
