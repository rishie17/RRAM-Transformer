"""Input embeddings for the fault distribution transformer."""

from __future__ import annotations

import torch
import torch.nn as nn

import config


class ParameterEmbedding(nn.Module):
    """Projects the physical conditioning vector to d_model, then it's
    used as a single prefix token that fault-token generation attends to."""

    def __init__(self, num_params: int = config.NUM_COND_PARAMS, d_model: int = config.D_MODEL):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(num_params, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        """params: (batch, num_params) -> (batch, 1, d_model)"""
        return self.proj(params).unsqueeze(1)


class CrossbarPositionalEncoding(nn.Module):
    """Learnable 2D positional encoding for crossbar cell positions.

    Cell (i, j) gets row_embed[i] + col_embed[j]. This matters because
    edge/corner cells have different defect probabilities than interior
    cells (see data/generator.py's spatial model), so plain 1D sequence
    position isn't enough signal.
    """

    def __init__(
        self,
        max_rows: int,
        max_cols: int,
        d_model: int = config.D_MODEL,
    ):
        super().__init__()
        self.max_rows = max_rows
        self.max_cols = max_cols
        self.row_embed = nn.Embedding(max_rows, d_model)
        self.col_embed = nn.Embedding(max_cols, d_model)

    def forward(self, rows: int, cols: int, device: torch.device) -> torch.Tensor:
        """Returns (rows*cols, d_model) positional encoding in row-major
        order, to be added to the fault-token embeddings."""
        row_ids = torch.arange(rows, device=device).repeat_interleave(cols)
        col_ids = torch.arange(cols, device=device).repeat(rows)
        return self.row_embed(row_ids) + self.col_embed(col_ids)


class FaultTokenEmbedding(nn.Module):
    """Learnable embedding for each fault-type token, plus a start-of-
    sequence embedding used as the first decoder input (predicting the
    fault type at cell (0,0))."""

    def __init__(
        self,
        num_fault_types: int = config.NUM_FAULT_TYPES,
        d_model: int = config.D_MODEL,
    ):
        super().__init__()
        self.token_embed = nn.Embedding(num_fault_types, d_model)
        self.sos = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.sos, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (batch, seq_len) fault-type codes -> (batch, seq_len, d_model)"""
        return self.token_embed(tokens)
