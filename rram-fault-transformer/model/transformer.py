"""Conditional autoregressive transformer for fault distribution generation.

Architecture (Option A from the project spec — GPT-style, decoder-only):
  - Physical parameters -> single prefix "condition" token (ParameterEmbedding)
  - Fault-type tokens for cells (0,0)..(rows-1,cols-1) in row-major order,
    each combined with a learnable 2D (row, col) positional encoding
  - Causal self-attention over [condition_token, fault_token_0, ..., fault_token_{n-1}]
  - Linear head -> softmax over fault types (+ "no fault") at each position

No cross-attention is needed since the physical parameters are just
prepended as one extra prefix token rather than encoded separately.
"""

from __future__ import annotations

import torch
import torch.nn as nn

import config
from model.embeddings import CrossbarPositionalEncoding, FaultTokenEmbedding, ParameterEmbedding
from model.heads import FaultTypeHead


class FaultDistributionTransformer(nn.Module):
    def __init__(
        self,
        num_fault_types: int = config.NUM_FAULT_TYPES,
        num_cond_params: int = config.NUM_COND_PARAMS,
        d_model: int = config.D_MODEL,
        n_heads: int = config.N_HEADS,
        n_layers: int = config.N_LAYERS,
        dropout: float = config.DROPOUT,
        max_rows: int = 128,
        max_cols: int = 128,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_fault_types = num_fault_types

        self.param_embed = ParameterEmbedding(num_cond_params, d_model)
        self.pos_encoding = CrossbarPositionalEncoding(max_rows, max_cols, d_model)
        self.token_embed = FaultTokenEmbedding(num_fault_types, d_model)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = FaultTypeHead(d_model, num_fault_types)

    @staticmethod
    def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        return nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)

    def _decoder_input_sequence(
        self, params: torch.Tensor, tokens_in: torch.Tensor, pos: torch.Tensor
    ) -> torch.Tensor:
        """Build [condition_token, sos+pos0, tok(t0)+pos1, ..., tok(t_{n-2})+pos_{n-1}].

        tokens_in: (batch, seq_len-1) fault codes for positions 0..n-2, used
        as the (shifted) decoder input for predicting positions 1..n-1; the
        very first position (predicting cell (0,0)) is conditioned on SOS.
        """
        batch = params.shape[0]
        cond_tok = self.param_embed(params)  # (batch, 1, d_model)

        sos = self.token_embed.sos.expand(batch, -1, -1) + pos[0:1].unsqueeze(0)
        if tokens_in.shape[1] > 0:
            shifted_embed = self.token_embed(tokens_in) + pos[1 : tokens_in.shape[1] + 1].unsqueeze(0)
            fault_seq = torch.cat([sos, shifted_embed], dim=1)
        else:
            fault_seq = sos

        return torch.cat([cond_tok, fault_seq], dim=1)

    def forward(
        self, params: torch.Tensor, target_tokens: torch.Tensor, rows: int, cols: int
    ) -> torch.Tensor:
        """Teacher-forced training forward pass.

        Args:
            params: (batch, num_cond_params) normalized conditioning vector.
            target_tokens: (batch, rows*cols) ground-truth fault codes, row-major.
            rows, cols: crossbar shape for this batch (must be uniform within
                a batch — see data/dataset.py, which currently assumes this).

        Returns:
            logits: (batch, rows*cols, num_fault_types)
        """
        device = params.device
        pos = self.pos_encoding(rows, cols, device)  # (seq_len, d_model)

        tokens_in = target_tokens[:, :-1]
        x = self._decoder_input_sequence(params, tokens_in, pos)
        x = self.dropout(x)

        mask = self._causal_mask(x.shape[1], device)
        x = self.blocks(x, mask=mask, is_causal=True)
        x = self.ln_f(x)

        # Drop the output at the condition-token position; the remaining
        # `rows*cols` positions align 1:1 with target_tokens.
        logits = self.head(x[:, 1:, :])
        return logits

    @torch.no_grad()
    def generate(
        self,
        params: torch.Tensor,
        rows: int,
        cols: int,
        temperature: float = 1.0,
        greedy: bool = True,
    ) -> torch.Tensor:
        """Autoregressively sample a full fault map, cell by cell.

        Recomputes full attention at every step (no KV cache) — fine for
        16x16/32x32 crossbars, revisit if scaling to 64x64+ makes this slow.
        """
        self.eval()
        device = params.device
        batch = params.shape[0]
        seq_len = rows * cols
        pos = self.pos_encoding(rows, cols, device)

        generated = torch.zeros(batch, 0, dtype=torch.long, device=device)
        tokens_in = torch.zeros(batch, 0, dtype=torch.long, device=device)

        for t in range(seq_len):
            x = self._decoder_input_sequence(params, tokens_in, pos)
            mask = self._causal_mask(x.shape[1], device)
            h = self.blocks(x, mask=mask, is_causal=True)
            h = self.ln_f(h)
            logits = self.head(h[:, -1:, :])  # (batch, 1, num_fault_types)

            if greedy:
                next_token = logits.argmax(dim=-1)
            else:
                probs = torch.softmax(logits.squeeze(1) / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)

            generated = torch.cat([generated, next_token], dim=1)
            tokens_in = generated

        return generated  # (batch, rows*cols)
