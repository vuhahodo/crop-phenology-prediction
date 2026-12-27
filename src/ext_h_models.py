"""src/ext_h_models.py — Candidate Hybrid Architectures for Job H1 (Bounded Hybrid Search).

Candidate H1: Convolution-Attention Hybrid
- Baseline NDVITransformer input projection and positional encoding (d_model=64)
- Added LayerNorm(64), GELU, and Conv1d(64, 64, kernel_size=5, padding=2, bias=True)
- h' = h + conv(GELU(layer_norm(h)))
- Conv weights and bias initialized to zero.
- Total / trainable parameters: 88,132.

Candidate H2: Frozen Transformer plus Local Correction
- Baseline NDVITransformer loaded from results/models_b0c/transformer_{seed}.pt
- All backbone parameters frozen (requires_grad=False) and permanently in eval mode.
- NDVI-only branch (channel 0): Conv1d(1, 32, k=5, p=2) -> ReLU -> Dropout(0.1)
  -> Conv1d(32, 32, k=5, d=2, p=4) -> ReLU -> Dropout(0.1) -> Linear(32, 4).
- Final Linear weights and bias initialized to zero.
- Total parameters: 72,936; Trainable: 5,476; Frozen: 67,460.

This module is strictly import-safe.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.transformer import NDVITransformer, SinusoidalPositionalEncoding


class H1ConvAttentionHybrid(nn.Module):
    """Candidate H1: Convolution-Attention Hybrid."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 4,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_len: int = 512,
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        
        # Added hybrid block
        self.layer_norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, bias=True)
        # Exact zero initialization
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # x: (batch, T, C)
        h = self.pos_enc(self.input_proj(x))
        if padding_mask is not None:
            # Zero padded inputs before convolution
            h_masked = h.masked_fill(padding_mask.unsqueeze(-1), 0.0)
            normed = self.layer_norm(h_masked)
            act = F.gelu(normed)
            conv_in = act.transpose(1, 2)  # (batch, d_model, T)
            conv_out = self.conv(conv_in).transpose(1, 2)  # (batch, T, d_model)
            conv_out = conv_out.masked_fill(padding_mask.unsqueeze(-1), 0.0)
            h = h + conv_out
        else:
            normed = self.layer_norm(h)
            act = F.gelu(normed)
            conv_out = self.conv(act.transpose(1, 2)).transpose(1, 2)
            h = h + conv_out

        out = self.encoder(h, src_key_padding_mask=padding_mask)
        return self.classifier(out)


class H2FrozenTransformerCorrection(nn.Module):
    """Candidate H2: Frozen Transformer plus Local NDVI-only Correction."""

    def __init__(
        self,
        backbone: NDVITransformer,
        num_classes: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = backbone
        # Permanently freeze backbone parameters
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        # NDVI-only correction branch: channel 0
        self.conv1 = nn.Conv1d(1, 32, kernel_size=5, padding=2, bias=True)
        self.act1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(32, 32, kernel_size=5, dilation=2, padding=4, bias=True)
        self.act2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        self.correction_linear = nn.Linear(32, num_classes, bias=True)

        # Exact zero initialization of final linear layer
        nn.init.zeros_(self.correction_linear.weight)
        nn.init.zeros_(self.correction_linear.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        # Restore backbone permanently to eval mode
        self.backbone.eval()
        return self

    def _forward_correction(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Channel 0: NDVI (batch, T, 1) -> transpose to (batch, 1, T)
        ndvi = x[:, :, 0:1].transpose(1, 2)
        if padding_mask is not None:
            mask_2d = padding_mask.unsqueeze(1)  # (batch, 1, T)
            ndvi = ndvi.masked_fill(mask_2d, 0.0)
            r = self.drop1(self.act1(self.conv1(ndvi)))
            r = r.masked_fill(mask_2d, 0.0)
            r = self.drop2(self.act2(self.conv2(r)))
            r = r.masked_fill(mask_2d, 0.0)
            r = r.transpose(1, 2)  # (batch, T, 32)
            corr_logits = self.correction_linear(r)
            corr_logits = corr_logits.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        else:
            r = self.drop1(self.act1(self.conv1(ndvi)))
            r = self.drop2(self.act2(self.conv2(r)))
            corr_logits = self.correction_linear(r.transpose(1, 2))
        return corr_logits

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        with torch.no_grad():
            backbone_logits = self.backbone(x, padding_mask=padding_mask)
        corr_logits = self._forward_correction(x, padding_mask=padding_mask)
        return backbone_logits + corr_logits

    def forward_with_residual(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            backbone_logits = self.backbone(x, padding_mask=padding_mask)
        corr_logits = self._forward_correction(x, padding_mask=padding_mask)
        return backbone_logits + corr_logits, corr_logits


def make_h_model(
    candidate_id: str,
    seed: int,
    baseline_checkpoint: str | Path | None = None,
) -> nn.Module:
    """Factory function for H1 and H2 candidate architectures."""
    cand = candidate_id.upper().strip()
    if cand == "H1":
        return H1ConvAttentionHybrid(
            in_channels=3,
            num_classes=4,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            seed=seed,
        )
    elif cand == "H2":
        if baseline_checkpoint is None:
            baseline_checkpoint = Path(f"results/models_b0c/transformer_{seed}.pt")
        baseline_path = Path(baseline_checkpoint)
        if not baseline_path.exists():
            raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_path}")

        backbone = NDVITransformer(
            in_channels=3,
            num_classes=4,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
        )
        state_dict = torch.load(baseline_path, map_location="cpu")
        backbone.load_state_dict(state_dict)
        return H2FrozenTransformerCorrection(backbone=backbone, num_classes=4, dropout=0.1)
    else:
        raise ValueError(f"Unknown candidate_id: {candidate_id}. Must be 'H1' or 'H2'.")
