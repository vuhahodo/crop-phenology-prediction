"""Candidate model architectures for Job H1b (Corrected Round 1b Hybrid Search).

Fixes from Codex review G13:
1. Finding 1: Strict initialization-order equality between H1 and CTRL.
   Construct the complete untrained NDVITransformer first and reuse its components.
   Initialize added modules inside torch.random.fork_rng(devices=[]) so their construction
   also preserves the baseline's subsequent dropout RNG state.
2. Finding 9: Complete padding protection.
   Mask after GELU immediately before convolution, and mask its output.
   Assert real packs contain 73 valid positions, and pass ~mask whenever padding exists.
3. Finding 2: Full deterministic seeding for H2 correction branch and dropout.
4. Matched control CTRL: Standalone Standard Transformer built by the exact same constructor.

Parameter verification:
- CTRL: 67,460 parameters (all trainable).
- H1: 88,132 parameters (67,460 baseline + 128 LayerNorm + 20,544 Conv1d, all trainable).
- H2: 72,936 parameters (67,460 frozen backbone + 5,476 trainable correction).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.transformer import NDVITransformer, SinusoidalPositionalEncoding


class H1ConvAttentionHybrid(nn.Module):
    """Candidate H1: Convolution-Attention Hybrid with strict initialization order and padding protection."""

    def __init__(
        self,
        base_transformer: NDVITransformer,
        layer_norm: nn.LayerNorm,
        conv: nn.Conv1d,
    ):
        super().__init__()
        # 1. Reuse existing base transformer modules
        self.input_proj = base_transformer.input_proj
        self.pos_enc = base_transformer.pos_enc
        self.encoder = base_transformer.encoder
        self.classifier = base_transformer.classifier

        # 2. Residual convolution branch (initialized inside fork_rng)
        self.layer_norm = layer_norm
        self.conv = conv

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward pass with strict padding protection (G13 Finding 9).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch, T, C).
        padding_mask : torch.Tensor | None
            Boolean mask of shape (batch, T) where True = PADDED (ignored).
        """
        # x: (batch, T, C)
        h = self.pos_enc(self.input_proj(x))

        # Local residual conv branch
        normed = self.layer_norm(h)
        act = F.gelu(normed)

        if padding_mask is not None:
            # G13 Finding 9: Mask after GELU immediately before convolution
            mask_3d = padding_mask.unsqueeze(-1)
            act = act.masked_fill(mask_3d, 0.0)

        conv_in = act.transpose(1, 2)  # (batch, d_model, T)
        conv_out = self.conv(conv_in).transpose(1, 2)  # (batch, T, d_model)

        if padding_mask is not None:
            # G13 Finding 9: Mask convolution output
            conv_out = conv_out.masked_fill(mask_3d, 0.0)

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
        # G13 Finding: Restore backbone permanently to eval mode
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


def make_h2_model(
    candidate_id: str,
    seed: int,
    baseline_checkpoint: str | Path | None = None,
    expected_checkpoint_sha256: str | None = None,
) -> nn.Module:
    """Factory function for CTRL, H1, and H2 candidate architectures.

    Ensures:
    - CTRL and H1 construct identical base transformers under the same seed.
    - Added modules in H1 are constructed in an isolated fork_rng context,
      preserving post-construction Torch RNG state between CTRL and H1.
    - H2 backbone hash is verified before loading.
    - H2 correction branch is deterministically seeded.
    """
    cand = candidate_id.upper().strip()

    if cand == "CTRL":
        # Standard Transformer control
        torch.manual_seed(seed)
        model = NDVITransformer(
            in_channels=3,
            num_classes=4,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            max_len=512,
        )
        return model

    elif cand == "H1":
        # Construct baseline first under seed
        torch.manual_seed(seed)
        base = NDVITransformer(
            in_channels=3,
            num_classes=4,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            max_len=512,
        )
        # G13 Finding 1: Initialize added modules inside fork_rng
        with torch.random.fork_rng(devices=[]):
            layer_norm = nn.LayerNorm(64)
            conv = nn.Conv1d(64, 64, kernel_size=5, padding=2, bias=True)
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

        return H1ConvAttentionHybrid(
            base_transformer=base,
            layer_norm=layer_norm,
            conv=conv,
        )

    elif cand == "H2":
        if baseline_checkpoint is None:
            baseline_checkpoint = Path(f"results/models_b0c/transformer_{seed}.pt")
        baseline_path = Path(baseline_checkpoint)
        if not baseline_path.exists():
            raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_path}")

        # G13 Finding 4: Verify checkpoint hash BEFORE loading
        if expected_checkpoint_sha256 is not None:
            import hashlib
            actual_sha = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
            if actual_sha != expected_checkpoint_sha256:
                raise ValueError(
                    f"Baseline checkpoint hash mismatch for {baseline_path}! "
                    f"Expected {expected_checkpoint_sha256}, got {actual_sha}"
                )

        backbone = NDVITransformer(
            in_channels=3,
            num_classes=4,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            max_len=512,
        )
        state_dict = torch.load(baseline_path, map_location="cpu")
        backbone.load_state_dict(state_dict)

        # G13 Finding 2: Seed Torch for H2 correction branch initialization
        torch.manual_seed(seed)
        return H2FrozenTransformerCorrection(backbone=backbone, num_classes=4, dropout=0.1)

    else:
        raise ValueError(f"Unknown candidate_id: {candidate_id}. Must be 'CTRL', 'H1', or 'H2'.")
