"""tests/ext_test_w3.py — Unit test for truly causal 1D-CNN vs old symmetric-padded 1D-CNN (Job W3).

Verifies:
1. Perturbing inputs at t >= 40 leaves outputs at t < 40 EXACTLY unchanged (diff == 0.0)
   for CausalNDVICNN1D, but strictly changes them for the old NDVICNN1D (diff > 0.0).
2. Quantifies the receptive-field leak of the old model: single-step perturbation at t=40
   leaks 14 steps into the past (affecting t=26..39), matching sum of ((k-1)*d)//2 = 2 + 4 + 8 = 14.
3. Preserves sequence length across multiple input dimensions.
"""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.cnn1d import NDVICNN1D
from src.ext_w3_causal_cnn import CausalNDVICNN1D, CausalConvBlock


def test_perturbation_causality_t40():
    """T-W3 core requirement:

    Perturbing inputs at t >= 40 must leave outputs at t < 40 EXACTLY unchanged
    for the new CausalNDVICNN1D, and must change them for the old NDVICNN1D.
    """
    torch.manual_seed(42)
    old_model = NDVICNN1D(in_channels=3, channels=(64, 64, 80), dilations=(1, 2, 4)).eval()
    new_model = CausalNDVICNN1D(in_channels=3, channels=(64, 64, 80), dilations=(1, 2, 4)).eval()

    batch_size = 4
    T = 73
    C = 3
    cutoff = 40

    x = torch.randn(batch_size, T, C)
    x_pert = x.clone()
    # Add large, non-zero perturbation strictly to future timesteps t >= cutoff
    noise = torch.randn(batch_size, T - cutoff, C) * 5.0 + 2.0
    x_pert[:, cutoff:, :] += noise

    with torch.no_grad():
        out_old = old_model(x)
        out_old_pert = old_model(x_pert)
        diff_old = (out_old[:, :cutoff, :] - out_old_pert[:, :cutoff, :]).abs().max().item()

        out_new = new_model(x)
        out_new_pert = new_model(x_pert)
        diff_new = (out_new[:, :cutoff, :] - out_new_pert[:, :cutoff, :]).abs().max().item()

    # Old model MUST leak future information into t < 40
    assert diff_old > 1e-2, f"Old model was expected to leak into t<40, got diff {diff_old}"

    # New model MUST have EXACTLY zero difference for all t < 40
    assert diff_new == 0.0, f"New causal model leaked into t<40! Max diff: {diff_new}"


def test_single_impulse_leak_depth():
    """Verify the exact leak window of the old model vs new causal model.

    Old model uses symmetric padding (k-1)*d//2 per layer:
      Layer 1 (k=5, d=1): right pad = 2
      Layer 2 (k=5, d=2): right pad = 4
      Layer 3 (k=5, d=4): right pad = 8
      Total rightward expansion = 2 + 4 + 8 = 14 timesteps.
    An impulse at t=40 therefore leaks back to 40 - 14 = 26.
    """
    torch.manual_seed(123)
    old_model = NDVICNN1D(in_channels=3, channels=(64, 64, 80), dilations=(1, 2, 4)).eval()
    new_model = CausalNDVICNN1D(in_channels=3, channels=(64, 64, 80), dilations=(1, 2, 4)).eval()

    B, T, C = 1, 73, 3
    x = torch.zeros(B, T, C)
    x_pert = x.clone()
    # Impulse strictly at t=40
    x_pert[:, 40, :] = 10.0

    with torch.no_grad():
        old_diff = (old_model(x) - old_model(x_pert)).abs().sum(dim=-1)[0]
        new_diff = (new_model(x) - new_model(x_pert)).abs().sum(dim=-1)[0]

    affected_old = torch.where(old_diff > 1e-6)[0].tolist()
    affected_new = torch.where(new_diff > 1e-6)[0].tolist()

    # Old model affects timesteps starting at 26 (40 - 14)
    earliest_old = min(affected_old)
    assert earliest_old == 26, f"Expected earliest affected timestep 26, got {earliest_old}"
    leak_steps = 40 - earliest_old
    assert leak_steps == 14, f"Expected leak of 14 steps, got {leak_steps}"

    # New model has NO affected timesteps strictly before 40
    earliest_new = min(affected_new)
    assert earliest_new == 40, f"Expected earliest affected timestep 40 for causal model, got {earliest_new}"
    assert all(t >= 40 for t in affected_new), "Causal model affected timesteps prior to t=40!"


def test_causal_cnn_shapes_and_residuals():
    """Verify that sequence length and class dimensions are preserved exactly."""
    model = CausalNDVICNN1D(in_channels=3, num_classes=4, channels=(32, 64, 64), dilations=(1, 2, 4)).eval()

    for length in [20, 50, 73, 100]:
        x = torch.randn(2, length, 3)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, length, 4), f"Shape mismatch for length {length}: {out.shape}"


def test_causal_conv_block_pad():
    """Verify CausalConvBlock pad_left math and output length preservation."""
    block = CausalConvBlock(in_ch=16, out_ch=32, kernel_size=5, dilation=3).eval()
    expected_pad = (5 - 1) * 3  # 12
    assert block.pad_left == expected_pad

    x = torch.randn(2, 16, 73)
    out = block(x)
    assert out.shape == (2, 32, 73)
