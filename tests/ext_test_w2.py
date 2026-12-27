"""tests/ext_test_w2.py — Unit tests for T-W2 gate diagnostics and intervention functions.

Tests intervention functions on synthetic tensors and dummy models.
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

from src.models.cba_phenonet import CBAPhenoNet
from src.b0_scalar_gate import TransformerScalarGate
from src.ext_w2_gate_diag import (
    extract_gate_curve,
    apply_gate_mean_hook,
    apply_gate_ones_hook,
    apply_gate_shuffled_hook,
    transform_inputs,
)


def test_gate_extraction_shape_and_range():
    """Verify that gate extraction returns 73 points bounded in [0, 1]."""
    model = CBAPhenoNet(in_channels=3)
    grid_doy = np.arange(1, 365, 5)  # 73 steps
    g = extract_gate_curve(model, layer_idx=0, grid_doy=grid_doy)
    assert g.shape == (73,)
    assert np.all(g >= 0.0)
    assert np.all(g <= 1.0)


def test_apply_gate_mean_hook():
    """Verify that apply_gate_mean_hook makes gate output constant over time."""
    model = CBAPhenoNet(in_channels=3)
    model.eval()

    # Input tensor (batch=2, T=73, C=3)
    x = torch.randn(2, 73, 3)
    doy = x[:, :, 1:3]

    # Without hook, gate output has variation over time
    with torch.no_grad():
        orig_gate_out = model.layers[0].gate.gate(doy)  # (2, 73, 1)

    handles = apply_gate_mean_hook(model)
    with torch.no_grad():
        hooked_gate_out = model.layers[0].gate.gate(doy)

    for h in handles:
        h.remove()

    # In hooked_gate_out, all timesteps within a sample should be identical
    time_sd = hooked_gate_out.std(dim=1).max().item()
    assert time_sd < 1e-6
    # Mean across time should match the mean of the original gate output
    orig_mean = orig_gate_out.mean(dim=1)
    hooked_mean = hooked_gate_out.mean(dim=1)
    torch.testing.assert_close(orig_mean, hooked_mean, atol=1e-5, rtol=1e-5)


def test_apply_gate_ones_hook():
    """Verify that apply_gate_ones_hook sets gate values to 1.0."""
    model = CBAPhenoNet(in_channels=3)
    model.eval()
    x = torch.randn(2, 73, 3)
    doy = x[:, :, 1:3]

    handles = apply_gate_ones_hook(model)
    with torch.no_grad():
        hooked_gate_out = model.layers[0].gate.gate(doy)

    for h in handles:
        h.remove()

    torch.testing.assert_close(hooked_gate_out, torch.ones_like(hooked_gate_out))


def test_apply_gate_shuffled_hook():
    """Verify that apply_gate_shuffled_hook permutes gate values across days."""
    model = CBAPhenoNet(in_channels=3)
    model.eval()
    x = torch.randn(2, 73, 3)
    doy = x[:, :, 1:3]

    with torch.no_grad():
        orig_out = model.layers[0].gate.gate(doy)

    handles = apply_gate_shuffled_hook(model, seed=42)
    with torch.no_grad():
        shuf_out = model.layers[0].gate.gate(doy)

    for h in handles:
        h.remove()

    # Values must be the same multiset, just reordered
    orig_sorted, _ = torch.sort(orig_out, dim=1)
    shuf_sorted, _ = torch.sort(shuf_out, dim=1)
    torch.testing.assert_close(orig_sorted, shuf_sorted, atol=1e-5, rtol=1e-5)


def test_scalar_gate_hook():
    """Verify that apply_gate_ones_hook bypasses scalar gate attenuation."""
    model = TransformerScalarGate(in_channels=3)
    model.eval()
    x = torch.randn(2, 73, 3)
    h_enc = torch.randn(2, 73, 64)
    doy = x[:, :, 1:3]

    # Without hook, layer.gate scales by sigmoid(val)
    with torch.no_grad():
        scaled_out = model.layers[0].gate(h_enc, doy)

    handles = apply_gate_ones_hook(model)
    with torch.no_grad():
        unscaled_out = model.layers[0].gate(h_enc, doy)

    for h in handles:
        h.remove()

    # Unscaled output should be exactly h_enc
    torch.testing.assert_close(unscaled_out, h_enc)


def test_transform_inputs_doy_zero():
    """Verify that doy_zero zeroes channels 1-2 while preserving channel 0."""
    X = np.random.randn(5, 73, 3).astype(np.float32)
    doy_arr = np.tile(np.arange(1, 365, 5), (5, 1))

    X_mod = transform_inputs(X, doy_arr, "doy_zero")
    # Channel 0 must be identical
    np.testing.assert_array_equal(X_mod[:, :, 0], X[:, :, 0])
    # Channels 1-2 must be all zero
    np.testing.assert_array_equal(X_mod[:, :, 1:3], 0.0)


def test_transform_inputs_doy_shuffled():
    """Verify that doy_shuffled permutes time steps of channels 1-2."""
    X = np.random.randn(5, 73, 3).astype(np.float32)
    doy_arr = np.tile(np.arange(1, 365, 5), (5, 1))

    X_mod = transform_inputs(X, doy_arr, "doy_shuffled", seed=42)
    # Channel 0 must be identical
    np.testing.assert_array_equal(X_mod[:, :, 0], X[:, :, 0])
    # Channels 1-2 should be a permutation of the original values along time
    for i in range(5):
        orig_sorted = np.sort(X[i, :, 1:3], axis=0)
        mod_sorted = np.sort(X_mod[i, :, 1:3], axis=0)
        np.testing.assert_allclose(orig_sorted, mod_sorted, atol=1e-5)


def test_transform_inputs_doy_shifted_30d():
    """Verify that doy_shifted_30d applies +30d cyclical rotation."""
    X = np.random.randn(5, 73, 3).astype(np.float32)
    doy_arr = np.tile(np.arange(1, 365, 5), (5, 1))

    X_mod = transform_inputs(X, doy_arr, "doy_shifted_30d")
    np.testing.assert_array_equal(X_mod[:, :, 0], X[:, :, 0])
    # Cyclical sin^2 + cos^2 should still sum to 1
    sin_cos_sum = X_mod[:, :, 1] ** 2 + X_mod[:, :, 2] ** 2
    np.testing.assert_allclose(sin_cos_sum, 1.0, atol=1e-5)
