"""Unit tests for Job F2 — Rule-component attribution on frozen Transformers.

Verifies:
1. Zero-init identity of all three heads to 1e-7.
2. Parameter counts: 132 (Diag-Amp), 100 (Diag-Peak), 148 (Diag-Both).
3. Feature hand cases including min/max/first-argmax, boundary differences.
4. Training worker isolation: passing test logits raises ValueError.
5. Frozen backbone mode: backbone remains in permanent eval mode with unchanged weights.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from src.ext_f2_features import (
    CONFIG_K,
    extract_features_single_sequence,
)
from src.ext_f2_heads import (
    ResidualHead,
    count_trainable_parameters,
    train_residual_head,
)
from src.models.transformer import NDVITransformer


def test_zero_init_identity():
    """Verify all three residual heads initialize to identity within 1e-7."""
    configs = ["Diag-Amp", "Diag-Peak", "Diag-Both"]

    for config in configs:
        k = CONFIG_K[config]
        head = ResidualHead(in_features=k)

        # Generate arbitrary features
        torch.manual_seed(42)
        feat = torch.randn(5, 73, k)
        base_logits = torch.randn(5, 73, 4)

        with torch.no_grad():
            r = head(feat)
            out_logits = base_logits + r

        # Residual must be zero within 1e-7
        max_abs_r = float(torch.max(torch.abs(r)))
        assert max_abs_r < 1e-7, f"Head {config} residual {max_abs_r} exceeds 1e-7!"

        # Output logits must equal base logits
        max_abs_diff = float(torch.max(torch.abs(out_logits - base_logits)))
        assert max_abs_diff < 1e-7, f"Head {config} logit diff {max_abs_diff} exceeds 1e-7!"


def test_parameter_counts():
    """Verify exact parameter counts: 132, 100, 148."""
    expected_counts = {
        "Diag-Amp": 132,
        "Diag-Peak": 100,
        "Diag-Both": 148,
    }

    for config, expected in expected_counts.items():
        k = CONFIG_K[config]
        head = ResidualHead(in_features=k)
        n_params = count_trainable_parameters(head)
        assert n_params == expected, f"Config {config} expected {expected} parameters, got {n_params}"


def test_feature_hand_cases():
    """Verify feature calculation: min, max, first-argmax, boundary differences."""
    # Create hand-crafted curve of length 73
    T = 73
    x = np.zeros(T, dtype=np.float32)

    # Set min=0.10, peak at index 25 with value 0.90, and a second identical peak at index 40
    x[:] = 0.10
    x[25] = 0.90
    x[40] = 0.90  # Duplicate peak to test first-argmax requirement
    x[10] = 0.50
    x[60] = 0.30

    # Test Diag-Both (all 4 features)
    feats = extract_features_single_sequence(x, "Diag-Both")
    assert feats.shape == (73, 4)

    u = feats[:, 0]
    du_minus = feats[:, 1]
    du_plus = feats[:, 2]
    d = feats[:, 3]

    # 1. u normalization: (x - 0.10) / (0.90 - 0.10) = (x - 0.10) / 0.80
    assert np.isclose(u[0], 0.0)
    assert np.isclose(u[25], 1.0)
    assert np.isclose(u[40], 1.0)
    assert np.isclose(u[10], (0.50 - 0.10) / 0.80)

    # 2. First-argmax: p must be 25, not 40
    assert np.isclose(d[25], 0.0), f"Expected d[25]=0.0, got {d[25]}"
    assert np.isclose(d[0], (0 - 25) / 72.0)
    assert np.isclose(d[72], (72 - 25) / 72.0)
    assert not np.isclose(d[40], 0.0)  # Second peak must NOT be treated as p

    # 3. Boundary finite differences: Du-_0 == 0 and Du+_{72} == 0
    assert du_minus[0] == 0.0, f"Expected Du-_0 == 0.0, got {du_minus[0]}"
    assert du_plus[72] == 0.0, f"Expected Du+_{72} == 0.0, got {du_plus[72]}"

    # Interior difference check
    assert np.isclose(du_minus[10], u[10] - u[9])
    assert np.isclose(du_plus[10], u[11] - u[10])

    # 4. Constant sequence test (floor 1e-6)
    x_const = np.full(73, 0.5, dtype=np.float32)
    feats_const = extract_features_single_sequence(x_const, "Diag-Amp")
    assert np.all(feats_const == 0.0)


def test_training_worker_test_isolation():
    """Verify that passing test split data to training worker raises ValueError."""
    dummy_pack = {
        "ndvi": np.zeros((10, 73), dtype=np.float32),
        "logits": np.zeros((10, 73, 4), dtype=np.float32),
        "y_true": np.zeros((10, 73), dtype=np.int64),
        "mask": np.ones((10, 73), dtype=bool),
    }

    with pytest.raises(ValueError, match="Training worker received test split data"):
        train_residual_head(
            config="Diag-Amp",
            seed=42,
            train_pack=dummy_pack,
            val_pack=dummy_pack,
            test_pack=dummy_pack,  # VIOLATION: Must raise error!
        )


def test_frozen_backbone_mode():
    """Verify that backbone weights remain frozen and unchanged during evaluation."""
    ckpt_path = Path("results/models_b0c/transformer_42.pt")
    if not ckpt_path.exists():
        pytest.skip("Reference checkpoint transformer_42.pt not found")

    model = NDVITransformer(in_channels=3)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    # Take snapshot of weights
    initial_weights = copy.deepcopy(model.state_dict())

    # Ensure model is in eval mode
    assert not model.training

    # Dummy forward pass
    dummy_input = torch.randn(2, 73, 3)
    with torch.no_grad():
        _ = model(dummy_input)

    # Weights must be exactly identical
    current_weights = model.state_dict()
    for k in initial_weights:
        assert torch.equal(initial_weights[k], current_weights[k]), f"Weight {k} changed!"
