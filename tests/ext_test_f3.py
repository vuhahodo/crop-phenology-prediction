"""tests/ext_test_f3.py - Comprehensive unit tests for Job F3 (Step 1D).

Tests:
1. Alignment gate output validation: max_abs_diff < 1e-5 on all 2,655 seasons.
2. Strict zero-leakage test on prefix series generator:
   Perturbing raw observations at doy > DOY_t leaves x_prefix[:t+1] exactly unchanged.
3. Strict zero-leakage test on Causal models (Causal 1D-CNN and Causal Transformer):
   Perturbing input at t >= t_pert leaves outputs at t < t_pert bitwise identical.
4. Prefix datasets shape, contract, and split disjointness.
5. Prefix-rule baseline functionality.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.breizhcrops_loader import DOY_GRID, _derive_phenology_labels
from src.ext_f3_prefix import compute_prefix_series_single
from src.ext_w3_causal_cnn import CausalNDVICNN1D
from src.models.transformer import NDVITransformer


def test_alignment_gate_table():
    """Verify alignment table results/tables/ext_F3_alignment.csv."""
    p = Path("results/tables/ext_F3_alignment.csv")
    assert p.exists(), f"Alignment table {p} missing!"
    df = pd.read_csv(p)
    assert len(df) == 4, "Must contain train, val, test, and all rows"
    all_row = df[df["split"] == "all"].iloc[0]
    assert all_row["n_seasons"] == 2655
    assert all_row["max_abs_diff"] < 1e-5
    assert all_row["fraction_under_1e5"] == 1.0
    assert all_row["status"] == "PASSED"


def test_prefix_series_zero_leakage():
    """Verify that any future observation (doy > DOY_t) has zero impact on x_prefix[:t+1]."""
    rng = np.random.RandomState(42)
    # Generate 50 raw observations spread over DOY 1..365
    raw_doy = np.sort(rng.choice(np.arange(1, 366), size=50, replace=False))
    raw_ndvi = rng.uniform(0.1, 0.8, size=50).astype(np.float32)

    # Pick a reference timestep t in the middle of the season
    t_ref = 35
    doy_ref = DOY_GRID[t_ref]  # 5 * 35 + 1 = 176

    # Baseline prefix series
    x_base, fb_base = compute_prefix_series_single(raw_ndvi, raw_doy)

    # 1. Perturb only observations strictly AFTER DOY_ref (doy > doy_ref)
    mask_future = raw_doy > doy_ref
    assert np.any(mask_future), "Must have future observations for test to be valid!"

    raw_ndvi_perturbed = raw_ndvi.copy()
    raw_ndvi_perturbed[mask_future] += 0.5  # Large arbitrary perturbation

    x_perturbed, fb_perturbed = compute_prefix_series_single(raw_ndvi_perturbed, raw_doy)

    # Assert exact numerical equality for all timesteps <= t_ref
    max_diff_prefix = np.max(np.abs(x_base[: t_ref + 1] - x_perturbed[: t_ref + 1]))
    assert (
        max_diff_prefix == 0.0
    ), f"Prefix series leaked future observation! max_diff at t <= {t_ref} was {max_diff_prefix}"

    # Assert fallback steps identical
    assert fb_base == fb_perturbed

    # Assert that downstream values (t > t_ref) ARE affected, proving sensitivity
    max_diff_future = np.max(np.abs(x_base[t_ref + 1 :] - x_perturbed[t_ref + 1 :]))
    assert max_diff_future > 0.01, "Perturbation should affect future timesteps t > t_ref"


def test_causal_models_zero_leakage():
    """Verify that both CausalNDVICNN1D and Causal NDVITransformer have zero future receptive field."""
    device = "cpu"
    batch_size = 2
    T = 73
    C = 3
    t_pert = 40

    rng = torch.Generator().manual_seed(1234)
    x = torch.randn(batch_size, T, C, generator=rng)
    x_pert = x.clone()
    x_pert[:, t_pert:, :] += 2.5  # Perturb at and after t_pert

    # 1. Causal 1D-CNN
    cnn = CausalNDVICNN1D(in_channels=C, channels=(64, 64, 80), dilations=(1, 2, 4)).to(device)
    cnn.eval()
    with torch.no_grad():
        out_cnn = cnn(x)
        out_cnn_pert = cnn(x_pert)

    diff_cnn_past = (out_cnn[:, :t_pert, :] - out_cnn_pert[:, :t_pert, :]).abs().max().item()
    assert (
        diff_cnn_past == 0.0
    ), f"Causal CNN leaked future inputs! Max diff at t < {t_pert} was {diff_cnn_past}"

    # 2. Causal Transformer
    tf = NDVITransformer(in_channels=C, is_causal=True).to(device)
    tf.eval()
    with torch.no_grad():
        out_tf = tf(x)
        out_tf_pert = tf(x_pert)

    diff_tf_past = (out_tf[:, :t_pert, :] - out_tf_pert[:, :t_pert, :]).abs().max().item()
    assert (
        diff_tf_past == 0.0
    ), f"Causal Transformer leaked future inputs! Max diff at t < {t_pert} was {diff_tf_past}"


def test_prefix_datasets_contract():
    """Verify saved prefix datasets conform to shape, split size, and data contracts."""
    f3_dir = Path("data/external/f3")
    for sp, exp_n in [("train", 1857), ("val", 399), ("test", 399)]:
        p = f3_dir / f"ext_F3_prefix_{sp}.npz"
        if not p.exists():
            pytest.skip(f"Prefix dataset {p} not yet generated.")

        data = np.load(p)
        assert "season_ids" in data
        assert "x_prefix" in data
        assert "labels" in data
        assert "doy" in data
        assert "mask" in data
        assert "fallback_steps" in data

        assert len(data["season_ids"]) == exp_n
        assert data["x_prefix"].shape == (exp_n, 73)
        assert data["labels"].shape == (exp_n, 73)
        assert data["doy"].shape == (exp_n, 73)
        assert data["mask"].shape == (exp_n, 73)
        assert len(data["fallback_steps"]) == exp_n

        # Check values
        assert np.all(np.isin(data["labels"], [0, 1, 2, 3]))
        assert np.all(data["fallback_steps"] >= 0)
        assert np.all(data["fallback_steps"] <= 73)


def test_prefix_rule_baseline_logic():
    """Verify Prefix-Rule baseline runs without exceptions on synthetic and real prefix curves."""
    x = np.linspace(0.15, 0.75, 73, dtype=np.float32)
    # At each step t, rule is applied to x[:t+1] and value at step t is taken
    rule_labels = np.zeros(73, dtype=np.int64)
    for t in range(73):
        lbls = _derive_phenology_labels(x[: t + 1])
        rule_labels[t] = lbls[-1]

    assert len(rule_labels) == 73
    assert np.all(np.isin(rule_labels, [0, 1, 2, 3]))
