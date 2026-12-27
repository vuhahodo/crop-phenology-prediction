"""Unit tests for Job C2 — Rule-sensitive partition of model errors.

Verifies per T-C2:
1. Hand case testing rule sensitivity on synthetic sequences.
2. Partition union equals all valid timesteps (collectively exhaustive, mutually exclusive).
3. Stored base labels match rule (0.20, 0.12) with zero discrepancies.
4. F1 recomputation matches explicit pooled four-class metric definition.
5. Exact error and support accounting across partitions for all evaluated runs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.data.breizhcrops_loader import _derive_phenology_labels
from src.ext_c2_analysis import (
    build_partition_data,
    compute_per_class_f1,
    compute_pooled_macro_f1,
    summarize_partitions,
)


def test_hand_case_rule_sensitivity():
    """Verify rule sensitivity partitioning on hand-crafted synthetic sequence."""
    # ndvi where indices 1 and 5 are 0.18 (between 0.15 and 0.20 threshold)
    ndvi = np.array([0.0, 0.18, 0.60, 1.00, 0.60, 0.18, 0.0], dtype=np.float32)
    rules = [
        (0.20, 0.12),  # Base
        (0.15, 0.12),  # Alt 1
        (0.25, 0.12),  # Alt 2
        (0.20, 0.16),  # Alt 3
    ]
    labels = [_derive_phenology_labels(ndvi, th, rf) for th, rf in rules]

    # Base rule produces 0 at indices 1 and 5 because 0.18 < 0.20
    assert labels[0][1] == 0 and labels[0][5] == 0
    # Alt rule 1 produces 1 and 3 at indices 1 and 5 because 0.18 >= 0.15
    assert labels[1][1] == 1 and labels[1][5] == 3

    diff_mask = (labels[1] != labels[0]) | (labels[2] != labels[0]) | (labels[3] != labels[0])
    expected_diff = np.array([False, True, False, False, False, True, False])
    assert np.array_equal(diff_mask, expected_diff), f"Expected {expected_diff}, got {diff_mask}"

    # Partition union equals all 7 timesteps
    agree_mask = ~diff_mask
    assert np.sum(agree_mask) + np.sum(diff_mask) == len(ndvi)
    assert not np.any(agree_mask & diff_mask)


def test_partition_union_equals_all_valid_timesteps():
    """Verify partition union equals all 29,127 test timesteps without overlap."""
    ref_npz = Path("results/preds/transformer_42.npz")
    if not ref_npz.exists():
        pytest.skip("Test prediction file transformer_42.npz missing")

    partition_df, agree_mask, diff_mask = build_partition_data(ref_npz)

    total_timesteps = len(partition_df)
    assert total_timesteps == 29127, f"Expected 29,127 timesteps, got {total_timesteps}"

    n_agree = int(np.sum(agree_mask))
    n_diff = int(np.sum(diff_mask))

    # Mutually exclusive and collectively exhaustive
    assert n_agree + n_diff == total_timesteps, "Partition counts do not sum to total timesteps!"
    assert not np.any(agree_mask & diff_mask), "Overlap detected between agree and diff masks!"
    assert np.all(agree_mask | diff_mask), "Unassigned timesteps detected!"

    # Verify partition strings in dataframe
    agree_rows = partition_df[partition_df["partition"] == "All four rules agree"]
    diff_rows = partition_df[partition_df["partition"] == "At least one rule differs"]
    assert len(agree_rows) == n_agree
    assert len(diff_rows) == n_diff
    assert len(agree_rows) + len(diff_rows) == total_timesteps


def test_stored_base_labels_match_rule_0_20_0_12():
    """Assert stored test labels match rule (0.20, 0.12) with zero discrepancies."""
    ref_npz = Path("results/preds/transformer_42.npz")
    if not ref_npz.exists():
        pytest.skip("Test prediction file transformer_42.npz missing")

    data = np.load(ref_npz)
    ndvi = data["ndvi"]
    y_true = data["y_true"]
    N = len(ndvi)

    for i in range(N):
        l_base = _derive_phenology_labels(ndvi[i], 0.20, 0.12)
        assert np.array_equal(l_base, y_true[i]), f"Discrepancy in test sequence {i}!"


def test_f1_recomputation():
    """Verify compute_pooled_macro_f1 matches explicit 4-class unweighted average."""
    y_true = np.array([0, 0, 0, 1, 1, 2, 2, 3])
    y_pred = np.array([0, 0, 1, 1, 2, 2, 3, 3])

    calc_macro = compute_pooled_macro_f1(y_true, y_pred)
    sk_per_class = f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0)
    expected_macro = float(np.mean(sk_per_class))

    assert calc_macro == pytest.approx(expected_macro, abs=1e-7)


def test_error_accounting_exact_sum():
    """Verify error counts and supports sum exactly across partitions."""
    from src.ext_c2_analysis import evaluate_models_on_partitions

    ref_npz = Path("results/preds/transformer_42.npz")
    if not ref_npz.exists():
        pytest.skip("Test prediction file transformer_42.npz missing")

    _, agree_mask, diff_mask = build_partition_data(ref_npz)
    errors_df = evaluate_models_on_partitions(agree_mask, diff_mask, seeds=[42, 123])

    for model in ["transformer", "cba_phenonet"]:
        for seed in [42, 123]:
            sub = errors_df[(errors_df["model"] == model) & (errors_df["seed"] == seed)]
            all_row = sub[sub["partition"] == "All"].iloc[0]
            agree_row = sub[sub["partition"] == "All four rules agree"].iloc[0]
            diff_row = sub[sub["partition"] == "At least one rule differs"].iloc[0]

            assert agree_row["support"] + diff_row["support"] == all_row["support"] == 29127
            assert agree_row["errors"] + diff_row["errors"] == all_row["errors"]
            assert (
                agree_row["support_fallow"] + diff_row["support_fallow"]
                == all_row["support_fallow"]
            )
            assert (
                agree_row["support_vegetative"] + diff_row["support_vegetative"]
                == all_row["support_vegetative"]
            )
            assert (
                agree_row["support_reproductive"] + diff_row["support_reproductive"]
                == all_row["support_reproductive"]
            )
            assert (
                agree_row["support_senescence"] + diff_row["support_senescence"]
                == all_row["support_senescence"]
            )
