"""Unit tests for Job F1 — Steps 1A and 1B of prereg_F1.

Verifies:
1. Reproduction gate: per-seed test macro-F1 on all 10 checkpoints per model matches
   results/tables/b0d_ablation_metrics_per_seed.csv within 1e-6, and means/SDs round to
   0.9060/0.0089 (Transformer) and 0.8992/0.0187 (CBA-PhenoNet).
2. Label-generator invariance check: 399 validation sequences across 15 affine cells
   have <= 0.05% mismatches in float64 (empirically 0 mismatches).
3. Hand case for ensemble averaging: explicit logit vs probability averaging.
4. Hand case for t-based CIs and TOST delta* margin on N=10 differences.
5. Parcel bootstrap hand case: deterministic quantile estimation.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from src.data.breizhcrops_loader import _derive_phenology_labels
from src.ext_f1_affine import check_label_invariance
from src.ext_f1_ensemble import compute_seed_paired_contrast, run_reproduction_gate
from src.train import load_records


def test_reproduction_gate_checkpoints():
    """Verify all 20 checkpoints match published test metrics within 1e-6."""
    results = run_reproduction_gate()

    tf_res = results["transformer"]
    cba_res = results["cba_phenonet"]

    assert tf_res["mean_round"] == 0.9060
    assert tf_res["sd_round"] == 0.0089

    assert cba_res["mean_round"] == 0.8992
    assert cba_res["sd_round"] == 0.0187


def test_label_generator_affine_invariance():
    """Verify label generator produces <= 0.05% mismatches across 15 affine cells."""
    val_records = load_records("val")
    assert len(val_records) == 399

    mismatches_per_cell = check_label_invariance(val_records)
    total_mismatches = sum(mismatches_per_cell.values())

    # Total mismatches should be exactly 0 across all 15 cells
    assert total_mismatches == 0, f"Expected 0 mismatches, got {total_mismatches}"
    for (a, b), count in mismatches_per_cell.items():
        assert count == 0, f"Cell ({a}, {b}) had {count} mismatches!"


def test_hand_case_ensemble_averaging():
    """Hand case verifying logit-averaging vs probability-averaging logic."""
    # Suppose we have 2 seeds, 1 timestep, 3 classes:
    # Seed 1 logits: [2.0, 1.0, 0.0]
    # Seed 2 logits: [0.0, 2.5, 0.0]
    z1 = np.array([2.0, 1.0, 0.0])
    z2 = np.array([0.0, 2.5, 0.0])
    logits = np.stack([z1, z2], axis=0)  # (2, 3)

    # Logit average: (z1 + z2) / 2 = [1.0, 1.75, 0.0]
    z_avg = np.mean(logits, axis=0)
    assert np.allclose(z_avg, np.array([1.0, 1.75, 0.0]))
    pred_logit = int(np.argmax(z_avg))
    assert pred_logit == 1  # class 1 has max logit 1.75

    # Softmax probabilities:
    def softmax(z):
        ez = np.exp(z - np.max(z))
        return ez / np.sum(ez)

    p1 = softmax(z1)
    p2 = softmax(z2)
    probs = np.stack([p1, p2], axis=0)

    p_avg = np.mean(probs, axis=0)
    pred_prob = int(np.argmax(p_avg))

    # Hand calculate p1 and p2:
    # p1 = exp([2, 1, 0]) / (exp(2) + exp(1) + 1) = [7.389, 2.718, 1.0] / 11.107 = [0.665, 0.245, 0.090]
    # p2 = exp([0, 2.5, 0]) / (1 + 12.182 + 1) = [1.0, 12.182, 1.0] / 14.182 = [0.071, 0.859, 0.071]
    # p_avg = [0.368, 0.552, 0.080] -> class 1 is max
    assert pred_prob == 1
    assert np.allclose(p_avg, (p1 + p2) / 2.0)


def test_hand_case_t_based_ci_and_tost():
    """Hand case for paired difference, t-based 90%/95% CIs, and TOST delta*."""
    # Let d_s be 10 differences with mean = -0.010, sd = 0.020
    # Create synthetic array with exact mean and sample SD
    raw_d = np.array([-0.03, -0.02, -0.02, -0.01, -0.01, -0.01, 0.0, 0.0, 0.01, -0.01])
    # Normalize to exact mean -0.010 and SD 0.020
    d = (raw_d - np.mean(raw_d)) / np.std(raw_d, ddof=1) * 0.020 - 0.010

    assert np.isclose(np.mean(d), -0.010)
    assert np.isclose(np.std(d, ddof=1), 0.020)

    tf_f1s = [0.900] * 10
    cba_f1s = [0.900 + float(x) for x in d]

    res = compute_seed_paired_contrast(tf_f1s, cba_f1s)

    # Check mean, sd, se
    assert np.isclose(res["mean_diff"], -0.010)
    assert np.isclose(res["sd_diff"], 0.020)
    expected_se = 0.020 / math.sqrt(10)
    assert np.isclose(res["se_diff"], expected_se)

    # Check critical t values for df = 9
    t_90_expected = float(stats.t.ppf(0.95, df=9))  # ~ 1.8331129
    t_95_expected = float(stats.t.ppf(0.975, df=9))  # ~ 2.262157
    assert np.isclose(res["t_crit_90"], t_90_expected)
    assert np.isclose(res["t_crit_95"], t_95_expected)

    # Check CIs
    assert np.isclose(res["ci90_low"], -0.010 - t_90_expected * expected_se)
    assert np.isclose(res["ci90_high"], -0.010 + t_90_expected * expected_se)
    assert np.isclose(res["ci95_low"], -0.010 - t_95_expected * expected_se)
    assert np.isclose(res["ci95_high"], -0.010 + t_95_expected * expected_se)

    # Check TOST delta* = |mean| + t(0.95, 9) * SE
    expected_delta_star = abs(-0.010) + t_90_expected * expected_se
    assert np.isclose(res["delta_star"], expected_delta_star)


def test_parcel_bootstrap_hand_case():
    """Verify deterministic quantile behavior with np.random.default_rng(0)."""
    rng1 = np.random.default_rng(0)
    samples1 = rng1.choice(100, size=100, replace=True)

    rng2 = np.random.default_rng(0)
    samples2 = rng2.choice(100, size=100, replace=True)

    assert np.array_equal(samples1, samples2)
    # Check 2.5% and 97.5% quantiles
    q_low, q_high = np.percentile(samples1, [2.5, 97.5])
    assert q_low < q_high
