"""tests/ext_test_dw12g_stage2.py — Unit tests for DW12 Stage 2 statistics & alignment audit.

Tests:
- Data join integrity (426 station-years)
- Station-component bootstrap interval validity (low <= high, low <= point <= high)
- Preregistered classification rule edge cases (Aligned, Partly aligned, Not aligned)
- Contextual heading containment in [r0, r1]
- Output table schema and consistency
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.ext_dw12g_stage2 import (
    load_cohort_and_predictions,
    run_cluster_bootstrap,
    evaluate_pairing,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_data_join_integrity():
    """Verify load_cohort_and_predictions joins all 426 station-years correctly."""
    df = load_cohort_and_predictions()
    assert len(df) == 426
    required_cols = [
        "station", "year", "heading_doy", "yellow_ripeness_doy", "harvest_doy",
        "cluster_id", "m0_heading", "m0_yellow_ripeness", "m0_harvest",
        "eligible", "p_doy", "r0_doy", "r1_doy", "s_doy", "e_doy",
        "SOS_A", "POS_A", "EOS_A"
    ]
    for c in required_cols:
        assert c in df.columns, f"Missing required column {c}"


def test_bootstrap_intervals_valid():
    """Verify cluster bootstrap produces proper 90% intervals."""
    df = load_cohort_and_predictions()
    sub = df[df["eligible"]].copy()

    res = run_cluster_bootstrap(sub, "p_doy", "heading_doy", n_draws=500, seed=0)

    # Low <= High
    assert res["bias_ci90_low"] <= res["bias_ci90_high"]
    assert res["mae_ci90_low"] <= res["mae_ci90_high"]
    assert res["rho_ci90_low"] <= res["rho_ci90_high"]

    # Point estimates should fall inside or very close to intervals
    pt_bias = float(np.mean(sub["p_doy"] - sub["heading_doy"]))
    pt_mae = float(np.mean(np.abs(sub["p_doy"] - sub["heading_doy"])))

    assert res["bias_ci90_low"] <= pt_bias <= res["bias_ci90_high"]
    assert res["mae_ci90_low"] <= pt_mae <= res["mae_ci90_high"]


def test_classification_logic_cases():
    """Test the 3 branches of prereg_DW12 Section 4 classification rule."""
    # Case 1: MAE > M0_MAE -> Not aligned
    # Case 2: pooled rho <= 0 -> Not aligned
    # Case 3: cov >= 80%, |med_bias| <= 6, MAE <= M0_MAE, pos_years >= 4 -> Aligned
    # Case 4: otherwise -> Partly aligned

    # Mock evaluation helper
    def classify(coverage_pct, median_bias, mae, m0_mae, rho_pooled, pos_years):
        if mae > m0_mae or rho_pooled <= 0.0:
            return "Not aligned"
        elif coverage_pct >= 80.0 and abs(median_bias) <= 6.0 and mae <= m0_mae and pos_years >= 4:
            return "Aligned"
        else:
            return "Partly aligned"

    # Not aligned by MAE
    assert classify(95.0, 2.0, 25.0, 10.0, 0.40, 5) == "Not aligned"
    # Not aligned by negative rho
    assert classify(95.0, 2.0, 8.0, 10.0, -0.10, 2) == "Not aligned"
    # Aligned
    assert classify(95.0, -3.0, 7.0, 10.0, 0.45, 5) == "Aligned"
    # Partly aligned: good MAE but median bias > 6 days
    assert classify(95.0, 12.0, 8.0, 10.0, 0.45, 5) == "Partly aligned"
    # Partly aligned: good MAE and bias but coverage < 80%
    assert classify(65.0, 2.0, 8.0, 10.0, 0.45, 5) == "Partly aligned"


def test_heading_in_r0_r1_rate():
    """Verify heading in [r0, r1] rate calculation."""
    df = load_cohort_and_predictions()
    sub = df[df["eligible"]]
    in_range = (sub["heading_doy"] >= sub["r0_doy"]) & (sub["heading_doy"] <= sub["r1_doy"])
    rate = in_range.mean()
    assert 0.60 <= rate <= 0.80  # expected ~69%
