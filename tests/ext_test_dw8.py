"""tests/ext_test_dw8.py - Tests for lapse-rate corrected weather features (DW8).

Test suite verifying requirements in T-DW8.md and prereg_DW8 sections 1 and 3:
1. Hand-calculated example including a day that crosses 0 degC.
2. Sign convention: a station 100 m higher gets 0.65 degC colder values.
3. In parity mode, features equal ext_DW4_features_claude.csv and ext_DW6_features.csv to 1e-12 for all 426 rows.
4. Correction before clipping: G' differs from G minus accumulated correction on crossing example.
5. No label columns in results/tables/ext_DW8_features.csv.
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ext_dw8_features import (
    compute_lapse_corrected_features,
    build_dw8_features,
    W_COLS,
    X_COLS,
    TABLES_DIR,
)


def test_hand_calculated_example_crossing():
    # Day 1: TMK = 0.50 degC
    # Day 2: TMK = 2.00 degC
    # Days 3..365: TMK = 10.00 degC
    # Station is 100 m higher: elev_diff_m = 100.0 m
    # Lapse rate correction: 0.0065 * 100.0 = 0.65 degC
    # T'_1 = 0.50 - 0.65 = -0.15 degC -> max(T'_1, 0) = 0.0
    # T'_2 = 2.00 - 0.65 = 1.35 degC -> max(T'_2, 0) = 1.35
    # T'_j = 10.00 - 0.65 = 9.35 degC for j >= 3 -> max(T'_j, 0) = 9.35
    # G'(60) = 0.0 + 1.35 + 58 * 9.35 = 1.35 + 542.30 = 543.65 degC-days
    dates = pd.date_range("2019-01-01", "2019-12-31")
    tmk_vals = np.full(365, 10.00)
    tmk_vals[0] = 0.50
    tmk_vals[1] = 2.00

    feats, delta_z_missing = compute_lapse_corrected_features(
        tmk_year_values=tmk_vals,
        dates_idx=dates,
        elev_diff_m=100.0,
        lat_deg=50.0,
        bypass_elevation=False,
    )

    assert not delta_z_missing
    expected_g60 = 0.0 + 1.35 + 58 * 9.35
    assert np.isclose(feats["G_60"], expected_g60, atol=1e-12)


def test_correction_before_clipping_differs_from_subtraction_after():
    # On the crossing example:
    # G_uncorrected(2) = max(0.50, 0) + max(2.00, 0) = 0.50 + 2.00 = 2.50
    # If one improperly subtracted accumulated correction:
    # G_uncorrected(2) - (2 * 0.65) = 2.50 - 1.30 = 1.20
    # BUT correct G'(2) = max(0.50 - 0.65, 0) + max(2.00 - 0.65, 0) = 0.0 + 1.35 = 1.35
    # They differ by 0.15 degC-days!
    dates = pd.date_range("2019-01-01", "2019-12-31")
    tmk_vals = np.full(365, 10.00)
    tmk_vals[0] = 0.50
    tmk_vals[1] = 2.00

    feats_corr, _ = compute_lapse_corrected_features(
        tmk_year_values=tmk_vals,
        dates_idx=dates,
        elev_diff_m=100.0,
        lat_deg=50.0,
        bypass_elevation=False,
    )
    feats_uncorr, _ = compute_lapse_corrected_features(
        tmk_year_values=tmk_vals,
        dates_idx=dates,
        elev_diff_m=100.0,
        lat_deg=50.0,
        bypass_elevation=True,
    )

    # In feats_corr, day 1 is clipped to 0, so the difference with uncorrected is not 60 * 0.65
    diff = feats_uncorr["G_60"] - feats_corr["G_60"]
    # If all 60 days were positive after correction, diff would be 60 * 0.65 = 39.0
    # Because day 1 crossed 0, day 1 lost only 0.50 instead of 0.65, so diff is 39.0 - 0.15 = 38.85
    assert np.isclose(diff, 38.85, atol=1e-12)
    assert not np.isclose(diff, 60 * 0.65, atol=1e-12)


def test_sign_convention():
    dates = pd.date_range("2019-01-01", "2019-12-31")
    tmk_vals = np.full(365, 10.0)

    # 1. Station 100 m higher: 0.65 degC colder -> T' = 9.35
    f_high, _ = compute_lapse_corrected_features(
        tmk_vals, dates, elev_diff_m=100.0, lat_deg=50.0, bypass_elevation=False
    )
    assert np.isclose(f_high["tmk_mean_feb"], 9.35, atol=1e-12)

    # 2. Station 100 m lower: 0.65 degC warmer -> T' = 10.65
    f_low, _ = compute_lapse_corrected_features(
        tmk_vals, dates, elev_diff_m=-100.0, lat_deg=50.0, bypass_elevation=False
    )
    assert np.isclose(f_low["tmk_mean_feb"], 10.65, atol=1e-12)


def test_parity_mode_reproduces_dw4_dw6_to_1e12():
    df_parity = build_dw8_features(bypass_elevation=True)
    assert len(df_parity) == 426

    df_dw4 = pd.read_csv(TABLES_DIR / "ext_DW4_features_claude.csv")
    df_dw6 = pd.read_csv(TABLES_DIR / "ext_DW6_features.csv")

    m = df_parity.merge(df_dw4, on=["station_id", "year"], suffixes=("", "_dw4"))
    m = m.merge(df_dw6, on=["station_id", "year"], suffixes=("", "_dw6"))

    assert len(m) == 426

    # Compare DW4 columns
    for col in W_COLS:
        col_true = f"{col}_dw4"
        v_calc = m[col].values
        v_true = m[col_true].values

        nan_mask_calc = np.isnan(v_calc)
        nan_mask_true = np.isnan(v_true)
        assert np.array_equal(nan_mask_calc, nan_mask_true), f"NaN mismatch for {col}"

        valid = ~nan_mask_calc
        if valid.any():
            max_diff = np.max(np.abs(v_calc[valid] - v_true[valid]))
            assert max_diff < 1e-12, f"Diff {max_diff} exceeded 1e-12 for {col}"

    # Compare DW6 columns
    for col in X_COLS:
        col_true = f"{col}_dw6"
        v_calc = m[col].values
        v_true = m[col_true].values

        nan_mask_calc = np.isnan(v_calc)
        nan_mask_true = np.isnan(v_true)
        assert np.array_equal(nan_mask_calc, nan_mask_true), f"NaN mismatch for {col}"

        valid = ~nan_mask_calc
        if valid.any():
            max_diff = np.max(np.abs(v_calc[valid] - v_true[valid]))
            assert max_diff < 1e-12, f"Diff {max_diff} exceeded 1e-12 for {col}"


def test_no_label_columns():
    # Make sure we re-save the non-parity table first
    build_dw8_features(bypass_elevation=False)

    out_path = TABLES_DIR / "ext_DW8_features.csv"
    assert out_path.exists()
    df = pd.read_csv(out_path)
    assert len(df) == 426

    forbidden = [
        "heading", "heading_doy", "yellow_ripeness", "yellow_ripeness_doy",
        "harvest", "harvest_doy", "stem_elongation", "stem_elongation_doy",
        "date_heading", "date_yellow_ripeness", "date_harvest",
        "quality_level_heading", "quality_byte_heading"
    ]
    for col in forbidden:
        assert col not in df.columns, f"Forbidden label column {col} in ext_DW8_features.csv!"

    required = [
        "station_id", "year", "climate_station", "distance_km",
        *W_COLS, *X_COLS, "w_ok", "w6_ok", "delta_z_missing"
    ]
    for col in required:
        assert col in df.columns, f"Required column {col} missing in ext_DW8_features.csv!"
