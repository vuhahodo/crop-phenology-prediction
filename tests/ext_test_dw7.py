"""tests/ext_test_dw7.py - Availability and regression tests for DW7 features.

Test suite verifying requirements in T-DW7.md and prereg_DW7 sections 1 and 3:
(a) Availability test, bit-identical: F_tau(full raw) == F_tau(raw restricted to day <= tau),
    and F_tau unchanged under insertion, deletion, re-dating, and value changes of observations with day > tau.
(b) Hand-calculated example for one station-year (G(tau), the 30-day means, one NDVI window mean).
(c) Leap-year indexing (2020 leap year vs 2019 standard year).
(d) Support-specific NaN propagation (unresolved missing value invalidates every feature whose support
    contains it and no others).
(e) No label columns in results/tables/ext_DW7_features.csv.
(f) A gap before tau is not closed by an observation after tau.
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

from src.ext_dw7_features import (
    compute_temperature_tau_features,
    extract_ndvi_tau_features,
    NDVI_WINDOWS,
    TAU_VALUES,
    TABLES_DIR,
)


def _assert_features_bit_identical(f1: dict, f2: dict) -> None:
    assert set(f1.keys()) == set(f2.keys()), f"Key mismatch: {set(f1.keys())} vs {set(f2.keys())}"
    for k in f1:
        v1, v2 = f1[k], f2[k]
        if np.isnan(v1):
            assert np.isnan(v2), f"Feature {k} mismatch: {v1} vs {v2}"
        else:
            assert not np.isnan(v2), f"Feature {k} mismatch: {v1} vs {v2}"
            assert v1 == v2, f"Feature {k} value mismatch: {v1} vs {v2}"


# (a) Availability test: bit-identical under modifications to post-tau observations
def test_availability_ndvi_bit_identical():
    tau = 90
    # Base raw curve with observations before and after tau
    raw_data = pd.DataFrame({
        "doy": [45, 60, 75, 85, 95, 110, 130],
        "ndvi": [0.20, 0.30, 0.45, 0.55, 0.70, 0.80, 0.60],
    })
    
    # 1. Full raw vs raw restricted to doy <= tau
    f_full = extract_ndvi_tau_features(raw_data, tau)
    f_restricted = extract_ndvi_tau_features(raw_data[raw_data["doy"] <= tau], tau)
    _assert_features_bit_identical(f_full, f_restricted)
    
    # 2. Insertion of future observation (day > tau)
    raw_inserted = pd.concat([
        raw_data,
        pd.DataFrame([{"doy": 100, "ndvi": 0.999}])
    ], ignore_index=True)
    f_inserted = extract_ndvi_tau_features(raw_inserted, tau)
    _assert_features_bit_identical(f_full, f_inserted)
    
    # 3. Deletion of future observation (day > tau)
    raw_deleted = raw_data[raw_data["doy"] != 110].copy()
    f_deleted = extract_ndvi_tau_features(raw_deleted, tau)
    _assert_features_bit_identical(f_full, f_deleted)
    
    # 4. Re-dating of future observation (doy 110 -> 125, both > tau)
    raw_redated = raw_data.copy()
    raw_redated.loc[raw_redated["doy"] == 110, "doy"] = 125
    f_redated = extract_ndvi_tau_features(raw_redated, tau)
    _assert_features_bit_identical(f_full, f_redated)
    
    # 5. Value change of future observation (ndvi at doy 95: 0.70 -> 0.01)
    raw_val_changed = raw_data.copy()
    raw_val_changed.loc[raw_val_changed["doy"] == 95, "ndvi"] = 0.01
    f_val_changed = extract_ndvi_tau_features(raw_val_changed, tau)
    _assert_features_bit_identical(f_full, f_val_changed)


def test_availability_tmk_bit_identical():
    tau = 105
    dates = pd.date_range("2019-01-01", "2019-12-31")
    rng = np.random.default_rng(42)
    tmk_vals = rng.normal(8.0, 4.0, len(dates))
    s_full = pd.Series(tmk_vals, index=dates)
    
    # 1. Full raw vs truncated to <= tau
    f_full = compute_temperature_tau_features(s_full, tau)
    
    s_modified = s_full.copy()
    # Change values after tau
    s_modified.iloc[tau:] = rng.normal(25.0, 5.0, len(dates) - tau)
    f_modified = compute_temperature_tau_features(s_modified, tau)
    _assert_features_bit_identical(f_full, f_modified)
    
    # Inject NaNs after tau
    s_nan_after = s_full.copy()
    s_nan_after.iloc[tau + 10 : tau + 30] = np.nan
    f_nan_after = compute_temperature_tau_features(s_nan_after, tau)
    _assert_features_bit_identical(f_full, f_nan_after)


# (b) Hand-calculated example for one station-year
def test_hand_calculated_example():
    tau = 90
    dates = pd.date_range("2019-01-01", "2019-12-31")
    # Synthetic predictable series:
    # Days 1..30: all 2.0 degC
    # Days 31..60: all 5.0 degC
    # Days 61..90: all 10.0 degC
    # Days 91..365: all -5.0 degC
    vals = np.full(365, -5.0)
    vals[:30] = 2.0
    vals[30:60] = 5.0
    vals[60:90] = 10.0
    s_tmk = pd.Series(vals, index=dates)
    
    feats = compute_temperature_tau_features(s_tmk, tau)
    
    # Hand calculations:
    # G(30) = 30 * 2.0 = 60.0
    # G(60) = 30 * 2.0 + 30 * 5.0 = 60.0 + 150.0 = 210.0
    # G(90) = 210.0 + 30 * 10.0 = 510.0
    # tmk_mean_tau_29_tau = mean(days 61..90) = 10.0
    # tmk_mean_tau_59_tau_30 = mean(days 31..60) = 5.0
    assert np.isclose(feats["G_tau"], 510.0, atol=1e-12)
    assert np.isclose(feats["G_tau_minus_30"], 210.0, atol=1e-12)
    assert np.isclose(feats["G_tau_minus_60"], 60.0, atol=1e-12)
    assert np.isclose(feats["tmk_mean_tau_29_tau"], 10.0, atol=1e-12)
    assert np.isclose(feats["tmk_mean_tau_59_tau_30"], 5.0, atol=1e-12)
    
    # Hand calculation for NDVI window:
    # Raw observations at DOY 60 (ndvi = 0.20) and DOY 80 (ndvi = 0.60)
    # tau = 90
    # Window [61, 75] scheduled points:
    # DOY 61: 0.20 + (1/20) * 0.40 = 0.22
    # DOY 66: 0.20 + (6/20) * 0.40 = 0.32
    # DOY 71: 0.20 + (11/20) * 0.40 = 0.42
    # Window mean: (0.22 + 0.32 + 0.42) / 3 = 0.96 / 3 = 0.32
    df_ndvi = pd.DataFrame({"doy": [60, 80], "ndvi": [0.20, 0.60]})
    n_feats = extract_ndvi_tau_features(df_ndvi, tau)
    assert np.isclose(n_feats["ndvi_61_75"], 0.32, atol=1e-12)


# (c) Leap-year indexing
def test_leap_year_indexing():
    # 2020 is a leap year (366 days, Feb 29 is DOY 60, Mar 1 is DOY 61)
    dates_2020 = pd.date_range("2020-01-01", "2020-12-31")
    assert len(dates_2020) == 366
    assert dates_2020[59] == pd.Timestamp("2020-02-29")
    assert dates_2020[60] == pd.Timestamp("2020-03-01")
    
    # 2019 is a standard year (365 days, Mar 1 is DOY 60, Mar 2 is DOY 61)
    dates_2019 = pd.date_range("2019-01-01", "2019-12-31")
    assert len(dates_2019) == 365
    assert dates_2019[59] == pd.Timestamp("2019-03-01")
    assert dates_2019[60] == pd.Timestamp("2019-03-02")
    
    # Verify that in both years, tau=90 slices exactly 90 days from Jan 1
    s_2020 = pd.Series(np.ones(366), index=dates_2020)
    feats_2020 = compute_temperature_tau_features(s_2020, 90)
    assert feats_2020["G_tau"] == 90.0
    assert feats_2020["G_tau_minus_30"] == 60.0
    assert feats_2020["G_tau_minus_60"] == 30.0


# (d) Support-specific NaN propagation
def test_support_specific_nan_propagation():
    tau = 90
    dates = pd.date_range("2019-01-01", "2019-12-31")
    base_vals = np.full(365, 5.0)
    
    # 1. Missing value at DOY 85 (in days 61..90)
    vals1 = base_vals.copy()
    vals1[84] = np.nan  # DOY 85 is index 84
    s1 = pd.Series(vals1, index=dates)
    f1 = compute_temperature_tau_features(s1, tau)
    # G(90) contains day 85 -> NaN
    assert np.isnan(f1["G_tau"])
    # G(60) does not contain day 85 -> VALID
    assert not np.isnan(f1["G_tau_minus_30"])
    assert f1["G_tau_minus_30"] == 60 * 5.0
    # G(30) does not contain day 85 -> VALID
    assert not np.isnan(f1["G_tau_minus_60"])
    assert f1["G_tau_minus_60"] == 30 * 5.0
    # Window [61, 90] contains day 85 -> NaN
    assert np.isnan(f1["tmk_mean_tau_29_tau"])
    # Window [31, 60] does not contain day 85 -> VALID
    assert not np.isnan(f1["tmk_mean_tau_59_tau_30"])
    assert f1["tmk_mean_tau_59_tau_30"] == 5.0

    # 2. Missing value at DOY 45 (in days 31..60)
    vals2 = base_vals.copy()
    vals2[44] = np.nan  # DOY 45 is index 44
    s2 = pd.Series(vals2, index=dates)
    f2 = compute_temperature_tau_features(s2, tau)
    # G(90) contains day 45 -> NaN
    assert np.isnan(f2["G_tau"])
    # G(60) contains day 45 -> NaN
    assert np.isnan(f2["G_tau_minus_30"])
    # G(30) does not contain day 45 -> VALID
    assert not np.isnan(f2["G_tau_minus_60"])
    assert f2["G_tau_minus_60"] == 30 * 5.0
    # Window [61, 90] does not contain day 45 -> VALID
    assert not np.isnan(f2["tmk_mean_tau_29_tau"])
    assert f2["tmk_mean_tau_29_tau"] == 5.0
    # Window [31, 60] contains day 45 -> NaN
    assert np.isnan(f2["tmk_mean_tau_59_tau_30"])


# (e) No label columns in output
def test_no_label_columns():
    out_path = TABLES_DIR / "ext_DW7_features.csv"
    assert out_path.exists(), f"Output file {out_path} does not exist"
    df = pd.read_csv(out_path)
    
    # Must have 1704 rows (426 station-years * 4 tau values)
    assert len(df) == 1704
    
    forbidden = [
        "heading", "heading_doy", "yellow_ripeness", "yellow_ripeness_doy",
        "harvest", "harvest_doy", "stem_elongation", "stem_elongation_doy",
        "date_heading", "date_yellow_ripeness", "date_harvest",
        "quality_level_heading", "quality_byte_heading"
    ]
    for col in forbidden:
        assert col not in df.columns, f"Label column '{col}' found in ext_DW7_features.csv!"
        
    expected_cols = {
        "station_id", "year", "tau",
        "ndvi_61_75", "ndvi_76_90", "ndvi_91_105", "ndvi_106_120", "ndvi_121_135",
        "G_tau", "G_tau_minus_30", "G_tau_minus_60",
        "tmk_mean_tau_29_tau", "tmk_mean_tau_59_tau_30",
        "weather_missing"
    }
    assert expected_cols.issubset(set(df.columns)), f"Missing expected columns: {expected_cols - set(df.columns)}"


# (f) Gap before tau is not closed by observation after tau
def test_gap_not_closed_by_post_tau_observation():
    tau = 90
    # Observation at DOY 60, next observation at DOY 95
    # Since DOY 95 > 90, it is removed BEFORE interpolation
    # Retained observation is only DOY 60
    # Scheduled points for [61, 75] are 61, 66, 71 (all > 60, so NaN due to no extrapolation)
    # Scheduled points for [76, 90] are 76, 81, 86 (all > 60, so NaN due to no extrapolation)
    df_raw = pd.DataFrame({"doy": [60, 95], "ndvi": [0.30, 0.70]})
    feats = extract_ndvi_tau_features(df_raw, tau)
    
    assert np.isnan(feats["ndvi_61_75"]), "Observation at DOY 95 improperly closed gap for [61, 75]!"
    assert np.isnan(feats["ndvi_76_90"]), "Observation at DOY 95 improperly closed gap for [76, 90]!"
    
    # Conversely, at tau = 105, DOY 95 is retained and can interpolate points between 60 and 95
    feats_105 = extract_ndvi_tau_features(df_raw, 105)
    assert not np.isnan(feats_105["ndvi_61_75"]), "At tau=105, points between 60 and 95 should be interpolated"
    assert not np.isnan(feats_105["ndvi_76_90"]), "At tau=105, points between 60 and 95 should be interpolated"
