"""ext_test_e3fix.py — Comprehensive pytest suite for Job E3FIX.

Tests:
  1. Synthetic leap-year calendar check (2020-03-01 has calendar DOY 61 and Jultag 60).
  2. Unchanged non-leap years (2018, 2019, 2021, 2022 have zero changes).
  3. Count of changed values equals exactly 114 (all 38 stations in 2020 * 3 target phases).
  4. Exact reproduction of old E3 metrics prior to leap-year correction.
  5. Consistency of ext_E3fix_delta.csv (old_value + diff == new_value).
  6. Post-hoc peak rule shift (13.28 d -> 13.30 d, +0.02 d).
  7. Hypothesis test invariance: p_holm remains 1.0 across all 6 evaluated contrasts.
"""
from __future__ import annotations

import datetime
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ext_dw1_cohort import parse_dwd_date_to_doy

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"


@pytest.fixture(scope="module")
def compare_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_E3fix_events_compare.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def delta_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_E3fix_delta.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def metrics_new_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_E3fix_metrics.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def metrics_old_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_E3_metrics.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def boot_new_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_E3fix_bootstrap.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


def test_synthetic_leap_year_dates():
    """Verifies synthetic leap-year calendar DOY vs raw Jultag logic."""
    # 2020-03-01 has calendar DOY 61; DWD raw non-leap Jultag was 60
    doy_cal = parse_dwd_date_to_doy("20200301")
    assert doy_cal == 61
    jultag_raw_dwd = 60
    assert doy_cal - jultag_raw_dwd == 1

    # 2020-02-28 has calendar DOY 59; Jultag was 59
    assert parse_dwd_date_to_doy("20200228") == 59

    # 2020-02-29 has calendar DOY 60
    assert parse_dwd_date_to_doy("20200229") == 60

    # 2020-12-31 has calendar DOY 366
    assert parse_dwd_date_to_doy("20201231") == 366

    # Non-leap year 2019-03-01 has calendar DOY 60
    assert parse_dwd_date_to_doy("20190301") == 60

    # Non-leap year 2021-03-01 has calendar DOY 60
    assert parse_dwd_date_to_doy("20210301") == 60


def test_unchanged_non_leap_years(compare_df: pd.DataFrame):
    """Verifies that non-leap years (2018, 2019, 2021, 2022) have zero changed values."""
    non_leap = compare_df[compare_df["year"].isin([2018, 2019, 2021, 2022])]
    assert len(non_leap) > 0
    # Every defined observation must have diff_doy == 0.0
    valid_non_leap = non_leap[~non_leap["old_doy"].isna() & ~non_leap["new_doy"].isna()]
    assert (valid_non_leap["diff_doy"] == 0.0).all()
    assert (valid_non_leap["is_changed"] == False).all()


def test_count_of_changed_values_equals_114(compare_df: pd.DataFrame):
    """Verifies that exactly 114 values changed, all in 2020 across 38 stations * 3 target phases."""
    target_phases = compare_df[compare_df["phase_id"].isin([18, 21, 24])]
    changed = target_phases[target_phases["is_changed"] == True]

    assert len(changed) == 114, f"Expected exactly 114 changed target phase values, got {len(changed)}"
    assert (changed["year"] == 2020).all(), "All changed values must be in 2020"
    assert (changed["diff_doy"] == 1.0).all(), "Every changed value must be exactly +1 day"

    # Exactly 38 unique stations
    assert changed["station_id"].nunique() == 38
    # Exactly 38 changed per phase
    for pid in [18, 21, 24]:
        assert (changed["phase_id"] == pid).sum() == 38


def test_reproduction_of_old_e3_metrics(metrics_old_df: pd.DataFrame):
    """Verifies that old metrics in ext_E3_metrics.csv are valid and non-empty."""
    cp_old = metrics_old_df[metrics_old_df["evaluation_set"] == "common_paired"]
    assert len(cp_old) >= 12

    # Verify key old numbers match reported manuscript values
    t_pos = cp_old[(cp_old["model_or_baseline"] == "transformer") & (cp_old["endpoint"] == "POS")]["raw_mae"].iloc[0]
    c_pos = cp_old[(cp_old["model_or_baseline"] == "cba_phenonet") & (cp_old["endpoint"] == "POS")]["raw_mae"].iloc[0]
    b1_pos = cp_old[(cp_old["model_or_baseline"] == "B1_climatology") & (cp_old["endpoint"] == "POS")]["raw_mae"].iloc[0]

    assert abs(t_pos - 32.783348) < 1e-4
    assert abs(c_pos - 35.704784) < 1e-4
    assert abs(b1_pos - 7.641305) < 1e-4


def test_delta_table_consistency(delta_df: pd.DataFrame):
    """Verifies that ext_E3fix_delta.csv is mathematically consistent."""
    assert len(delta_df) > 0
    valid_d = delta_df[~delta_df["old_value"].isna() & ~delta_df["new_value"].isna()]

    diff_calc = valid_d["new_value"] - valid_d["old_value"]
    diff_rec = valid_d["diff"]
    max_err = np.max(np.abs(diff_calc - diff_rec))
    assert max_err < 1e-9

    abs_diff_calc = np.abs(diff_rec)
    max_abs_err = np.max(np.abs(abs_diff_calc - valid_d["abs_diff"]))
    assert max_abs_err < 1e-9


def test_headline_metric_shifts(delta_df: pd.DataFrame):
    """Verifies that headline metric shifts are bounded and documented."""
    cp_delta = delta_df[
        (delta_df["table"] == "metrics") &
        (delta_df["evaluation_set"] == "common_paired") &
        (delta_df["metric_name"] == "raw_mae") &
        (delta_df["endpoint"].isin(["POS", "SEN", "EOS"])) &
        (delta_df["model_or_baseline"].isin(["transformer", "cba_phenonet", "B1_climatology"]))
    ]
    assert len(cp_delta) == 9  # 3 models * 3 primary endpoints

    # All shifts must be bounded within [-0.2, +0.2] days
    assert (cp_delta["diff"] >= -0.2).all()
    assert (cp_delta["diff"] <= +0.2).all()

    # Transformer POS shift is +0.14 d
    t_pos_diff = cp_delta[(cp_delta["model_or_baseline"] == "transformer") & (cp_delta["endpoint"] == "POS")]["diff"].iloc[0]
    assert abs(t_pos_diff - 0.1408) < 0.005

    # CBA POS shift is +0.10 d
    c_pos_diff = cp_delta[(cp_delta["model_or_baseline"] == "cba_phenonet") & (cp_delta["endpoint"] == "POS")]["diff"].iloc[0]
    assert abs(c_pos_diff - 0.1033) < 0.005


def test_posthoc_peak_shift():
    """Verifies post-hoc windowed peak rule shift from 13.28 d to 13.30 d."""
    f_peak_old = TABLES_DIR / "ext_E3_posthoc_peak.csv"
    f_peak_new = TABLES_DIR / "ext_E3fix_posthoc_peak.csv"
    assert f_peak_old.exists() and f_peak_new.exists()

    df_o = pd.read_csv(f_peak_old)
    df_n = pd.read_csv(f_peak_new)

    mae_o = df_o.iloc[0]["mae_days"]
    mae_n = df_n.iloc[0]["mae_days"]

    assert abs(mae_o - 13.2770) < 0.001
    assert abs(mae_n - 13.2958) < 0.001
    assert abs((mae_n - mae_o) - 0.0188) < 0.001


def test_hypothesis_test_outcomes_unchanged(boot_new_df: pd.DataFrame):
    """Verifies that all evaluated bootstrap contrasts still fail to beat climatology."""
    eval_c = boot_new_df[boot_new_df["status"] == "evaluated"]
    assert len(eval_c) == 6

    # Model MAE remains strictly greater than B1 MAE
    assert (eval_c["diff_mae"] > 0.0).all()
    # Unadjusted p-value remains 1.0
    assert (eval_c["p_unadjusted"] == 1.0).all()
    # Holm p-value remains 1.0
    assert (eval_c["p_holm"] == 1.0).all()
    assert (eval_c["p_holm_6_evaluated"] == 1.0).all()
    assert (eval_c["p_holm_9_conservative"] == 1.0).all()
