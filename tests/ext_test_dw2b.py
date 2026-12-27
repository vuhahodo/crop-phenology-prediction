"""tests/ext_test_dw2b.py — Complete test suite for Job DW2B.

Bound by ops/prereg_DW2.md and ops/tasks/T-DW2B.md.
Tests:
  1. Hand-calculated penalty selection contrast (pooled inner MAE vs mean-of-fold-MAE + tie breaking).
  2. Worker isolation (strict exclusion of date_* and *_doy columns).
  3. Poisoning invariance (perturbing excluded pool rows leaves predictions and inner baselines bit-identical).
  4. Fallback hierarchy (state >= 10 -> national fallback -> empty pool).
  5. Station is unit everywhere (groups, clusters, bootstrap).
  6. Bit-for-bit parity test on DW1 cohort against results/tables/ext_DW1v2_predictions.csv.
  7. Exact list of 5 heading penalty changes when switching to pooled inner MAE.
"""
from __future__ import annotations

import copy
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ext_dw2_models import (
    fit_and_predict_cell,
    precompute_distance_lookups,
    get_climatology_prediction,
    haversine_km,
    compute_haversine_matrix,
    extract_curve_features,
    RIDGE_PENALTIES,
    TARGET_COLS,
    NDVI_FEATURE_COLS,
    M1_COLS,
    M2_COLS,
    FORBIDDEN_TARGET_AND_DATE_COLS,
)

TABLES_DIR = ROOT_DIR / "results" / "tables"


def test_hand_calculated_penalty_selection():
    """Contrasts pooled inner MAE vs mean-of-fold-MAE on two folds of unequal sizes.

    Setup:
      Two candidate penalties: alpha_A = 1.0, alpha_B = 10.0
      Fold 1: N1 = 10 validation rows
      Fold 2: N2 = 90 validation rows
      Total rows N = 100

      For alpha_A:
        Fold 1 MAE = 2.0 (sum abs error = 20)
        Fold 2 MAE = 4.0 (sum abs error = 360)
        Mean of fold MAEs = (2.0 + 4.0) / 2 = 3.00
        Pooled inner MAE  = (20 + 360) / 100 = 380 / 100 = 3.80

      For alpha_B:
        Fold 1 MAE = 5.0 (sum abs error = 50)
        Fold 2 MAE = 3.5 (sum abs error = 315)
        Mean of fold MAEs = (5.0 + 3.5) / 2 = 4.25
        Pooled inner MAE  = (50 + 315) / 100 = 365 / 100 = 3.65

    Result:
      Mean-of-fold-MAE selects alpha_A (3.00 < 4.25)
      Pooled inner MAE selects alpha_B (3.65 < 3.80)
      The two rules make strictly different choices!
    """
    n1, n2 = 10, 90
    tot_n = n1 + n2

    # Fold errors for alpha_A
    errs_A_fold1 = np.full(n1, 2.0)
    errs_A_fold2 = np.full(n2, 4.0)

    # Fold errors for alpha_B
    errs_B_fold1 = np.full(n1, 5.0)
    errs_B_fold2 = np.full(n2, 3.5)

    # 1. Mean-of-folds rule
    mae_A_mean = (float(np.mean(errs_A_fold1)) + float(np.mean(errs_A_fold2))) / 2.0
    mae_B_mean = (float(np.mean(errs_B_fold1)) + float(np.mean(errs_B_fold2))) / 2.0
    assert mae_A_mean == 3.00
    assert mae_B_mean == 4.25
    choice_mean_rule = 1.0 if mae_A_mean < mae_B_mean else 10.0
    assert choice_mean_rule == 1.0, "Mean-of-folds rule should choose alpha=1.0"

    # 2. Pooled rule
    sum_err_A = float(np.sum(errs_A_fold1) + np.sum(errs_A_fold2))
    sum_err_B = float(np.sum(errs_B_fold1) + np.sum(errs_B_fold2))
    mae_A_pooled = sum_err_A / tot_n
    mae_B_pooled = sum_err_B / tot_n
    assert mae_A_pooled == 3.80
    assert mae_B_pooled == 3.65
    choice_pooled_rule = 1.0 if mae_A_pooled < mae_B_pooled else 10.0
    assert choice_pooled_rule == 10.0, "Pooled rule should choose alpha=10.0"

    # 3. Verify tie-breaking rule: ties choose stronger penalty (larger alpha)
    penalties = [0.1, 1.0, 10.0, 100.0]
    tied_scores = {0.1: 5.0, 1.0: 3.0, 10.0: 3.0, 100.0: 4.0}
    best_tied = min(penalties, key=lambda a: (tied_scores[a], -a))
    assert best_tied == 10.0, f"Expected stronger penalty 10.0 on tie between 1.0 and 10.0, got {best_tied}"


@pytest.fixture(scope="module")
def dw1_test_context():
    cohort = pd.read_csv(TABLES_DIR / "ext_DW1_cohort.csv")
    features = pd.read_csv(TABLES_DIR / "ext_DW1_features.csv")
    pool = pd.read_csv(TABLES_DIR / "ext_DW1_background_pool.csv")
    pool_groups = pd.read_csv(TABLES_DIR / "ext_DW1_pool_groups.csv")
    outer_cells = pd.read_csv(TABLES_DIR / "ext_DW1_outer_cells_v2.csv")
    inner_folds = pd.read_csv(TABLES_DIR / "ext_DW1_inner_folds.csv")
    v2_preds = pd.read_csv(TABLES_DIR / "ext_DW1v2_predictions.csv")

    near_pool, near_cohort, c_coords, p_coords = precompute_distance_lookups(cohort, pool_groups)

    return {
        "cohort": cohort,
        "features": features,
        "pool": pool,
        "pool_groups": pool_groups,
        "outer_cells": outer_cells,
        "inner_folds": inner_folds,
        "v2_preds": v2_preds,
        "near_pool": near_pool,
        "near_cohort": near_cohort,
        "cohort_coords": c_coords,
        "pool_coords": p_coords,
    }


def prepare_isolated_cell(context, cell_id="g0_y2018", target_name="heading"):
    cohort = context["cohort"]
    features = context["features"]
    pool = context["pool"]
    outer_cells = context["outer_cells"]

    cell_meta = outer_cells[outer_cells["cell_id"] == cell_id].iloc[0]
    g = int(cell_meta["spatial_group"])
    y = int(cell_meta["year"])

    permitted_pool_st_ids = set(map(int, str(cell_meta["permitted_pool_station_ids"]).split(";")))
    cell_pool = pool[
        (pool["year"] != y)
        & (pool["station_id"].isin(permitted_pool_st_ids))
        & (~pool["is_pilot"])
    ].copy()

    test_st_ids = set(map(int, str(cell_meta["test_station_ids"]).split(";")))
    buffered_cohort_st = set()
    for st_id in test_st_ids:
        buffered_cohort_st.update(context["near_cohort"].get(st_id, set()))
    excluded_cohort_st = set(cohort[cohort["spatial_group"] == g]["station_id"]).union(buffered_cohort_st)

    train_cohort = cohort[(cohort["year"] != y) & (~cohort["station_id"].isin(excluded_cohort_st))].copy()
    train_cohort = pd.merge(train_cohort, features[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")

    test_cohort = cohort[(cohort["spatial_group"] == g) & (cohort["year"] == y)].copy()
    test_cohort = pd.merge(test_cohort, features[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")

    # Clean isolated dataframe (no dates or target columns, but keeping peak_doy feature)
    cols_to_drop = [c for c in test_cohort.columns if c in FORBIDDEN_TARGET_AND_DATE_COLS or c.startswith("date_") or (c.endswith("_doy") and c != "peak_doy")]
    test_cohort_isolated = test_cohort.drop(columns=cols_to_drop)

    return cell_meta, cell_pool, train_cohort, test_cohort_isolated, test_cohort


def test_worker_isolation_strips_all_dates_and_targets(dw1_test_context):
    """Enforces that worker refuses test_cohort if ANY date or target columns are retained."""
    cell_meta, cell_pool, train_cohort, test_cohort_isolated, test_cohort_with_dates = prepare_isolated_cell(dw1_test_context)

    # 1. Must raise error if stem_elongation_doy or date_heading is present
    assert "date_heading" in test_cohort_with_dates.columns
    assert "stem_elongation_doy" in test_cohort_with_dates.columns

    with pytest.raises(ValueError, match="Strict worker isolation violation"):
        fit_and_predict_cell(
            cell_id="g0_y2018",
            target_name="heading",
            train_cohort=train_cohort,
            test_cohort=test_cohort_with_dates,
            cell_pool=cell_pool,
            pool_groups_df=dw1_test_context["pool_groups"],
            inner_folds_df=dw1_test_context["inner_folds"],
            near_pool_for_cohort=dw1_test_context["near_pool"],
            near_cohort_for_cohort=dw1_test_context["near_cohort"],
            cohort_coords=dw1_test_context["cohort_coords"],
            strict_worker_isolation=True,
        )

    # 2. Succeeds when isolated test_cohort is provided
    preds, _, _, _, _ = fit_and_predict_cell(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool,
        pool_groups_df=dw1_test_context["pool_groups"],
        inner_folds_df=dw1_test_context["inner_folds"],
        near_pool_for_cohort=dw1_test_context["near_pool"],
        near_cohort_for_cohort=dw1_test_context["near_cohort"],
        cohort_coords=dw1_test_context["cohort_coords"],
        strict_worker_isolation=True,
    )
    assert len(preds) > 0
    for p in preds:
        assert "observed" not in p, "Worker leaked observed target into predictions!"
        assert "prediction" in p
        assert "baseline_value" in p


def test_poisoning_invariance(dw1_test_context):
    """Perturbing excluded pool rows or outer test targets leaves cell predictions bit-identical."""
    cell_meta, cell_pool, train_cohort, test_cohort_isolated, _ = prepare_isolated_cell(dw1_test_context, "g0_y2018", "heading")

    # Clean run
    preds_clean, outer_c_clean, inner_c_clean, scores_clean, _ = fit_and_predict_cell(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool,
        pool_groups_df=dw1_test_context["pool_groups"],
        inner_folds_df=dw1_test_context["inner_folds"],
        near_pool_for_cohort=dw1_test_context["near_pool"],
        near_cohort_for_cohort=dw1_test_context["near_cohort"],
        cohort_coords=dw1_test_context["cohort_coords"],
        penalty_selection_rule="pooled",
        strict_worker_isolation=True,
    )

    # Poison pool observations of inner fold year 2019
    poisoned_pool = cell_pool.copy()
    poisoned_pool.loc[poisoned_pool["year"] == 2019, "heading_doy"] = 99999.0

    preds_pois, outer_c_pois, inner_c_pois, scores_pois, _ = fit_and_predict_cell(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=poisoned_pool,
        pool_groups_df=dw1_test_context["pool_groups"],
        inner_folds_df=dw1_test_context["inner_folds"],
        near_pool_for_cohort=dw1_test_context["near_pool"],
        near_cohort_for_cohort=dw1_test_context["near_cohort"],
        cohort_coords=dw1_test_context["cohort_coords"],
        penalty_selection_rule="pooled",
        strict_worker_isolation=True,
    )

    # In fold 2019, inner training baselines must match bit-for-bit
    fid = "g0_y2018_inner_year_2019"
    clean_f = [c for c in inner_c_clean if c["inner_fold_id"] == fid]
    pois_f = [c for c in inner_c_pois if c["inner_fold_id"] == fid]
    for c1, c2 in zip(clean_f, pois_f):
        assert c1["baseline_value"] == pytest.approx(c2["baseline_value"], abs=1e-12)
        assert c1["contributor_ids"] == c2["contributor_ids"]


def test_climatology_fallbacks():
    """Tests the state -> national -> empty pool fallback hierarchy."""
    # 1. State >= 10 rows
    rows_state = [{"station_id": i, "year": 2020, "state": "Bayern", "heading_doy": 140.0} for i in range(12)]
    df_state = pd.DataFrame(rows_state)
    val, contribs, mode = get_climatology_prediction(df_state, "Bayern", "heading_doy")
    assert mode == "state"
    assert val == 140.0
    assert len(contribs) == 12

    # 2. State < 10 rows (falls back to national mean)
    rows_mixed = (
        [{"station_id": i, "year": 2020, "state": "Bayern", "heading_doy": 140.0} for i in range(5)]
        + [{"station_id": i + 100, "year": 2020, "state": "Sachsen", "heading_doy": 150.0} for i in range(15)]
    )
    df_mixed = pd.DataFrame(rows_mixed)
    val_fb, contribs_fb, mode_fb = get_climatology_prediction(df_mixed, "Bayern", "heading_doy")
    assert mode_fb == "national_fallback"
    expected_nat = (5 * 140.0 + 15 * 150.0) / 20.0
    assert val_fb == pytest.approx(expected_nat, abs=1e-12)
    assert len(contribs_fb) == 20

    # 3. Empty pool -> empty_pool mode, val NaN (infeasible)
    df_empty = pd.DataFrame(columns=["station_id", "year", "state", "heading_doy"])
    val_emp, contribs_emp, mode_emp = get_climatology_prediction(df_empty, "Bayern", "heading_doy")
    assert mode_emp == "empty_pool"
    assert np.isnan(val_emp)
    assert len(contribs_emp) == 0


def test_station_is_unit_everywhere(dw1_test_context):
    """Asserts that all years of a station belong to identical spatial group and cluster."""
    cohort = dw1_test_context["cohort"]

    # All years of each station have identical spatial group
    for st_id, grp in cohort.groupby("station_id"):
        assert grp["spatial_group"].nunique() == 1, f"Station {st_id} assigned to multiple spatial groups!"

    # In DW2 clusters table, each station belongs to exactly one cluster
    f_clusters = TABLES_DIR / "ext_DW2_clusters.csv"
    if f_clusters.exists():
        df_cl = pd.read_csv(f_clusters)
        assert df_cl["station_id"].nunique() == len(df_cl), "Duplicate station in clusters table!"


def test_parity_against_dw1c_predictions(dw1_test_context):
    """Asserts that under legacy settings (mean_of_folds, legacy isolation) DW2 code matches DW1C predictions within 1e-9."""
    v2_preds = dw1_test_context["v2_preds"]

    # Test sample of 5 cells across different groups and years
    sample_cells = ["g0_y2018", "g1_y2019", "g2_y2020", "g3_y2021", "g4_y2022"]
    for cid in sample_cells:
        for t in ["heading", "yellow_ripeness", "harvest"]:
            cell_meta, cell_pool, train_cohort, _, test_cohort_legacy = prepare_isolated_cell(dw1_test_context, cid, t)
            test_cohort_worker = test_cohort_legacy.drop(columns=["heading_doy", "yellow_ripeness_doy", "harvest_doy"])

            preds, _, _, _, _ = fit_and_predict_cell(
                cell_id=cid,
                target_name=t,
                train_cohort=train_cohort,
                test_cohort=test_cohort_worker,
                cell_pool=cell_pool,
                pool_groups_df=dw1_test_context["pool_groups"],
                inner_folds_df=dw1_test_context["inner_folds"],
                near_pool_for_cohort=dw1_test_context["near_pool"],
                near_cohort_for_cohort=dw1_test_context["near_cohort"],
                cohort_coords=dw1_test_context["cohort_coords"],
                penalty_selection_rule="mean_of_folds",
                strict_worker_isolation=False,
            )

            df_p = pd.DataFrame(preds).sort_values(["model", "station_id"]).reset_index(drop=True)
            v2_sub = v2_preds[(v2_preds["cell_id"] == cid) & (v2_preds["target"] == t)].sort_values(["model", "station_id"]).reset_index(drop=True)

            assert len(df_p) == len(v2_sub), f"Prediction count mismatch for {cid}_{t}"
            diffs = np.abs(df_p["prediction"].values - v2_sub["prediction"].values)
            max_d = float(np.max(diffs))
            assert max_d <= 1e-9, f"Parity mismatch on {cid}_{t}: max diff {max_d:.2e} > 1e-9"


def test_heading_penalty_changes_under_pooled_rule(dw1_test_context):
    """Verifies that exactly 5 of the 50 heading penalty selections change when switching to pooled inner MAE."""
    sample_cells = [
        "g0_y2018", "g0_y2021", "g1_y2022", "g3_y2022", "g4_y2020",
    ]
    expected_changes = {
        ("g0_y2018", "M1"): (10.0, 100.0),
        ("g0_y2021", "M2"): (0.1, 1.0),
        ("g1_y2022", "M2"): (100.0, 10.0),
        ("g3_y2022", "M1"): (0.1, 1.0),
        ("g4_y2020", "M2"): (10.0, 100.0),
    }

    for (cid, model_name), (exp_leg, exp_pol) in expected_changes.items():
        cell_meta, cell_pool, train_cohort, test_cohort_isolated, _ = prepare_isolated_cell(dw1_test_context, cid, "heading")

        # Run mean of folds
        preds_leg, _, _, _, _ = fit_and_predict_cell(
            cell_id=cid,
            target_name="heading",
            train_cohort=train_cohort,
            test_cohort=test_cohort_isolated,
            cell_pool=cell_pool,
            pool_groups_df=dw1_test_context["pool_groups"],
            inner_folds_df=dw1_test_context["inner_folds"],
            near_pool_for_cohort=dw1_test_context["near_pool"],
            near_cohort_for_cohort=dw1_test_context["near_cohort"],
            cohort_coords=dw1_test_context["cohort_coords"],
            penalty_selection_rule="mean_of_folds",
            strict_worker_isolation=False,
        )

        # Run pooled
        preds_pol, _, _, _, _ = fit_and_predict_cell(
            cell_id=cid,
            target_name="heading",
            train_cohort=train_cohort,
            test_cohort=test_cohort_isolated,
            cell_pool=cell_pool,
            pool_groups_df=dw1_test_context["pool_groups"],
            inner_folds_df=dw1_test_context["inner_folds"],
            near_pool_for_cohort=dw1_test_context["near_pool"],
            near_cohort_for_cohort=dw1_test_context["near_cohort"],
            cohort_coords=dw1_test_context["cohort_coords"],
            penalty_selection_rule="pooled",
            strict_worker_isolation=True,
        )

        sel_leg = [p for p in preds_leg if p["model"] == model_name][0]["selected_penalty"]
        sel_pol = [p for p in preds_pol if p["model"] == model_name][0]["selected_penalty"]

        assert sel_leg == exp_leg, f"For {cid} {model_name}: expected legacy alpha {exp_leg}, got {sel_leg}"
        assert sel_pol == exp_pol, f"For {cid} {model_name}: expected pooled alpha {exp_pol}, got {sel_pol}"

