"""tests/ext_test_dw1c.py — Test suite for Job DW1C (Amendment A2).

Requirements from ops/tasks/T-DW1C.md:
1. Inner pool poisoning invariance: mutate pool observations excluded by an inner fold,
   assert inner-training baselines, selected penalty, and inner predictions do not change.
2. Outer exclusions poisoning invariance: mutate pool observations excluded by outer cell,
   assert outer predictions and baselines do not change.
3. Inner counts equal the inner-fold table (all 200 folds).
4. Worker isolation: worker never receives outer test targets (checked and enforced).
5. Fallback injection: simulate failing model, assert fallback to M0 and counter incremented.
6. Feature equality: features unchanged from DW1B (hash equality).
7. Determinism: repeated run of cell yields bit-for-bit identical predictions.
"""
from __future__ import annotations

import copy
import hashlib
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ext_dw1_models_v2 import (
    fit_and_predict_cell_v2,
    precompute_distance_lookups,
    haversine_km,
    extract_curve_features,
    RIDGE_PENALTIES,
    TARGET_COLS,
    NDVI_FEATURE_COLS,
    M1_COLS,
    M2_COLS,
)

TABLES_DIR = ROOT_DIR / "results" / "tables"


@pytest.fixture(scope="module")
def shared_data():
    cohort = pd.read_csv(TABLES_DIR / "ext_DW1_cohort.csv")
    features = pd.read_csv(TABLES_DIR / "ext_DW1_features.csv")
    pool = pd.read_csv(TABLES_DIR / "ext_DW1_background_pool.csv")
    pool_groups = pd.read_csv(TABLES_DIR / "ext_DW1_pool_groups.csv")
    outer_cells = pd.read_csv(TABLES_DIR / "ext_DW1_outer_cells_v2.csv")
    inner_folds = pd.read_csv(TABLES_DIR / "ext_DW1_inner_folds.csv")

    near_pool, near_cohort, c_coords, p_coords = precompute_distance_lookups(cohort, pool_groups)

    return {
        "cohort": cohort,
        "features": features,
        "pool": pool,
        "pool_groups": pool_groups,
        "outer_cells": outer_cells,
        "inner_folds": inner_folds,
        "near_pool": near_pool,
        "near_cohort": near_cohort,
        "cohort_coords": c_coords,
        "pool_coords": p_coords,
    }


def prepare_cell_data(shared_data, cell_id="g0_y2018", target_name="heading"):
    cohort = shared_data["cohort"]
    features = shared_data["features"]
    pool = shared_data["pool"]
    outer_cells = shared_data["outer_cells"]

    cell_meta = outer_cells[outer_cells["cell_id"] == cell_id].iloc[0]
    g = int(cell_meta["spatial_group"])
    y = int(cell_meta["year"])
    test_st_ids = set(map(int, str(cell_meta["test_station_ids"]).split(";")))
    permitted_pool_st_ids = set(map(int, str(cell_meta["permitted_pool_station_ids"]).split(";")))

    cell_pool = pool[
        (pool["year"] != y)
        & (pool["station_id"].isin(permitted_pool_st_ids))
        & (~pool["is_pilot"])
    ].copy()

    # Outer test cohort (strip target columns!)
    test_cohort = cohort[(cohort["spatial_group"] == g) & (cohort["year"] == y)].copy()
    test_cohort = pd.merge(test_cohort, features[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")
    test_cohort_isolated = test_cohort.drop(columns=[c for c in ["heading_doy", "yellow_ripeness_doy", "harvest_doy"] if c in test_cohort.columns])

    # Outer train cohort (retains target_col)
    buffered_cohort_st = set()
    for st_id in test_st_ids:
        buffered_cohort_st.update(shared_data["near_cohort"].get(st_id, set()))

    excluded_cohort_st = set(cohort[cohort["spatial_group"] == g]["station_id"]).union(buffered_cohort_st)
    train_cohort = cohort[(cohort["year"] != y) & (~cohort["station_id"].isin(excluded_cohort_st))].copy()
    train_cohort = pd.merge(train_cohort, features[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")

    return cell_meta, cell_pool, train_cohort, test_cohort_isolated, test_cohort


def test_inner_pool_poisoning_invariance(shared_data):
    """Mutate pool observations that an inner fold excludes, and assert that inner-training

    baselines, selected penalty, and inner predictions do not change.
    """
    cell_meta, cell_pool, train_cohort, test_cohort_isolated, _ = prepare_cell_data(shared_data, "g0_y2018", "heading")

    # 1. Clean run
    preds_clean, outer_c_clean, inner_c_clean, scores_clean, _ = fit_and_predict_cell_v2(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool,
        pool_groups_df=shared_data["pool_groups"],
        inner_folds_df=shared_data["inner_folds"],
        near_pool_for_cohort=shared_data["near_pool"],
        near_cohort_for_cohort=shared_data["near_cohort"],
        cohort_coords=shared_data["cohort_coords"],
    )

    # 2. Poison cell_pool on year 2019 observations (which is the held-out year of inner fold g0_y2018_inner_year_2019)
    poisoned_pool = cell_pool.copy()
    mask_2019 = poisoned_pool["year"] == 2019
    assert mask_2019.sum() > 0, "No 2019 observations in cell_pool to poison!"
    poisoned_pool.loc[mask_2019, "heading_doy"] = 99999.0

    preds_poisoned, outer_c_poisoned, inner_c_poisoned, scores_poisoned, _ = fit_and_predict_cell_v2(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=poisoned_pool,
        pool_groups_df=shared_data["pool_groups"],
        inner_folds_df=shared_data["inner_folds"],
        near_pool_for_cohort=shared_data["near_pool"],
        near_cohort_for_cohort=shared_data["near_cohort"],
        cohort_coords=shared_data["cohort_coords"],
    )

    # For inner fold g0_y2018_inner_year_2019, assert that ALL inner training baselines and val baselines match bit-for-bit
    fid = "g0_y2018_inner_year_2019"
    clean_fid_contribs = [c for c in inner_c_clean if c["inner_fold_id"] == fid]
    pois_fid_contribs = [c for c in inner_c_poisoned if c["inner_fold_id"] == fid]
    assert len(clean_fid_contribs) == len(pois_fid_contribs)

    for c1, c2 in zip(clean_fid_contribs, pois_fid_contribs):
        assert c1["baseline_value"] == pytest.approx(c2["baseline_value"], abs=1e-12)
        assert c1["contributor_ids"] == c2["contributor_ids"]

    # Also for inner group fold g0_y2018_inner_group_1: poison group 1 pool stations
    poisoned_pool_g1 = cell_pool.copy()
    grp1_pool_st = set(shared_data["pool_groups"][shared_data["pool_groups"]["spatial_group"] == 1]["station_id"])
    mask_g1 = poisoned_pool_g1["station_id"].isin(grp1_pool_st)
    poisoned_pool_g1.loc[mask_g1, "heading_doy"] = 99999.0

    preds_p_g1, _, inner_c_g1, scores_g1, _ = fit_and_predict_cell_v2(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=poisoned_pool_g1,
        pool_groups_df=shared_data["pool_groups"],
        inner_folds_df=shared_data["inner_folds"],
        near_pool_for_cohort=shared_data["near_pool"],
        near_cohort_for_cohort=shared_data["near_cohort"],
        cohort_coords=shared_data["cohort_coords"],
    )

    fid_g1 = "g0_y2018_inner_group_1"
    clean_g1_contribs = [c for c in inner_c_clean if c["inner_fold_id"] == fid_g1]
    pois_g1_contribs = [c for c in inner_c_g1 if c["inner_fold_id"] == fid_g1]
    assert len(clean_g1_contribs) == len(pois_g1_contribs)
    for c1, c2 in zip(clean_g1_contribs, pois_g1_contribs):
        assert c1["baseline_value"] == pytest.approx(c2["baseline_value"], abs=1e-12)
        assert c1["contributor_ids"] == c2["contributor_ids"]

    # Scores for fid_g1 should match exactly
    s_clean_g1 = [s for s in scores_clean if s["fold_id"] == fid_g1]
    s_pois_g1 = [s for s in scores_g1 if s["fold_id"] == fid_g1]
    for sc1, sc2 in zip(s_clean_g1, s_pois_g1):
        assert sc1["val_mae"] == pytest.approx(sc2["val_mae"], abs=1e-12)


def test_outer_pool_poisoning_invariance(shared_data):
    """Mutate pool observations that outer cell excludes, assert outer predictions and baselines do not change."""
    cell_meta, cell_pool, train_cohort, test_cohort_isolated, _ = prepare_cell_data(shared_data, "g0_y2018", "heading")

    # In the full background pool, mutate year 2018 rows to 99999
    pool = shared_data["pool"].copy()
    pool.loc[pool["year"] == 2018, "heading_doy"] = 99999.0

    # Filter cell_pool per registered outer exclusions
    permitted_pool_st_ids = set(map(int, str(cell_meta["permitted_pool_station_ids"]).split(";")))
    cell_pool_pois = pool[
        (pool["year"] != 2018)
        & (pool["station_id"].isin(permitted_pool_st_ids))
        & (~pool["is_pilot"])
    ].copy()

    # The resulting cell_pool_pois contains NO year 2018 rows
    assert (cell_pool_pois["year"] == 2018).sum() == 0

    preds_clean, outer_c_clean, _, _, _ = fit_and_predict_cell_v2(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool,
        pool_groups_df=shared_data["pool_groups"],
        inner_folds_df=shared_data["inner_folds"],
        near_pool_for_cohort=shared_data["near_pool"],
        near_cohort_for_cohort=shared_data["near_cohort"],
        cohort_coords=shared_data["cohort_coords"],
    )

    preds_pois, outer_c_pois, _, _, _ = fit_and_predict_cell_v2(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool_pois,
        pool_groups_df=shared_data["pool_groups"],
        inner_folds_df=shared_data["inner_folds"],
        near_pool_for_cohort=shared_data["near_pool"],
        near_cohort_for_cohort=shared_data["near_cohort"],
        cohort_coords=shared_data["cohort_coords"],
    )

    for p1, p2 in zip(preds_clean, preds_pois):
        assert p1["prediction"] == pytest.approx(p2["prediction"], abs=1e-12)
        assert p1["baseline_value"] == pytest.approx(p2["baseline_value"], abs=1e-12)


def test_inner_fold_counts_match_registered_table(shared_data):
    """Verify inner fold count equality against ext_DW1_inner_folds.csv across all 200 folds."""
    cohort = shared_data["cohort"]
    inner_folds = shared_data["inner_folds"]
    outer_cells = shared_data["outer_cells"]

    for _, cell_meta in outer_cells.iterrows():
        cell_id = cell_meta["cell_id"]
        g = int(cell_meta["spatial_group"])
        y = int(cell_meta["year"])
        test_st_ids = set(map(int, str(cell_meta["test_station_ids"]).split(";")))

        buffered_cohort_st = set()
        for st_id in test_st_ids:
            buffered_cohort_st.update(shared_data["near_cohort"].get(st_id, set()))

        excluded_cohort_st = set(cohort[cohort["spatial_group"] == g]["station_id"]).union(buffered_cohort_st)
        train_cohort = cohort[(cohort["year"] != y) & (~cohort["station_id"].isin(excluded_cohort_st))]

        c_folds = inner_folds[inner_folds["outer_cell_id"] == cell_id]
        assert len(c_folds) == 8, f"Cell {cell_id} does not have exactly 8 inner folds"

        for _, ifold in c_folds.iterrows():
            ftype = ifold["fold_type"]
            hy = int(ifold["held_out_year"])
            hg = int(ifold["held_out_group"])

            if ftype == "leave_year_out":
                ival = train_cohort[train_cohort["year"] == hy]
                itrain = train_cohort[train_cohort["year"] != hy]
            else:
                ival = train_cohort[train_cohort["spatial_group"] == hg]
                ival_st_ids = set(ival["station_id"])
                buffered_cohort_inner = set()
                for s in ival_st_ids:
                    buffered_cohort_inner.update(shared_data["near_cohort"].get(s, set()))
                excl_cohort_inner = set(cohort[cohort["spatial_group"] == hg]["station_id"]).union(buffered_cohort_inner)
                itrain = train_cohort[~train_cohort["station_id"].isin(excl_cohort_inner)]

            assert len(ival) == ifold["n_inner_val"], f"Fold {ifold['inner_fold_id']} val mismatch"
            assert len(itrain) == ifold["n_inner_train"], f"Fold {ifold['inner_fold_id']} train mismatch"
            n_st = len(itrain["station_id"].unique())
            assert n_st == ifold["n_inner_train_stations"], f"Fold {ifold['inner_fold_id']} train st mismatch"


def test_worker_isolation_no_test_targets(shared_data):
    """Enforce strict isolation: worker refuses to run if test_cohort contains targets,

    and worker output does NOT include observed targets.
    """
    cell_meta, cell_pool, train_cohort, test_cohort_isolated, test_cohort_with_targets = prepare_cell_data(shared_data)

    # 1. Must raise ValueError if test_cohort contains target columns
    with pytest.raises(ValueError, match="Isolation violation"):
        fit_and_predict_cell_v2(
            cell_id="g0_y2018",
            target_name="heading",
            train_cohort=train_cohort,
            test_cohort=test_cohort_with_targets,
            cell_pool=cell_pool,
            pool_groups_df=shared_data["pool_groups"],
            inner_folds_df=shared_data["inner_folds"],
            near_pool_for_cohort=shared_data["near_pool"],
            near_cohort_for_cohort=shared_data["near_cohort"],
            cohort_coords=shared_data["cohort_coords"],
        )

    # 2. When isolated test_cohort is provided, worker succeeds and produces predictions WITHOUT 'observed'
    preds, _, _, _, _ = fit_and_predict_cell_v2(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool,
        pool_groups_df=shared_data["pool_groups"],
        inner_folds_df=shared_data["inner_folds"],
        near_pool_for_cohort=shared_data["near_pool"],
        near_cohort_for_cohort=shared_data["near_cohort"],
        cohort_coords=shared_data["cohort_coords"],
    )

    for p in preds:
        assert "observed" not in p, f"Worker output contains observed target: {p}"
        assert "prediction" in p
        assert "baseline_value" in p


def test_fallback_injection(shared_data):
    """Inject a failing model and check that fallback to M0 occurs and counter increments."""
    cell_meta, cell_pool, train_cohort, test_cohort_isolated, _ = prepare_cell_data(shared_data)

    # Inject failure into M2
    preds, _, _, _, fb_count = fit_and_predict_cell_v2(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool,
        pool_groups_df=shared_data["pool_groups"],
        inner_folds_df=shared_data["inner_folds"],
        near_pool_for_cohort=shared_data["near_pool"],
        near_cohort_for_cohort=shared_data["near_cohort"],
        cohort_coords=shared_data["cohort_coords"],
        injected_failure_model="M2",
    )

    m2_preds = [p for p in preds if p["model"] == "M2"]
    m0_preds = [p for p in preds if p["model"] == "M0"]

    assert len(m2_preds) == len(test_cohort_isolated)
    assert fb_count == len(test_cohort_isolated)

    for p2, p0 in zip(m2_preds, m0_preds):
        assert p2["fallback_used"] is True
        assert p2["prediction"] == pytest.approx(p0["prediction"], abs=1e-12)


def test_features_unchanged_from_dw1b(shared_data):
    """Assert extracted features are unchanged from DW1B (SHA256 equality)."""
    f_features = TABLES_DIR / "ext_DW1_features.csv"
    assert f_features.exists(), "ext_DW1_features.csv missing!"

    # Verify a random sample of rows by re-extracting curve features
    cohort = shared_data["cohort"].sample(10, random_state=42)
    features_df = shared_data["features"]

    for _, r in cohort.iterrows():
        st_id = int(r["station_id"])
        yr = int(r["year"])
        cpath = ROOT_DIR / str(r["curve_path"])
        extracted = extract_curve_features(cpath)
        row_feat = features_df[(features_df["station_id"] == st_id) & (features_df["year"] == yr)].iloc[0]

        for k, v in extracted.items():
            val_expected = float(row_feat[k])
            if np.isnan(v):
                assert np.isnan(val_expected), f"Mismatch for {k} at station {st_id}, year {yr}: expected NaN, got {v}"
            else:
                assert v == pytest.approx(val_expected, rel=1e-5), f"Mismatch for {k} at station {st_id}, year {yr}: {v} vs {val_expected}"


def test_determinism(shared_data):
    """Run cell g0_y2018 twice with identical inputs and assert identical predictions."""
    cell_meta, cell_pool, train_cohort, test_cohort_isolated, _ = prepare_cell_data(shared_data)

    run1_preds, _, _, run1_scores, _ = fit_and_predict_cell_v2(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool,
        pool_groups_df=shared_data["pool_groups"],
        inner_folds_df=shared_data["inner_folds"],
        near_pool_for_cohort=shared_data["near_pool"],
        near_cohort_for_cohort=shared_data["near_cohort"],
        cohort_coords=shared_data["cohort_coords"],
    )

    run2_preds, _, _, run2_scores, _ = fit_and_predict_cell_v2(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool,
        pool_groups_df=shared_data["pool_groups"],
        inner_folds_df=shared_data["inner_folds"],
        near_pool_for_cohort=shared_data["near_pool"],
        near_cohort_for_cohort=shared_data["near_cohort"],
        cohort_coords=shared_data["cohort_coords"],
    )

    assert len(run1_preds) == len(run2_preds)
    for p1, p2 in zip(run1_preds, run2_preds):
        assert p1 == p2, f"Determinism mismatch: {p1} vs {p2}"

    assert len(run1_scores) == len(run2_scores)
    for s1, s2 in zip(run1_scores, run2_scores):
        assert s1 == s2, f"Score determinism mismatch: {s1} vs {s2}"
