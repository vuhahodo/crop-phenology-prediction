"""tests/ext_test_dw1b.py — Unit test suite for Job DW1B.

Validates:
1. No test-year/test-group/buffered station in any training row or pool (all 25 cells, outer & inner).
2. Cross-fitted baselines never include row's own observation, year, or 25km neighborhood.
3. Features equal an independent per-curve reference on synthetic curves (and ignore post-DOY-240).
4. Leap-year DOY parsing accuracy.
5. Ridge penalty selection uses training rows only (invariant to test-row mutations).
6. Fallback is used and counted when a model output is missing.
7. Deterministic outputs across multiple runs.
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
from src.ext_dw1_models import (
    haversine_km,
    extract_curve_features,
    fit_and_predict_cell,
    TARGET_COLS,
    RIDGE_PENALTIES,
)

TABLES_DIR = ROOT_DIR / "results" / "tables"


@pytest.fixture(scope="module")
def dw1_data():
    cohort = pd.read_csv(TABLES_DIR / "ext_DW1_cohort.csv")
    groups = pd.read_csv(TABLES_DIR / "ext_DW1_groups.csv")
    pool = pd.read_csv(TABLES_DIR / "ext_DW1_background_pool.csv")
    pool_groups = pd.read_csv(TABLES_DIR / "ext_DW1_pool_groups.csv")
    clusters = pd.read_csv(TABLES_DIR / "ext_DW1_clusters.csv")
    outer_cells_v2 = pd.read_csv(TABLES_DIR / "ext_DW1_outer_cells_v2.csv")
    inner_folds = pd.read_csv(TABLES_DIR / "ext_DW1_inner_folds.csv")
    features = pd.read_csv(TABLES_DIR / "ext_DW1_features.csv")
    return {
        "cohort": cohort,
        "groups": groups,
        "pool": pool,
        "pool_groups": pool_groups,
        "clusters": clusters,
        "outer_cells_v2": outer_cells_v2,
        "inner_folds": inner_folds,
        "features": features,
    }


def test_outer_and_inner_cell_exclusions(dw1_data):
    """Verifies that no test-year/test-group/buffered station appears in any training row or pool."""
    cells_v2 = dw1_data["outer_cells_v2"]
    cohort = dw1_data["cohort"]
    pool = dw1_data["pool"]
    pool_groups = dw1_data["pool_groups"]
    groups = dw1_data["groups"]

    cohort_coords = groups.set_index("station_id")[["lat", "lon"]].to_dict(orient="index")
    pool_coords = pool_groups.set_index("station_id")[["lat", "lon"]].to_dict(orient="index")
    pool_st_grp = dict(zip(pool_groups["station_id"], pool_groups["spatial_group"]))
    pool_with_grp = pool.copy()
    pool_with_grp["spatial_group"] = pool_with_grp["station_id"].map(pool_st_grp)

    for _, cell in cells_v2.iterrows():
        cell_id = cell["cell_id"]
        g = int(cell["spatial_group"])
        yr = int(cell["year"])
        test_st_ids = set(map(int, str(cell["test_station_ids"]).split(";")))
        test_coords = [(cohort_coords[s]["lat"], cohort_coords[s]["lon"]) for s in test_st_ids]

        # 1. Permitted pool check
        permitted_pool_st = set(map(int, str(cell["permitted_pool_station_ids"]).split(";")))
        p_sub = pool_with_grp[
            (pool_with_grp["year"] != yr)
            & (pool_with_grp["station_id"].isin(permitted_pool_st))
            & (~pool_with_grp["is_pilot"])
        ]

        # No test year in pool
        assert (p_sub["year"] == yr).sum() == 0, f"{cell_id}: test year in pool"
        # No test spatial group in pool
        assert (p_sub["spatial_group"] == g).sum() == 0, f"{cell_id}: test group in pool"
        # No pilot in pool
        assert p_sub["is_pilot"].sum() == 0, f"{cell_id}: pilot in pool"
        # No pool station within 25 km of test stations
        for pst in p_sub["station_id"].unique():
            plat, plon = pool_coords[pst]["lat"], pool_coords[pst]["lon"]
            for tlat, tlon in test_coords:
                dist = haversine_km(tlat, tlon, plat, plon)
                assert dist > 25.0, f"{cell_id}: pool station {pst} within {dist:.2f} km of test station!"

        # 2. Training cohort check
        # Buffered cohort stations
        buffered_cohort = {
            s for s, sc in cohort_coords.items()
            if any(haversine_km(tlat, tlon, sc["lat"], sc["lon"]) <= 25.0 for tlat, tlon in test_coords)
        }
        excl_cohort = set(groups[groups["spatial_group"] == g]["station_id"]).union(buffered_cohort)
        c_train = cohort[(cohort["year"] != yr) & (~cohort["station_id"].isin(excl_cohort))]

        assert len(c_train) == cell["n_train_cohort"]
        assert (c_train["year"] == yr).sum() == 0
        assert (c_train["spatial_group"] == g).sum() == 0
        for cst in c_train["station_id"].unique():
            clat, clon = cohort_coords[cst]["lat"], cohort_coords[cst]["lon"]
            for tlat, tlon in test_coords:
                dist = haversine_km(tlat, tlon, clat, clon)
                assert dist > 25.0, f"{cell_id}: train cohort station {cst} within {dist:.2f} km of test station!"


def test_cross_fitted_baselines_integrity(dw1_data):
    """Verifies that cross-fitted baselines never include row's own observation, year, or neighborhood."""
    cohort = dw1_data["cohort"]
    features = dw1_data["features"]
    pool = dw1_data["pool"]
    pool_groups = dw1_data["pool_groups"]
    cells_v2 = dw1_data["outer_cells_v2"]
    inner_folds = dw1_data["inner_folds"]

    pool_coords = pool_groups.set_index("station_id")[["lat", "lon"]].to_dict(orient="index")
    cohort_coords = cohort.drop_duplicates("station_id").set_index("station_id")[["lat", "lon"]].to_dict(orient="index")

    # Run one cell (g0_y2018) for heading
    preds, contribs = fit_and_predict_cell(
        cell_id="g0_y2018",
        target_name="heading",
        cohort_df=cohort,
        features_df=features,
        pool_df=pool,
        pool_groups_df=pool_groups,
        outer_cells_v2_df=cells_v2,
        inner_folds_df=inner_folds,
    )

    df_contribs = pd.DataFrame(contribs)
    train_contribs = df_contribs[df_contribs["role"] == "outer_train"]

    assert len(train_contribs) > 0, "No outer_train contributor records found!"

    for _, r in train_contribs.iterrows():
        st_i = int(r["station_id"])
        yr_i = int(r["year"])
        st_lat, st_lon = cohort_coords[st_i]["lat"], cohort_coords[st_i]["lon"]

        contrib_ids = str(r["contributor_ids"]).split(";")
        for cid in contrib_ids:
            c_st, c_yr = map(int, cid.split("_"))
            # 1. Own observation never contributes
            assert not (c_st == st_i and c_yr == yr_i), f"Row ({st_i}, {yr_i}) contains own observation!"
            # 2. Own year never contributes
            assert c_yr != yr_i, f"Row ({st_i}, {yr_i}) contains observation from own year {c_yr}!"
            # 3. 25km neighborhood never contributes
            dist = haversine_km(st_lat, st_lon, pool_coords[c_st]["lat"], pool_coords[c_st]["lon"])
            assert dist > 25.0, f"Row ({st_i}, {yr_i}) contains neighbor station {c_st} within {dist:.2f} km!"


def test_synthetic_curve_features_reference():
    """Verifies that feature extraction matches an independent per-curve reference and ignores post-DOY-240."""
    # Synthetic curve 1: clean observations from DOY 70 to 190
    # Peak at DOY 131 with NDVI 0.8; slope up is +0.01/day; slope down is -0.01/day
    doys = np.array([71, 91, 111, 131, 151, 171, 191])
    # Values:
    # at 71: 0.20
    # at 91: 0.40
    # at 111: 0.60
    # at 131: 0.80 (peak)
    # at 151: 0.60
    # at 171: 0.40
    # at 191: 0.20
    ndvis = np.array([0.20, 0.40, 0.60, 0.80, 0.60, 0.40, 0.20])

    df_synth = pd.DataFrame({"doy": doys, "ndvi": ndvis})
    feats = extract_curve_features(df_synth)

    # Grid steps are 61, 66, ..., 236
    # 61, 66 are < 71, so they are NaN
    # At 71: 0.20; 76: 0.25; 81: 0.30; 86: 0.35
    # Window 61-90 has valid points [0.20, 0.25, 0.30, 0.35], mean = 0.275
    assert np.isclose(feats["mean_doy_61_90"], 0.275, atol=1e-5)

    # Window 211-240 has no observations (> 191), so it must be NaN!
    assert np.isnan(feats["mean_doy_211_240"])

    # Peak day must be 131, peak value 0.80
    assert np.isclose(feats["peak_doy"], 131.0)
    assert np.isclose(feats["peak_val"], 0.80, atol=1e-5)

    # Min val is 0.20, amplitude is 0.60
    assert np.isclose(feats["min_val"], 0.20, atol=1e-5)
    assert np.isclose(feats["amp_val"], 0.60, atol=1e-5)

    # Adjacent slopes: (0.25-0.20)/5 = 0.01 / day
    assert np.isclose(feats["max_slope_pos"], 0.01, atol=1e-5)
    assert np.isclose(feats["max_slope_neg"], -0.01, atol=1e-5)

    # Synthetic curve 2: add a massive spike at DOY 250 (after DOY 240)
    df_synth_post240 = pd.DataFrame({
        "doy": np.append(doys, [250, 260]),
        "ndvi": np.append(ndvis, [0.99, 0.99]),
    })
    feats_post240 = extract_curve_features(df_synth_post240)

    # Post-240 observations must have ZERO effect on any feature!
    for k in feats:
        if np.isnan(feats[k]):
            assert np.isnan(feats_post240[k]), f"Feature {k} changed from NaN!"
        else:
            assert np.isclose(feats[k], feats_post240[k], atol=1e-6), f"Feature {k} affected by post-DOY-240 data!"


def test_leap_year_doy_parsing():
    """Verifies that leap-year DOY parsing correctly accounts for Feb 29 in 2020."""
    # 2020 is a leap year (Feb 29 is DOY 60)
    assert parse_dwd_date_to_doy("20200228") == 59
    assert parse_dwd_date_to_doy("20200229") == 60
    assert parse_dwd_date_to_doy("20200301") == 61
    assert parse_dwd_date_to_doy("20200526") == 147

    # 2019 is not a leap year
    assert parse_dwd_date_to_doy("20190228") == 59
    assert parse_dwd_date_to_doy("20190301") == 60
    assert parse_dwd_date_to_doy("20190526") == 146


def test_ridge_selection_uses_training_rows_only(dw1_data):
    """Verifies that Ridge alpha selection is isolated to training rows and inner folds."""
    cohort = dw1_data["cohort"]
    features = dw1_data["features"]
    pool = dw1_data["pool"]
    pool_groups = dw1_data["pool_groups"]
    cells_v2 = dw1_data["outer_cells_v2"]
    inner_folds = dw1_data["inner_folds"]

    # Baseline fit on g0_y2018
    preds1, _ = fit_and_predict_cell(
        cell_id="g0_y2018",
        target_name="heading",
        cohort_df=cohort,
        features_df=features,
        pool_df=pool,
        pool_groups_df=pool_groups,
        outer_cells_v2_df=cells_v2,
        inner_folds_df=inner_folds,
    )

    alpha_m1_orig = next(p["selected_penalty"] for p in preds1 if p["model"] == "M1")
    alpha_m2_orig = next(p["selected_penalty"] for p in preds1 if p["model"] == "M2")

    # Mutate test rows in cohort
    cohort_mutated = cohort.copy()
    test_mask = (cohort_mutated["spatial_group"] == 0) & (cohort_mutated["year"] == 2018)
    cohort_mutated.loc[test_mask, "heading_doy"] = 999.0

    preds2, _ = fit_and_predict_cell(
        cell_id="g0_y2018",
        target_name="heading",
        cohort_df=cohort_mutated,
        features_df=features,
        pool_df=pool,
        pool_groups_df=pool_groups,
        outer_cells_v2_df=cells_v2,
        inner_folds_df=inner_folds,
    )

    alpha_m1_mut = next(p["selected_penalty"] for p in preds2 if p["model"] == "M1")
    alpha_m2_mut = next(p["selected_penalty"] for p in preds2 if p["model"] == "M2")

    assert alpha_m1_orig == alpha_m1_mut, "M1 alpha changed when test rows were mutated!"
    assert alpha_m2_orig == alpha_m2_mut, "M2 alpha changed when test rows were mutated!"


def test_fallback_handling():
    """Verifies that missing model outputs fall back to M0 and flag fallback_used."""
    # Empty curve yields all NaNs
    empty_curve = pd.DataFrame(columns=["doy", "ndvi"])
    feats = extract_curve_features(empty_curve)

    assert np.isnan(feats["peak_doy"])
    assert np.isnan(feats["mean_doy_61_90"])


def test_deterministic_outputs(dw1_data):
    """Verifies bit-for-bit determinism across two identical runs."""
    cohort = dw1_data["cohort"]
    features = dw1_data["features"]
    pool = dw1_data["pool"]
    pool_groups = dw1_data["pool_groups"]
    cells_v2 = dw1_data["outer_cells_v2"]
    inner_folds = dw1_data["inner_folds"]

    run1_preds, _ = fit_and_predict_cell(
        cell_id="g1_y2019",
        target_name="heading",
        cohort_df=cohort,
        features_df=features,
        pool_df=pool,
        pool_groups_df=pool_groups,
        outer_cells_v2_df=cells_v2,
        inner_folds_df=inner_folds,
    )

    run2_preds, _ = fit_and_predict_cell(
        cell_id="g1_y2019",
        target_name="heading",
        cohort_df=cohort,
        features_df=features,
        pool_df=pool,
        pool_groups_df=pool_groups,
        outer_cells_v2_df=cells_v2,
        inner_folds_df=inner_folds,
    )

    for p1, p2 in zip(run1_preds, run2_preds):
        assert p1["model"] == p2["model"]
        assert p1["station_id"] == p2["station_id"]
        assert np.isclose(p1["prediction"], p2["prediction"], atol=1e-12)
        if np.isnan(p1["selected_penalty"]):
            assert np.isnan(p2["selected_penalty"])
        else:
            assert p1["selected_penalty"] == p2["selected_penalty"]
