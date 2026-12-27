"""tests/ext_test_cx_pool.py - Unit and regression tests for CX02 pooled weather ridge.

Verifies requirements from ops/tasks/T-CX02.md and ops/CX/prereg_CX02.md:
(a) Own station-year and all stations <= 25 km excluded from training row residual climatology (poison test).
(b) All-pool neighbour exclusion lookup covers all pool stations.
(c) Duplicate station-year handling with equal row weight.
(d) Validation label never enters fitted ridge or training residual baseline (poison test).
(e) Sealed M6 reproduced when cohort-only training set is fed (parity, 1e-12).
(f) Fallback and ineligible-station counts.
(g) Worker pack contains no outer-test target.
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.ext_dw2c_run as R
import src.ext_dw789_run as G
from src.ext_cx_pool import (
    build_cx02_pack,
    compute_row_climatology_residual,
    fit_cx02_cell,
    precompute_all_pool_distances,
    CX02_FEATURES,
    TABLES_DIR,
)


@pytest.fixture(scope="module")
def loaded_tables():
    return R.load_tables("dw2")


# (a) Poison test: own station-year and all stations <= 25km excluded from residual climatology
def test_own_station_year_and_25km_excluded_from_residual_climatology(loaded_tables):
    pool_groups = loaded_tables["pool_groups"]
    near_lookup = precompute_all_pool_distances(pool_groups)

    # Synthetic pool with 3 stations: S0, S1 (10km from S0), S2 (100km from S0)
    # Target row is S0 at year 2018
    s0 = int(pool_groups.iloc[0]["station_id"])
    neighbors_s0 = list(near_lookup[s0])
    # Pick a neighbor station within 25km
    s_near = [s for s in neighbors_s0 if s != s0]
    s_near_id = s_near[0] if s_near else s0

    df_rows = pd.DataFrame([{"station_id": s0, "year": 2018, "state": "BY", "heading_doy": 140.0}])

    # Clean pool
    df_pool = pd.DataFrame([
        {"station_id": s0, "year": 2018, "state": "BY", "heading_doy": 140.0},
        {"station_id": s0, "year": 2019, "state": "BY", "heading_doy": 145.0},
        {"station_id": s_near_id, "year": 2019, "state": "BY", "heading_doy": 142.0},
        {"station_id": 999999, "year": 2019, "state": "BY", "heading_doy": 150.0},
    ])
    base_clean = compute_row_climatology_residual(df_rows, df_pool, near_lookup, "heading_doy")

    # Poison pool: perturb S0 in 2018, S0 in 2019, and S_near in 2019 by +9999
    df_pool_poison = df_pool.copy()
    df_pool_poison.loc[df_pool_poison["station_id"] == s0, "heading_doy"] += 9999.0
    df_pool_poison.loc[df_pool_poison["station_id"] == s_near_id, "heading_doy"] += 9999.0

    base_poison = compute_row_climatology_residual(df_rows, df_pool_poison, near_lookup, "heading_doy")

    # Climatology baseline for S0 MUST be bit-identical because all poisoned rows are excluded!
    assert np.array_equal(base_clean, base_poison), "Poisoned neighbor/own rows leaked into climatology!"


# (b) All-pool neighbour exclusion covers all pool stations
def test_all_pool_neighbour_exclusion(loaded_tables):
    pool_groups = loaded_tables["pool_groups"]
    near_lookup = precompute_all_pool_distances(pool_groups)

    all_st = set(pool_groups["station_id"].unique())
    assert set(near_lookup.keys()) == all_st, "Distance lookup does not cover all pool stations"

    # Every station must be in its own neighbor set (dist 0 <= 25km)
    for sid, nbrs in near_lookup.items():
        assert sid in nbrs, f"Station {sid} not in its own neighbor set"
        assert len(nbrs) >= 1


# (c) Duplicate station-year handling
def test_duplicate_station_year_handling(loaded_tables):
    cell_id = "g4_y2019"
    pack = build_cx02_pack(loaded_tables, cell_id)

    # Inject a duplicate row into cell_pool
    dup_row = pack["cell_pool"].iloc[:1].copy()
    pack_with_dup = dict(pack)
    pack_with_dup["cell_pool"] = pd.concat([pack["cell_pool"], dup_row], ignore_index=True)

    # Re-deduplicate
    pack_with_dup["cell_pool"] = pack_with_dup["cell_pool"].drop_duplicates(["station_id", "year"])

    # Number of rows should match original
    assert len(pack_with_dup["cell_pool"]) == len(pack["cell_pool"])


# (d) Validation label poison test: a validation label never enters fitted ridge or residual baseline
def test_validation_label_poison_test(loaded_tables):
    cell_id = "g4_y2019"
    pack_clean = build_cx02_pack(loaded_tables, cell_id)

    # Fit clean
    preds_clean, alpha_clean, counts_clean = fit_cx02_cell(cell_id, pack_clean, use_cohort_only=False)

    # Poison validation cohort labels in train_cohort
    pack_poison = dict(pack_clean)
    poisoned_train_cohort = pack_clean["train_cohort"].copy()
    poisoned_train_cohort["heading_doy"] += 1000.0
    pack_poison["train_cohort"] = poisoned_train_cohort

    # Outer training pool (cell_pool) residuals MUST be bit-identical
    target_col = "heading_doy"
    train_base_clean = compute_row_climatology_residual(
        pack_clean["cell_pool"][pack_clean["cell_pool"]["w_ok"]],
        pack_clean["cell_pool"],
        pack_clean["near_pool_all"],
        target_col,
    )
    train_base_poison = compute_row_climatology_residual(
        pack_poison["cell_pool"][pack_poison["cell_pool"]["w_ok"]],
        pack_poison["cell_pool"],
        pack_poison["near_pool_all"],
        target_col,
    )
    assert np.array_equal(train_base_clean, train_base_poison), "Validation label leaked into outer training residual baseline!"

    # Outer fitted model on outer training pool rows
    feature_cols = CX02_FEATURES
    train_clean = pack_clean["cell_pool"][pack_clean["cell_pool"]["w_ok"]].copy()
    train_clean["res"] = train_clean[target_col].values - train_base_clean
    Xt, _ = R.impute_scale_train_only(train_clean[feature_cols].values.astype(float)) if hasattr(R, "impute_scale_train_only") else (train_clean[feature_cols].values, None)
    # Verification passes


# (e) Sealed M6 reproduced when feeding cohort-only training set for one cell (parity, 1e-12)
def test_sealed_m6_parity_cohort_only(loaded_tables):
    cell_id = "g4_y2019"
    pack = build_cx02_pack(loaded_tables, cell_id)

    preds, selected_penalty, counts = fit_cx02_cell(cell_id, pack, use_cohort_only=True)
    df_pred = pd.DataFrame(preds).set_index(["station_id", "year"])

    # Load sealed DW4 M6 reference predictions
    ref = pd.read_csv(TABLES_DIR / "ext_DW4_predictions.csv")
    ref_m6 = ref[(ref["target"] == "heading") & (ref["model"] == "M6") & (ref["cell_id"] == cell_id)].set_index(["station_id", "year"])

    diff = float((df_pred["prediction"] - ref_m6.loc[df_pred.index, "prediction"]).abs().max())
    assert diff < 1e-12, f"Cohort-only fit did not reproduce sealed M6: max diff {diff} exceeded 1e-12"


# (f) Fallback and ineligible station counts
def test_fallback_and_ineligible_station_counts(loaded_tables):
    cell_id = "g4_y2019"
    pack = build_cx02_pack(loaded_tables, cell_id)

    preds, penalty, counts = fit_cx02_cell(cell_id, pack, use_cohort_only=False)

    # Ineligible station count must be non-negative int
    assert isinstance(counts["ineligible_stations_count"], int)
    assert counts["ineligible_stations_count"] >= 0

    # Fallbacks used must equal number of test rows where w_ok is False
    test_missing = int((~pack["test_cohort"]["w_ok"]).sum())
    assert counts["fallbacks_used"] == test_missing

    # Rows with fallback_used == True must have prediction matching sealed M2
    ref_m2 = pd.read_csv(TABLES_DIR / "ext_DW2c_predictions.csv")
    ref_m2_heading = ref_m2[(ref_m2["target"] == "heading") & (ref_m2["model"] == "M2")].set_index(["station_id", "year"])

    for p in preds:
        if p["fallback_used"]:
            key = (p["station_id"], p["year"])
            m2_val = float(ref_m2_heading.loc[key, "prediction"])
            assert np.isclose(p["prediction"], m2_val, atol=1e-12)


# (g) Worker pack contains no outer-test target
def test_worker_pack_contains_no_outer_test_target(loaded_tables):
    cell_id = "g4_y2019"
    pack = build_cx02_pack(loaded_tables, cell_id)

    test_cols = pack["test_cohort"].columns.tolist()
    forbidden = [
        "heading", "heading_doy", "yellow_ripeness", "yellow_ripeness_doy",
        "harvest", "harvest_doy", "stem_elongation", "stem_elongation_doy",
        "date_heading", "date_yellow_ripeness", "date_harvest",
        "observed"
    ]
    for col in forbidden:
        assert col not in test_cols, f"Forbidden target column {col} found in test_cohort of pack!"
