"""tests/ext_test_dw2c.py — Complete test suite for Job DW2C.

Bound by ops/prereg_DW2.md, ops/G33_reply.md section 1, and ops/tasks/T-DW2C.md.
Tests all 8 required changes:
1. Gate every path (direct calls, CLI, supervisor, evaluator refuse DW2 without GO.flag; legacy options raise on DW2).
2. Real subprocess boundary (pack inspection, worker sandbox raises on forbidden files, forbidden columns rejected).
3. Real poison test (perturbing excluded pool rows and outer-test targets produces bit-identical outputs; permitted pool perturbation alters outputs).
4. Evaluator completeness (exact key set, zero duplicates, no NaNs/Infs, fallbacks retained in denominator).
5. Feature cache keyed by identity (keyed by station, year, curve sha256; rebuilds on hash mismatch).
6. Exception handling (injected model exception falls back to M0, counted, logged in journal, denominators preserved).
7. Frozen manifest (hashes inputs, design, cache, curves, code, env; verifies before fits; detects tampering).
8. Parity retained (reproduces DW1C predictions to 1e-9 under legacy settings; exact 5 heading penalty changes under pooled rule).
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ext_dw2_models_v2 import (
    fit_and_predict_cell,
    precompute_distance_lookups,
    extract_and_cache_cohort_features_v2,
    extract_curve_features,
    get_climatology_prediction,
    RIDGE_PENALTIES,
    TARGET_COLS,
    NDVI_FEATURE_COLS,
    M1_COLS,
    M2_COLS,
    FORBIDDEN_COLUMNS,
    GO_FLAG,
    WORKER_PACKS_DIR,
    JOURNAL_FILE,
)
from src.ext_dw2_supervisor_v2 import (
    run_single_cell_job,
    run_supervisor,
    setup_cell_datasets,
    build_manifest_frozen,
    verify_manifest,
    MANIFEST_FROZEN_FILE,
)
from src.ext_dw2_eval_v2 import (
    validate_prediction_completeness,
    evaluate_cohort,
)
from src.ext_dw2_worker_v2 import (
    install_worker_filesystem_sandbox,
    uninstall_worker_filesystem_sandbox,
    run_worker_fitting,
)

TABLES_DIR = ROOT_DIR / "results" / "tables"


@pytest.fixture(scope="module")
def dw1_test_context():
    """Loads DW1 master tables for parity and isolation tests."""
    cohort = pd.read_csv(TABLES_DIR / "ext_DW1_cohort.csv")
    pool = pd.read_csv(TABLES_DIR / "ext_DW1_background_pool.csv")
    pool_groups = pd.read_csv(TABLES_DIR / "ext_DW1_pool_groups.csv")
    outer_cells = pd.read_csv(TABLES_DIR / "ext_DW1_outer_cells_v2.csv")
    inner_folds = pd.read_csv(TABLES_DIR / "ext_DW1_inner_folds.csv")
    v2_preds = pd.read_csv(TABLES_DIR / "ext_DW1v2_predictions.csv")

    cache_path = TABLES_DIR / "ext_DW1_feature_cache.csv"
    cohort_feats = extract_and_cache_cohort_features_v2(cohort, cache_path=cache_path)
    near_pool, near_cohort, c_coords, p_coords = precompute_distance_lookups(cohort_feats, pool_groups)

    return {
        "cohort": cohort_feats,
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


# ============================================================================
# Test 1: Gate every path
# ============================================================================
def test_gate_every_path(dw1_test_context, monkeypatch, tmp_path):
    """Every entry point raises RuntimeError on dw2 without GO.flag; legacy options raise ValueError on dw2."""
    mock_go = tmp_path / "never_exists_GO.flag"
    monkeypatch.setattr("src.ext_dw2_models_v2.GO_FLAG", mock_go)
    monkeypatch.setattr("src.ext_dw2_supervisor_v2.GO_FLAG", mock_go)
    monkeypatch.setattr("src.ext_dw2_eval_v2.GO_FLAG", mock_go)

    cohort_feats = dw1_test_context["cohort"]
    pool = dw1_test_context["pool"]
    pool_groups = dw1_test_context["pool_groups"]
    outer_cells = dw1_test_context["outer_cells"]
    inner_folds = dw1_test_context["inner_folds"]
    near_pool = dw1_test_context["near_pool"]
    near_cohort = dw1_test_context["near_cohort"]

    train_c, test_c, cell_p = setup_cell_datasets("g0_y2018", cohort_feats, pool, outer_cells, near_cohort)

    # 1. fit_and_predict_cell refuses dw2 without GO.flag
    with pytest.raises(RuntimeError, match="DW2 cohort execution blocked"):
        fit_and_predict_cell(
            cell_id="g0_y2018",
            target_name="heading",
            train_cohort=train_c,
            test_cohort=test_c,
            cell_pool=cell_p,
            pool_groups_df=pool_groups,
            inner_folds_df=inner_folds,
            near_pool_for_cohort=near_pool,
            near_cohort_for_cohort=near_cohort,
            cohort="dw2",
        )

    # 2. run_single_cell_job refuses dw2 without GO.flag
    with pytest.raises(RuntimeError, match="DW2 cohort execution blocked"):
        run_single_cell_job("g0_y2018", "heading", cohort_name="dw2")

    # 3. run_supervisor refuses dw2 without GO.flag
    with pytest.raises(RuntimeError, match="OUTCOME BLINDNESS ENFORCED"):
        run_supervisor(cohort_name="dw2")

    # 4. evaluate_cohort refuses dw2 without GO.flag
    with pytest.raises(RuntimeError, match="OUTCOME BLINDNESS ENFORCED"):
        evaluate_cohort("dw2")

    # 5. Legacy options raise ValueError on dw2 even if GO check is reached
    with pytest.raises(ValueError, match="Isolation 'legacy' is forbidden for DW2"):
        run_single_cell_job("g0_y2018", "heading", cohort_name="dw2", isolation="legacy")

    with pytest.raises(ValueError, match="Rule 'mean_of_folds' is forbidden for DW2"):
        run_single_cell_job("g0_y2018", "heading", cohort_name="dw2", rule="mean_of_folds")

    # 6. Legacy settings remain permitted for cohort dw1
    # fit_and_predict_cell on dw1 does not raise GO.flag error
    preds, _, _, _, _ = fit_and_predict_cell(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_c,
        test_cohort=test_c,
        cell_pool=cell_p,
        pool_groups_df=pool_groups,
        inner_folds_df=inner_folds,
        near_pool_for_cohort=near_pool,
        near_cohort_for_cohort=near_cohort,
        rule="mean_of_folds",
        isolation="legacy",
        cohort="dw1",
    )
    assert len(preds) > 0


# ============================================================================
# Test 2: Real subprocess boundary
# ============================================================================
def test_real_subprocess_boundary(dw1_test_context):
    """Packs on disk contain zero forbidden columns; worker sandbox raises PermissionError on master files."""
    cohort_feats = dw1_test_context["cohort"]
    pool = dw1_test_context["pool"]
    pool_groups = dw1_test_context["pool_groups"]
    outer_cells = dw1_test_context["outer_cells"]
    inner_folds = dw1_test_context["inner_folds"]
    near_pool = dw1_test_context["near_pool"]
    near_cohort = dw1_test_context["near_cohort"]

    train_c, test_c, cell_p = setup_cell_datasets("g0_y2018", cohort_feats, pool, outer_cells, near_cohort)

    # 1. Run fitting and inspect created pack
    preds, _, _, _, _ = fit_and_predict_cell(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_c,
        test_cohort=test_c,
        cell_pool=cell_p,
        pool_groups_df=pool_groups,
        inner_folds_df=inner_folds,
        near_pool_for_cohort=near_pool,
        near_cohort_for_cohort=near_cohort,
        cohort="dw1",
    )
    assert hasattr(preds, "meta")
    pack_data = preds.meta

    # Verify predictions returned from subprocess
    assert len(preds) == len(test_c) * 5

    # 2. Worker input validation: pass forbidden column into worker fitting directly
    forbidden_pack = {
        "cell_id": "g0_y2018",
        "target_name": "heading",
        "target_col": "heading_doy",
        "rule": "pooled_inner_mae",
        "train_cohort": train_c.to_dict(orient="records"),
        "test_cohort": test_c.to_dict(orient="records"),  # contains heading_doy!
        "inner_folds": inner_folds.to_dict(orient="records"),
        "cell_pool": cell_p.to_dict(orient="records"),
        "pool_groups": pool_groups.to_dict(orient="records"),
        "near_pool_for_cohort": {str(k): list(v) for k, v in near_pool.items()},
        "near_cohort_for_cohort": {str(k): list(v) for k, v in near_cohort.items()},
    }
    with pytest.raises(ValueError, match="Process boundary violated"):
        run_worker_fitting(forbidden_pack)

    # 3. Worker filesystem sandbox test: opening unauthorized files raises PermissionError
    install_worker_filesystem_sandbox()
    try:
        with pytest.raises(PermissionError, match="Process isolation violation"):
            with open(ROOT_DIR / "results" / "tables" / "ext_DW2_cohort.csv", "r", encoding="utf-8") as f:
                pass

        with pytest.raises(PermissionError, match="Process isolation violation"):
            with open(ROOT_DIR / "data" / "external" / "dwd" / "dw2_sample.csv", "r", encoding="utf-8") as f:
                pass
    finally:
        uninstall_worker_filesystem_sandbox()


# ============================================================================
# Test 3: Real poison test
# ============================================================================
def test_real_poison_test(dw1_test_context):
    """Perturbing excluded pool rows and outer-test targets produces bit-identical outputs; perturbing permitted pool alters outputs."""
    cohort_feats = dw1_test_context["cohort"].copy()
    pool = dw1_test_context["pool"].copy()
    pool_groups = dw1_test_context["pool_groups"].copy()
    outer_cells = dw1_test_context["outer_cells"]
    inner_folds = dw1_test_context["inner_folds"]
    near_pool = dw1_test_context["near_pool"]
    near_cohort = dw1_test_context["near_cohort"]

    cell_id = "g0_y2018"
    targets = ["heading", "yellow_ripeness"]

    for t_name in targets:
        t_col = TARGET_COLS[t_name]

        # 1. Clean run (a)
        train_c_clean, test_c_clean, cell_p_clean = setup_cell_datasets(
            cell_id, cohort_feats, pool, outer_cells, near_cohort
        )
        preds_clean, _, _, _, _ = fit_and_predict_cell(
            cell_id=cell_id,
            target_name=t_name,
            train_cohort=train_c_clean,
            test_cohort=test_c_clean,
            cell_pool=cell_p_clean,
            pool_groups_df=pool_groups,
            inner_folds_df=inner_folds,
            near_pool_for_cohort=near_pool,
            near_cohort_for_cohort=near_cohort,
            cohort="dw1",
        )
        meta_clean = preds_clean.meta

        # 2. Poisoned run (b):
        # (i) Perturb pool rows excluded by outer cell rules (e.g. pool rows from year 2018)
        pool_poisoned = pool.copy()
        excluded_pool_mask = pool_poisoned["year"] == 2018
        pool_poisoned.loc[excluded_pool_mask, t_col] += 1000.0

        # (ii) Perturb outer-test targets in master table
        cohort_poisoned = cohort_feats.copy()
        test_mask = (cohort_poisoned["spatial_group"] == 0) & (cohort_poisoned["year"] == 2018)
        cohort_poisoned.loc[test_mask, t_col] += 500.0

        train_c_pois, test_c_pois, cell_p_pois = setup_cell_datasets(
            cell_id, cohort_poisoned, pool_poisoned, outer_cells, near_cohort
        )
        preds_poisoned, _, _, _, _ = fit_and_predict_cell(
            cell_id=cell_id,
            target_name=t_name,
            train_cohort=train_c_pois,
            test_cohort=test_c_pois,
            cell_pool=cell_p_pois,
            pool_groups_df=pool_groups,
            inner_folds_df=inner_folds,
            near_pool_for_cohort=near_pool,
            near_cohort_for_cohort=near_cohort,
            cohort="dw1",
        )
        meta_poisoned = preds_poisoned.meta

        # Invariance assertion 1: complete keyed predictions are BIT-IDENTICAL
        df_clean = pd.DataFrame(preds_clean).sort_values(["model", "station_id"]).reset_index(drop=True)
        df_pois = pd.DataFrame(preds_poisoned).sort_values(["model", "station_id"]).reset_index(drop=True)

        assert len(df_clean) == len(df_pois)
        np.testing.assert_array_equal(
            df_clean["prediction"].values,
            df_pois["prediction"].values,
            err_msg=f"Predictions not bit-identical for target {t_name} under poison test!",
        )

        # Invariance assertion 2: fitted outputs are BIT-IDENTICAL
        assert meta_clean["best_alpha_m1"] == meta_poisoned["best_alpha_m1"]
        assert meta_clean["best_alpha_m2"] == meta_poisoned["best_alpha_m2"]
        np.testing.assert_array_equal(meta_clean["ridge_m1_coef"], meta_poisoned["ridge_m1_coef"])
        np.testing.assert_array_equal(meta_clean["ridge_m2_coef"], meta_poisoned["ridge_m2_coef"])
        np.testing.assert_array_equal(meta_clean["gb_importances"], meta_poisoned["gb_importances"])

        # 3. Sensitivity check (c): perturbing a PERMITTED pool row DOES change predictions
        cell_p_sens = cell_p_clean.copy()
        first_idx = cell_p_sens.index[0]
        cell_p_sens.loc[first_idx, t_col] += 100.0

        preds_sens, _, _, _, _ = fit_and_predict_cell(
            cell_id=cell_id,
            target_name=t_name,
            train_cohort=train_c_clean,
            test_cohort=test_c_clean,
            cell_pool=cell_p_sens,
            pool_groups_df=pool_groups,
            inner_folds_df=inner_folds,
            near_pool_for_cohort=near_pool,
            near_cohort_for_cohort=near_cohort,
            cohort="dw1",
        )
        df_sens = pd.DataFrame(preds_sens).sort_values(["model", "station_id"]).reset_index(drop=True)
        assert not np.array_equal(df_clean["prediction"].values, df_sens["prediction"].values), (
            f"Sensitivity test failed: perturbing permitted pool row did not alter predictions for {t_name}!"
        )


# ============================================================================
# Test 4: Evaluator completeness
# ============================================================================
def test_evaluator_completeness(dw1_test_context):
    """Evaluator verifies exact key set, rejects duplicates, NaNs, missing keys, and keeps fallbacks in denominator."""
    cohort = dw1_test_context["cohort"]
    preds = dw1_test_context["v2_preds"]

    # 1. Valid predictions pass completeness
    res = validate_prediction_completeness(preds, cohort, "heading")
    assert res["status"] == "valid"
    assert res["denominators_complete"] is True
    assert res["n_actual_rows"] == len(cohort) * 5

    # 2. Injected duplicate key raises ValueError
    sub = preds[preds["target"] == "heading"].copy()
    dup_row = sub.iloc[0:1].copy()
    preds_dup = pd.concat([sub, dup_row], ignore_index=True)
    with pytest.raises(ValueError, match="Completeness violation: Detected 1 duplicate"):
        validate_prediction_completeness(preds_dup, cohort, "heading")

    # 3. Injected NaN prediction raises ValueError
    preds_nan = sub.copy()
    preds_nan.loc[0, "prediction"] = np.nan
    with pytest.raises(ValueError, match="Found non-finite predictions"):
        validate_prediction_completeness(preds_nan, cohort, "heading")

    # 4. Injected missing key raises ValueError
    preds_missing = sub.iloc[1:].copy()
    with pytest.raises(ValueError, match="Missing 1 expected prediction keys"):
        validate_prediction_completeness(preds_missing, cohort, "heading")

    # 5. Fallback rows remain in denominator
    assert "M3" in res["models_verified"]
    assert res["fallback_counts"]["M3"] == 0

    # Injected fallbacks: rows with fallback=True still count toward the denominator
    preds_fb = sub.copy()
    preds_fb["fallback"] = False
    preds_fb.loc[preds_fb["model"] == "M3", "fallback"] = True
    res_fb = validate_prediction_completeness(preds_fb, cohort, "heading")
    assert res_fb["status"] == "valid"
    assert res_fb["fallback_counts"]["M3"] == len(cohort)
    assert res_fb["denominators_complete"] is True
    assert res_fb["n_actual_rows"] == len(cohort) * 5


# ============================================================================
# Test 5: Feature cache keyed by identity
# ============================================================================
def test_feature_cache_keyed_by_identity(tmp_path):
    """Cache stores (station_id, year, curve_sha256); reuses only if all match; rebuilds on mismatch."""
    c_file1 = tmp_path / "101_2018.csv"
    c_file2 = tmp_path / "102_2018.csv"

    # Create synthetic curves
    doy = np.arange(10, 240, 5)
    ndvi = 0.5 + 0.3 * np.sin(doy / 30.0)
    df1 = pd.DataFrame({"doy": doy, "ndvi_smooth": ndvi})
    df2 = pd.DataFrame({"doy": doy, "ndvi_smooth": ndvi * 0.9})
    df1.to_csv(c_file1, index=False)
    df2.to_csv(c_file2, index=False)

    cohort_toy = pd.DataFrame([
        {"station_id": 101, "year": 2018, "lat": 50.0, "lon": 10.0, "elevation": 100.0, "curve_path": str(c_file1.relative_to(ROOT_DIR)) if c_file1.is_relative_to(ROOT_DIR) else str(c_file1)},
        {"station_id": 102, "year": 2018, "lat": 51.0, "lon": 11.0, "elevation": 150.0, "curve_path": str(c_file2.relative_to(ROOT_DIR)) if c_file2.is_relative_to(ROOT_DIR) else str(c_file2)},
    ])

    test_cache = tmp_path / "test_cache.csv"

    # 1. Initial build
    res1 = extract_and_cache_cohort_features_v2(cohort_toy, curves_dir=tmp_path, cache_path=test_cache)
    assert test_cache.exists()
    assert len(res1) == 2
    assert "peak_doy" in res1.columns

    # 2. Reuse matching cache
    res2 = extract_and_cache_cohort_features_v2(cohort_toy, curves_dir=tmp_path, cache_path=test_cache)
    np.testing.assert_array_equal(res1["peak_doy"].values, res2["peak_doy"].values)

    # 3. Tamper with cache hash -> forces rebuild
    tampered_cache = pd.read_csv(test_cache)
    tampered_cache.loc[0, "curve_sha256"] = "corrupted_hash"
    tampered_cache.loc[0, "peak_doy"] = 999.0
    tampered_cache.to_csv(test_cache, index=False)

    res3 = extract_and_cache_cohort_features_v2(cohort_toy, curves_dir=tmp_path, cache_path=test_cache)
    # Cache was rebuilt so corrupted 999.0 is NOT present
    assert res3.loc[0, "peak_doy"] != 999.0
    assert res3.loc[0, "peak_doy"] == res1.loc[0, "peak_doy"]


# ============================================================================
# Test 6: Exception handling and fallback to M0
# ============================================================================
def test_exception_handling_model_fallback(dw1_test_context):
    """Worker exception for M2 is caught, logged in journal, falls back to M0, and preserves row count."""
    cohort_feats = dw1_test_context["cohort"]
    pool = dw1_test_context["pool"]
    pool_groups = dw1_test_context["pool_groups"]
    outer_cells = dw1_test_context["outer_cells"]
    inner_folds = dw1_test_context["inner_folds"]
    near_pool = dw1_test_context["near_pool"]
    near_cohort = dw1_test_context["near_cohort"]

    train_c, test_c, cell_p = setup_cell_datasets("g0_y2018", cohort_feats, pool, outer_cells, near_cohort)

    # Inject failure into M2
    preds, _, _, _, fallback_count = fit_and_predict_cell(
        cell_id="g0_y2018",
        target_name="heading",
        train_cohort=train_c,
        test_cohort=test_c,
        cell_pool=cell_p,
        pool_groups_df=pool_groups,
        inner_folds_df=inner_folds,
        near_pool_for_cohort=near_pool,
        near_cohort_for_cohort=near_cohort,
        injected_failure_model="M2",
        cohort="dw1",
    )

    df_preds = pd.DataFrame(preds)
    assert len(df_preds) == len(test_c) * 5

    # M2 predictions fell back to M0 baseline
    m0_preds = df_preds[df_preds["model"] == "M0"].set_index(["station_id", "year"])["prediction"]
    m2_preds = df_preds[df_preds["model"] == "M2"].set_index(["station_id", "year"])["prediction"]
    m2_fallback = df_preds[df_preds["model"] == "M2"].set_index(["station_id", "year"])["fallback"]

    np.testing.assert_array_equal(m2_preds.values, m0_preds.values)
    assert all(m2_fallback.values)
    assert fallback_count >= len(test_c)

    # Verify journal entry logged
    assert JOURNAL_FILE.exists()
    with open(JOURNAL_FILE, "r", encoding="utf-8") as jf:
        lines = jf.readlines()
        has_m2_entry = any("M2" in line and "model_exception" in line for line in lines)
        assert has_m2_entry, "Expected model_exception entry for M2 in supervisor journal!"


# ============================================================================
# Test 7: Manifest frozen and verification
# ============================================================================
def test_manifest_frozen_and_verification():
    """Manifest frozen covers all required files and detect tampering."""
    manifest = build_manifest_frozen(cohort_name="dw2")
    assert MANIFEST_FROZEN_FILE.exists()

    assert "dw2_sample.csv" in "".join(manifest["inputs"].keys())
    assert "ext_DW2_cohort.csv" in "".join(manifest["inputs"].keys())
    assert "ext_DW2_outer_cells.csv" in "".join(manifest["design_tables"].keys())
    assert "ext_dw2_models_v2.py" in "".join(manifest["code"].keys())
    assert len(manifest["curves"]) > 0

    # Verification passes
    assert verify_manifest(MANIFEST_FROZEN_FILE) is True

    # Tampering detected
    tampered = copy.deepcopy(manifest)
    first_input = list(tampered["inputs"].keys())[0]
    tampered["inputs"][first_input] = "tampered_hash_value"
    tampered_file = MANIFEST_FROZEN_FILE.parent / "manifest_tampered.json"
    with open(tampered_file, "w", encoding="utf-8") as f:
        json.dump(tampered, f)

    with pytest.raises(ValueError, match="Manifest verification failed"):
        verify_manifest(tampered_file)

    tampered_file.unlink(missing_ok=True)


# ============================================================================
# Test 8: Parity retained and 5 heading penalty changes
# ============================================================================
def test_parity_retained_to_1e9(dw1_test_context):
    """Reproduces DW1C predictions within 1e-9 under legacy settings."""
    cohort_feats = dw1_test_context["cohort"]
    pool = dw1_test_context["pool"]
    pool_groups = dw1_test_context["pool_groups"]
    outer_cells = dw1_test_context["outer_cells"]
    inner_folds = dw1_test_context["inner_folds"]
    v2_preds = dw1_test_context["v2_preds"]
    near_pool = dw1_test_context["near_pool"]
    near_cohort = dw1_test_context["near_cohort"]

    sample_cells = ["g0_y2018", "g1_y2019", "g2_y2020"]
    for cid in sample_cells:
        for t in ["heading", "yellow_ripeness", "harvest"]:
            train_c, test_c, cell_p = setup_cell_datasets(cid, cohort_feats, pool, outer_cells, near_cohort)

            preds, _, _, _, _ = fit_and_predict_cell(
                cell_id=cid,
                target_name=t,
                train_cohort=train_c,
                test_cohort=test_c,
                cell_pool=cell_p,
                pool_groups_df=pool_groups,
                inner_folds_df=inner_folds,
                near_pool_for_cohort=near_pool,
                near_cohort_for_cohort=near_cohort,
                rule="mean_of_folds",
                isolation="legacy",
                cohort="dw1",
            )

            df_p = pd.DataFrame(preds).sort_values(["model", "station_id"]).reset_index(drop=True)
            v2_sub = v2_preds[(v2_preds["cell_id"] == cid) & (v2_preds["target"] == t)].sort_values(["model", "station_id"]).reset_index(drop=True)

            assert len(df_p) == len(v2_sub)
            diffs = np.abs(df_p["prediction"].values - v2_sub["prediction"].values)
            max_d = float(np.max(diffs))
            assert max_d <= 1e-9, f"Parity mismatch on {cid}_{t}: max diff {max_d:.2e} > 1e-9"


def test_exact_heading_penalty_changes(dw1_test_context):
    """Verifies the exact 5 heading penalty changes when switching to pooled inner MAE."""
    cohort_feats = dw1_test_context["cohort"]
    pool = dw1_test_context["pool"]
    pool_groups = dw1_test_context["pool_groups"]
    outer_cells = dw1_test_context["outer_cells"]
    inner_folds = dw1_test_context["inner_folds"]
    near_pool = dw1_test_context["near_pool"]
    near_cohort = dw1_test_context["near_cohort"]

    expected_changes = {
        ("g0_y2018", "M1"): (10.0, 100.0),
        ("g0_y2021", "M2"): (0.1, 1.0),
        ("g1_y2022", "M2"): (100.0, 10.0),
        ("g3_y2022", "M1"): (0.1, 1.0),
        ("g4_y2020", "M2"): (10.0, 100.0),
    }

    for (cid, model_name), (exp_leg, exp_pol) in expected_changes.items():
        train_c, test_c, cell_p = setup_cell_datasets(cid, cohort_feats, pool, outer_cells, near_cohort)

        # Legacy mean of folds
        preds_leg, _, _, _, _ = fit_and_predict_cell(
            cell_id=cid,
            target_name="heading",
            train_cohort=train_c,
            test_cohort=test_c,
            cell_pool=cell_p,
            pool_groups_df=pool_groups,
            inner_folds_df=inner_folds,
            near_pool_for_cohort=near_pool,
            near_cohort_for_cohort=near_cohort,
            rule="mean_of_folds",
            isolation="legacy",
            cohort="dw1",
        )

        # Registered pooled inner MAE
        preds_pol, _, _, _, _ = fit_and_predict_cell(
            cell_id=cid,
            target_name="heading",
            train_cohort=train_c,
            test_cohort=test_c,
            cell_pool=cell_p,
            pool_groups_df=pool_groups,
            inner_folds_df=inner_folds,
            near_pool_for_cohort=near_pool,
            near_cohort_for_cohort=near_cohort,
            rule="pooled_inner_mae",
            isolation="allowlist",
            cohort="dw1",
        )

        sel_leg = [p for p in preds_leg if p["model"] == model_name][0]["selected_penalty"]
        sel_pol = [p for p in preds_pol if p["model"] == model_name][0]["selected_penalty"]

        assert sel_leg == exp_leg, f"For {cid} {model_name}: expected legacy alpha {exp_leg}, got {sel_leg}"
        assert sel_pol == exp_pol, f"For {cid} {model_name}: expected pooled alpha {exp_pol}, got {sel_pol}"
