"""src/ext_xv1_worker.py — Isolated Subprocess Worker for XV1 Cross-Verification.
Independent Gemini implementation of worker fitting under strict subprocess isolation.
"""
from __future__ import annotations

import argparse
import builtins
import json
import os
import pathlib
import sys
import traceback
from typing import Any, Dict, List, Optional, Set, Tuple

# Thread limits strictly set
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

RIDGE_PENALTIES = [0.1, 1.0, 10.0, 100.0]
TARGET_COLS = {
    "heading": "heading_doy",
    "yellow_ripeness": "yellow_ripeness_doy",
    "harvest": "harvest_doy",
}
NDVI_FEATURE_COLS = [
    "mean_doy_61_90", "mean_doy_91_120", "mean_doy_121_150",
    "mean_doy_151_180", "mean_doy_181_210", "mean_doy_211_240",
    "peak_doy", "peak_val", "min_val", "amp_val",
    "max_slope_pos", "max_slope_neg",
]
M1_COLS = ["lat", "elevation"]
M2_COLS = M1_COLS + NDVI_FEATURE_COLS

FORBIDDEN_COLUMNS = {
    "heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy",
    "date_heading", "date_yellow_ripeness", "date_harvest",
    "observed", "heading", "yellow_ripeness", "harvest", "stem_elongation",
}

# --- Process-boundary Filesystem Sandbox ---
_REAL_OPEN = builtins.open


def install_worker_filesystem_sandbox(allowlisted_paths: Optional[Set[str]] = None) -> None:
    """Installs a sandbox on builtins.open preventing worker from opening unauthorized cohort files."""

    def _sandboxed_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            p_str = str(pathlib.Path(file).resolve()).lower()
        except Exception:
            p_str = str(file).lower()

        forbidden_substrings = [
            "ext_dw2_cohort.csv",
            "ext_dw1_cohort.csv",
            "dw2_sample.csv",
            "dw2_order.csv",
            "dw2_reserve.csv",
            "ph_beschreibung",
        ]
        for fsub in forbidden_substrings:
            if fsub in p_str:
                raise PermissionError(f"Worker sandbox violation: direct access to {fsub} is forbidden.")

        return _REAL_OPEN(file, *args, **kwargs)

    builtins.open = _sandboxed_open


def uninstall_worker_filesystem_sandbox() -> None:
    builtins.open = _REAL_OPEN


def get_climatology_prediction(
    pool_subset: pd.DataFrame,
    state: str,
    target_col: str,
) -> Tuple[float, int, str]:
    sub = pool_subset[(pool_subset["state"] == state) & pool_subset[target_col].notna()]
    if len(sub) >= 10:
        return float(sub[target_col].mean()), len(sub), "state"
    all_sub = pool_subset[pool_subset[target_col].notna()]
    if len(all_sub) >= 10:
        return float(all_sub[target_col].mean()), len(all_sub), "national"
    return 150.0, 0, "fixed_fallback"


def build_feature_matrix_and_scale(
    train_df: pd.DataFrame,
    val_dfs: List[pd.DataFrame],
    feature_cols: List[str],
) -> Tuple[np.ndarray, List[np.ndarray], StandardScaler]:
    X_train = train_df[feature_cols].copy().values.astype(float)
    with np.errstate(invalid="ignore"):
        col_means = np.nanmean(X_train, axis=0)
    col_means = np.nan_to_num(col_means, nan=0.0)

    inds = np.where(np.isnan(X_train))
    X_train[inds] = np.take(col_means, inds[1])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    scaled_vals = []
    for v_df in val_dfs:
        X_val = v_df[feature_cols].copy().values.astype(float)
        v_inds = np.where(np.isnan(X_val))
        X_val[v_inds] = np.take(col_means, v_inds[1])
        scaled_vals.append(scaler.transform(X_val))

    return X_train_scaled, scaled_vals, scaler


def run_worker_fitting(pack: Dict[str, Any]) -> Dict[str, Any]:
    header = pack.get("header", {})
    cell_id = header.get("cell_id", pack.get("cell_id", "unknown"))
    target_name = header.get("target_name", pack.get("target_name", "heading"))
    target_col = TARGET_COLS[target_name]
    rule = header.get("rule", pack.get("rule", "pooled_inner_mae"))
    cohort_name = header.get("cohort", pack.get("cohort", "dw2"))

    train_cohort = pd.DataFrame(pack["train_cohort"])
    test_cohort = pd.DataFrame(pack["test_cohort"])
    cell_pool = pd.DataFrame(pack["cell_pool"])
    pool_groups_df = pd.DataFrame(pack["pool_groups"])
    inner_folds_df = pd.DataFrame(pack["inner_folds"])

    near_pool_for_cohort = {int(k): set(v) for k, v in pack.get("near_pool_for_cohort", {}).items()}
    near_cohort_for_cohort = {int(k): set(v) for k, v in pack.get("near_cohort_for_cohort", {}).items()}

    # Isolation check: Test set must NEVER have true target labels
    for fc in FORBIDDEN_COLUMNS:
        if fc in test_cohort.columns:
            raise ValueError(f"Worker isolation violation: Forbidden label column '{fc}' found in test cohort!")

    # 1. Compute Baselines
    # Test baselines
    test_baselines = []
    for _, r in test_cohort.iterrows():
        st_id = int(r["station_id"])
        yr = int(r["year"])
        state_t = str(r["state"])
        near_pool_st = near_pool_for_cohort.get(st_id, set())
        p_sub_test = cell_pool[
            (cell_pool["year"] != yr)
            & (~cell_pool["station_id"].isin(near_pool_st))
            & (~((cell_pool["station_id"] == st_id) & (cell_pool["year"] == yr)))
        ]
        val, _, _ = get_climatology_prediction(p_sub_test, state_t, target_col)
        test_baselines.append(val)
    test_baselines = np.array(test_baselines)

    # Train baselines
    train_baselines = []
    for _, r in train_cohort.iterrows():
        st_id = int(r["station_id"])
        yr = int(r["year"])
        state_t = str(r["state"])
        near_pool_st = near_pool_for_cohort.get(st_id, set())
        p_sub_train = cell_pool[
            (cell_pool["year"] != yr)
            & (~cell_pool["station_id"].isin(near_pool_st))
            & (~((cell_pool["station_id"] == st_id) & (cell_pool["year"] == yr)))
        ]
        val, _, _ = get_climatology_prediction(p_sub_train, state_t, target_col)
        train_baselines.append(val)
    train_baselines = np.array(train_baselines)

    train_residuals = train_cohort[target_col].values - train_baselines
    train_cohort["residual"] = train_residuals

    # 2. Inner-Fold Evaluation for Penalty Selection
    folds = inner_folds_df[inner_folds_df["outer_cell_id"] == cell_id]

    fold_errors_m1: Dict[float, List[np.ndarray]] = {alpha: [] for alpha in RIDGE_PENALTIES}
    fold_errors_m2: Dict[float, List[np.ndarray]] = {alpha: [] for alpha in RIDGE_PENALTIES}

    for _, fold_row in folds.iterrows():
        f_type = fold_row["fold_type"]
        held_yr = int(fold_row["held_out_year"])
        held_grp = int(fold_row["held_out_group"])

        if f_type == "leave_year_out":
            val_mask = train_cohort["year"] == held_yr
            tr_mask = train_cohort["year"] != held_yr
            inner_pool = cell_pool[cell_pool["year"] != held_yr]
        else:
            val_mask = train_cohort["spatial_group"] == held_grp
            val_st_ids = set(train_cohort[val_mask]["station_id"])
            buff_pool_st = set()
            buff_cohort_st = set()
            for st_id in val_st_ids:
                buff_pool_st.update(near_pool_for_cohort.get(int(st_id), set()))
                buff_cohort_st.update(near_cohort_for_cohort.get(int(st_id), set()))
            grp_pool_st = set(pool_groups_df[pool_groups_df["spatial_group"] == held_grp]["station_id"])
            excl_pool_st = grp_pool_st.union(buff_pool_st)
            grp_cohort_st = set(train_cohort[train_cohort["spatial_group"] == held_grp]["station_id"])
            excl_cohort_st = grp_cohort_st.union(buff_cohort_st)

            inner_pool = cell_pool[~cell_pool["station_id"].isin(excl_pool_st)]
            tr_mask = (train_cohort["spatial_group"] != held_grp) & (~train_cohort["station_id"].isin(excl_cohort_st))

        tr_sub = train_cohort[tr_mask].copy()
        val_sub = train_cohort[val_mask].copy()

        if len(val_sub) == 0 or len(tr_sub) < 5:
            continue

        val_inner_baselines = []
        for _, r in val_sub.iterrows():
            st_id = int(r["station_id"])
            yr = int(r["year"])
            state_t = str(r["state"])
            near_pool_st = near_pool_for_cohort.get(st_id, set())
            p_sub = inner_pool[
                (inner_pool["year"] != yr)
                & (~inner_pool["station_id"].isin(near_pool_st))
                & (~((inner_pool["station_id"] == st_id) & (inner_pool["year"] == yr)))
            ]
            val, _, _ = get_climatology_prediction(p_sub, state_t, target_col)
            val_inner_baselines.append(val)
        val_inner_baselines = np.array(val_inner_baselines)

        tr_inner_baselines = []
        for _, r in tr_sub.iterrows():
            st_id = int(r["station_id"])
            yr = int(r["year"])
            state_t = str(r["state"])
            near_pool_st = near_pool_for_cohort.get(st_id, set())
            p_sub = inner_pool[
                (inner_pool["year"] != yr)
                & (~inner_pool["station_id"].isin(near_pool_st))
                & (~((inner_pool["station_id"] == st_id) & (inner_pool["year"] == yr)))
            ]
            val, _, _ = get_climatology_prediction(p_sub, state_t, target_col)
            tr_inner_baselines.append(val)
        tr_inner_baselines = np.array(tr_inner_baselines)

        y_tr_res = tr_sub[target_col].values - tr_inner_baselines
        y_val_true = val_sub[target_col].values

        # M1 fits
        X_tr_m1, [X_val_m1], _ = build_feature_matrix_and_scale(tr_sub, [val_sub], M1_COLS)
        for alpha in RIDGE_PENALTIES:
            clf = Ridge(alpha=alpha, random_state=42)
            clf.fit(X_tr_m1, y_tr_res)
            pred_res = clf.predict(X_val_m1)
            pred_abs = val_inner_baselines + pred_res
            errs = np.abs(pred_abs - y_val_true)
            fold_errors_m1[alpha].append(errs)

        # M2 fits
        X_tr_m2, [X_val_m2], _ = build_feature_matrix_and_scale(tr_sub, [val_sub], M2_COLS)
        for alpha in RIDGE_PENALTIES:
            clf = Ridge(alpha=alpha, random_state=42)
            clf.fit(X_tr_m2, y_tr_res)
            pred_res = clf.predict(X_val_m2)
            pred_abs = val_inner_baselines + pred_res
            errs = np.abs(pred_abs - y_val_true)
            fold_errors_m2[alpha].append(errs)

    # 3. Select Penalties (pooled_inner_mae, tie to higher penalty)
    def _select_alpha(err_dict: Dict[float, List[np.ndarray]]) -> float:
        scores = {}
        for a in RIDGE_PENALTIES:
            all_errs = np.concatenate(err_dict[a]) if len(err_dict[a]) > 0 else np.array([np.inf])
            scores[a] = float(np.mean(all_errs))
        # Min score, tie break to stronger penalty (larger alpha)
        return min(RIDGE_PENALTIES, key=lambda a: (scores[a], -a))

    best_alpha_m1 = _select_alpha(fold_errors_m1)
    best_alpha_m2 = _select_alpha(fold_errors_m2)

    # 4. Outer Fits and Predictions
    exceptions_logged: List[Dict[str, Any]] = []
    fallback_count = 0
    predictions: List[Dict[str, Any]] = []

    # Model M0
    for idx, r in test_cohort.iterrows():
        b_val = float(test_baselines[idx])
        predictions.append({
            "station_id": int(r["station_id"]),
            "year": int(r["year"]),
            "target": target_name,
            "model": "M0",
            "prediction": b_val,
            "selected_penalty": np.nan,
            "fallback": False,
            "cell_id": cell_id,
            "baseline_value": b_val,
        })

    # Model M1
    try:
        X_tr_m1, [X_te_m1], _ = build_feature_matrix_and_scale(train_cohort, [test_cohort], M1_COLS)
        clf_m1 = Ridge(alpha=best_alpha_m1, random_state=42).fit(X_tr_m1, train_residuals)
        preds_m1 = test_baselines + clf_m1.predict(X_te_m1)
        for idx, r in test_cohort.iterrows():
            predictions.append({
                "station_id": int(r["station_id"]),
                "year": int(r["year"]),
                "target": target_name,
                "model": "M1",
                "prediction": float(preds_m1[idx]),
                "selected_penalty": float(best_alpha_m1),
                "fallback": False,
                "cell_id": cell_id,
                "baseline_value": float(test_baselines[idx]),
            })
    except Exception as exc:
        fallback_count += len(test_cohort)
        exceptions_logged.append({"model": "M1", "error": str(exc), "traceback": traceback.format_exc()})
        for idx, r in test_cohort.iterrows():
            predictions.append({
                "station_id": int(r["station_id"]),
                "year": int(r["year"]),
                "target": target_name,
                "model": "M1",
                "prediction": float(test_baselines[idx]),
                "selected_penalty": float(best_alpha_m1),
                "fallback": True,
                "cell_id": cell_id,
                "baseline_value": float(test_baselines[idx]),
            })

    # Model M2
    try:
        X_tr_m2, [X_te_m2], _ = build_feature_matrix_and_scale(train_cohort, [test_cohort], M2_COLS)
        clf_m2 = Ridge(alpha=best_alpha_m2, random_state=42).fit(X_tr_m2, train_residuals)
        preds_m2 = test_baselines + clf_m2.predict(X_te_m2)
        for idx, r in test_cohort.iterrows():
            predictions.append({
                "station_id": int(r["station_id"]),
                "year": int(r["year"]),
                "target": target_name,
                "model": "M2",
                "prediction": float(preds_m2[idx]),
                "selected_penalty": float(best_alpha_m2),
                "fallback": False,
                "cell_id": cell_id,
                "baseline_value": float(test_baselines[idx]),
            })
    except Exception as exc:
        fallback_count += len(test_cohort)
        exceptions_logged.append({"model": "M2", "error": str(exc), "traceback": traceback.format_exc()})
        for idx, r in test_cohort.iterrows():
            predictions.append({
                "station_id": int(r["station_id"]),
                "year": int(r["year"]),
                "target": target_name,
                "model": "M2",
                "prediction": float(test_baselines[idx]),
                "selected_penalty": float(best_alpha_m2),
                "fallback": True,
                "cell_id": cell_id,
                "baseline_value": float(test_baselines[idx]),
            })

    return {
        "status": "OK",
        "cell_id": cell_id,
        "target_name": target_name,
        "best_alpha_m1": best_alpha_m1,
        "best_alpha_m2": best_alpha_m2,
        "predictions": predictions,
        "exceptions_logged": exceptions_logged,
        "fallback_count": fallback_count,
    }


def main():
    parser = argparse.ArgumentParser(description="Subprocess worker for XV1")
    parser.add_argument("--pack", type=str, required=True, help="Path to input pack json")
    parser.add_argument("--output", type=str, required=True, help="Path to output result json")
    args = parser.parse_args()

    pack_path = pathlib.Path(args.pack).resolve()
    out_path = pathlib.Path(args.output).resolve()

    install_worker_filesystem_sandbox()

    try:
        with _REAL_OPEN(pack_path, "r", encoding="utf-8") as f:
            pack_data = json.load(f)

        res = run_worker_fitting(pack_data)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(".tmp")
        with _REAL_OPEN(tmp_out, "w", encoding="utf-8") as f:
            json.dump(res, f)
        os.replace(tmp_out, out_path)

    finally:
        uninstall_worker_filesystem_sandbox()


if __name__ == "__main__":
    main()
