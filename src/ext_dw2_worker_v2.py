"""src/ext_dw2_worker_v2.py — Isolated Subprocess Worker for DW2 / DW1 Model Fitting.

Bound by ops/prereg_DW2.md and ops/tasks/T-DW2C.md.
Executes in a separate Python subprocess with strict process-boundary isolation and a
filesystem access sandbox preventing access to full cohort tables or raw DWD archives.

Inputs:
  --pack <path_to_pack_json>
  --output <path_to_output_json>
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

        # Disallow opening known master tables or archives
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
                raise PermissionError(
                    f"Process isolation violation: Worker attempted to open forbidden file '{file}'"
                )

        return _REAL_OPEN(file, *args, **kwargs)

    builtins.open = _sandboxed_open


def uninstall_worker_filesystem_sandbox() -> None:
    """Restores original builtins.open."""
    builtins.open = _REAL_OPEN


def get_climatology_prediction(
    pool_df: pd.DataFrame,
    state: str,
    target_col: str,
) -> Tuple[float, List[str], str]:
    """Computes M0 climatology prediction under 3-tier fallback hierarchy."""
    if not pool_df.empty and target_col in pool_df.columns:
        state_match = pool_df[pool_df["state"] == state]
        state_valid = state_match[state_match[target_col].notna()]
        if len(state_valid) >= 10:
            c_ids = [f"{int(r['station_id'])}_{int(r['year'])}" for _, r in state_valid.iterrows()]
            return float(state_valid[target_col].mean()), c_ids, "state_pool"

        nat_valid = pool_df[pool_df[target_col].notna()]
        if len(nat_valid) >= 10:
            c_ids = [f"{int(r['station_id'])}_{int(r['year'])}" for _, r in nat_valid.iterrows()]
            return float(nat_valid[target_col].mean()), c_ids, "national_fallback"

    return float(np.nan), [], "empty_pool"


def run_worker_fitting(pack: Dict[str, Any]) -> Dict[str, Any]:
    """Executes model fitting inside worker process using pack data."""
    cell_id = pack["cell_id"]
    target_name = pack["target_name"]
    target_col = pack["target_col"]
    rule = pack["rule"]
    cohort_name = pack.get("cohort", "dw2")
    injected_failure_model = pack.get("injected_failure_model", None)

    train_cohort = pd.DataFrame(pack["train_cohort"])
    test_cohort = pd.DataFrame(pack["test_cohort"])
    inner_folds_df = pd.DataFrame(pack["inner_folds"])
    cell_pool = pd.DataFrame(pack["cell_pool"])
    pool_groups_df = pd.DataFrame(pack["pool_groups"])

    near_pool_for_cohort = {int(k): set(v) for k, v in pack["near_pool_for_cohort"].items()}
    near_cohort_for_cohort = {int(k): set(v) for k, v in pack["near_cohort_for_cohort"].items()}

    # Validate test_cohort at the process boundary
    for col in test_cohort.columns:
        if col in FORBIDDEN_COLUMNS or (col.endswith("_doy") and col not in NDVI_FEATURE_COLS) or col.startswith("date_"):
            raise ValueError(f"Process boundary violated: test_cohort contains forbidden column '{col}'")

    climatology_contributors = []
    inner_contributors = []
    fallback_count = 0

    # Outer baselines for training rows
    train_baselines = []
    for _, r in train_cohort.iterrows():
        st_i = int(r["station_id"])
        yr_i = int(r["year"])
        state_i = str(r["state"])

        near_pool_st = near_pool_for_cohort.get(st_i, set())
        p_sub = cell_pool[
            (cell_pool["year"] != yr_i)
            & (~cell_pool["station_id"].isin(near_pool_st))
            & (~((cell_pool["station_id"] == st_i) & (cell_pool["year"] == yr_i)))
        ]
        val, contribs, mode = get_climatology_prediction(p_sub, state_i, target_col)
        train_baselines.append(val)
        climatology_contributors.append({
            "cell_id": cell_id,
            "role": "outer_train",
            "station_id": st_i,
            "year": yr_i,
            "target": target_name,
            "state": state_i,
            "climatology_mode": mode,
            "n_contributors": len(contribs),
            "contributor_ids": ";".join(contribs),
            "baseline_value": val,
        })

    train_cohort = train_cohort.copy()
    train_cohort["outer_baseline"] = train_baselines
    train_cohort["outer_residual"] = train_cohort[target_col] - train_cohort["outer_baseline"]

    # Inner Cross-Validation
    cell_inner_folds = inner_folds_df[inner_folds_df["outer_cell_id"] == cell_id]
    penalty_scores = []

    def select_ridge_alpha(model_name: str, cols: List[str]) -> Tuple[float, Dict[str, Any]]:
        alpha_fold_maes: Dict[float, List[float]] = {a: [] for a in RIDGE_PENALTIES}
        alpha_fold_sum_err: Dict[float, List[float]] = {a: [] for a in RIDGE_PENALTIES}
        alpha_fold_n_rows: Dict[float, List[int]] = {a: [] for a in RIDGE_PENALTIES}

        for _, ifold in cell_inner_folds.iterrows():
            fid = str(ifold["inner_fold_id"])
            ftype = str(ifold["fold_type"])
            hy = int(ifold["held_out_year"])
            hg = int(ifold["held_out_group"])

            if ftype == "leave_year_out":
                ival_mask = train_cohort["year"] == hy
                itrain_mask = train_cohort["year"] != hy
                ival_pool = cell_pool[cell_pool["year"] != hy].copy()
            else:
                ival_mask = train_cohort["spatial_group"] == hg
                ival_st_ids = set(train_cohort[ival_mask]["station_id"])

                buffered_pool_inner = set()
                buffered_cohort_inner = set()
                for s in ival_st_ids:
                    buffered_pool_inner.update(near_pool_for_cohort.get(s, set()))
                    buffered_cohort_inner.update(near_cohort_for_cohort.get(s, set()))

                grp_pool_inner = set(pool_groups_df[pool_groups_df["spatial_group"] == hg]["station_id"])
                excl_pool_inner = grp_pool_inner.union(buffered_pool_inner)
                ival_pool = cell_pool[~cell_pool["station_id"].isin(excl_pool_inner)].copy()

                excl_cohort_inner = set(train_cohort[train_cohort["spatial_group"] == hg]["station_id"]).union(buffered_cohort_inner)
                itrain_mask = ~train_cohort["station_id"].isin(excl_cohort_inner)

            df_itrain = train_cohort[itrain_mask].copy()
            df_ival = train_cohort[ival_mask].copy()

            # Inner validation baselines
            val_baselines = []
            for _, r in df_ival.iterrows():
                val, contribs, mode = get_climatology_prediction(ival_pool, str(r["state"]), target_col)
                val_baselines.append(val)
                inner_contributors.append({
                    "cell_id": cell_id,
                    "inner_fold_id": fid,
                    "role": "inner_val",
                    "station_id": int(r["station_id"]),
                    "year": int(r["year"]),
                    "target": target_name,
                    "state": str(r["state"]),
                    "climatology_mode": mode,
                    "n_contributors": len(contribs),
                    "contributor_ids": ";".join(contribs),
                    "baseline_value": val,
                })
            df_ival["inner_baseline"] = val_baselines

            # Inner training baselines
            train_baselines_inner = []
            for _, r in df_itrain.iterrows():
                st_r = int(r["station_id"])
                yr_r = int(r["year"])
                state_r = str(r["state"])

                near_pool_st = near_pool_for_cohort.get(st_r, set())
                p_sub_inner = ival_pool[
                    (ival_pool["year"] != yr_r)
                    & (~ival_pool["station_id"].isin(near_pool_st))
                    & (~((ival_pool["station_id"] == st_r) & (ival_pool["year"] == yr_r)))
                ]
                val, contribs, mode = get_climatology_prediction(p_sub_inner, state_r, target_col)
                train_baselines_inner.append(val)
                inner_contributors.append({
                    "cell_id": cell_id,
                    "inner_fold_id": fid,
                    "role": "inner_train",
                    "station_id": st_r,
                    "year": yr_r,
                    "target": target_name,
                    "state": state_r,
                    "climatology_mode": mode,
                    "n_contributors": len(contribs),
                    "contributor_ids": ";".join(contribs),
                    "baseline_value": val,
                })

            df_itrain["inner_baseline"] = train_baselines_inner
            df_itrain["inner_residual"] = df_itrain[target_col] - df_itrain["inner_baseline"]

            # Inner feature scaling & imputation
            X_itrain = df_itrain[cols].values.astype(float)
            y_itrain_res = df_itrain["inner_residual"].values.astype(float)

            col_means = np.nanmean(X_itrain, axis=0)
            col_means = np.where(np.isnan(col_means), 0.0, col_means)

            X_itrain_imp = np.where(np.isnan(X_itrain), col_means, X_itrain)
            scaler = StandardScaler().fit(X_itrain_imp)
            X_itrain_scaled = scaler.transform(X_itrain_imp)

            X_ival = df_ival[cols].values.astype(float)
            X_ival_imp = np.where(np.isnan(X_ival), col_means, X_ival)
            X_ival_scaled = scaler.transform(X_ival_imp)

            # Fit candidate penalties
            y_ival_base = df_ival["inner_baseline"].values.astype(float)
            y_ival_obs = df_ival[target_col].values.astype(float)

            for alpha in RIDGE_PENALTIES:
                clf = Ridge(alpha=alpha, solver="auto", random_state=0)
                clf.fit(X_itrain_scaled, y_itrain_res)
                pred_res = clf.predict(X_ival_scaled)
                pred_abs = y_ival_base + pred_res

                abs_errors = np.abs(pred_abs - y_ival_obs)
                fold_mae = float(np.mean(abs_errors))
                alpha_fold_maes[alpha].append(fold_mae)
                alpha_fold_sum_err[alpha].append(float(np.sum(abs_errors)))
                alpha_fold_n_rows[alpha].append(len(abs_errors))

        # Select penalty based on registered rule
        if rule == "pooled_inner_mae":
            pooled_scores = {}
            for alpha in RIDGE_PENALTIES:
                tot_err = sum(alpha_fold_sum_err[alpha])
                tot_rows = sum(alpha_fold_n_rows[alpha])
                pooled_scores[alpha] = tot_err / tot_rows if tot_rows > 0 else float("inf")

            best_alpha = RIDGE_PENALTIES[0]
            best_score = pooled_scores[best_alpha]
            for alpha in RIDGE_PENALTIES[1:]:
                score = pooled_scores[alpha]
                if score < best_score - 1e-12:
                    best_score = score
                    best_alpha = alpha
                elif abs(score - best_score) <= 1e-12:
                    if alpha > best_alpha:
                        best_alpha = alpha

            for alpha in RIDGE_PENALTIES:
                penalty_scores.append({
                    "cell_id": cell_id,
                    "target": target_name,
                    "model": model_name,
                    "alpha": alpha,
                    "score": pooled_scores[alpha],
                    "selected": alpha == best_alpha,
                    "rule": "pooled",
                })
            return best_alpha, pooled_scores
        else:
            mean_maes = {alpha: float(np.mean(alpha_fold_maes[alpha])) for alpha in RIDGE_PENALTIES}
            best_alpha = min(mean_maes, key=lambda a: (mean_maes[a], a))
            for alpha in RIDGE_PENALTIES:
                penalty_scores.append({
                    "cell_id": cell_id,
                    "target": target_name,
                    "model": model_name,
                    "alpha": alpha,
                    "score": mean_maes[alpha],
                    "selected": alpha == best_alpha,
                    "rule": "mean_of_folds",
                })
            return best_alpha, mean_maes

    # Fit final models
    X_train_m1 = train_cohort[M1_COLS].values.astype(float)
    X_train_m2 = train_cohort[M2_COLS].values.astype(float)
    y_train_res = train_cohort["outer_residual"].values.astype(float)

    col_means_m1 = np.nanmean(X_train_m1, axis=0)
    col_means_m1 = np.where(np.isnan(col_means_m1), 0.0, col_means_m1)
    X_tr_imp_m1 = np.where(np.isnan(X_train_m1), col_means_m1, X_train_m1)
    scaler_m1 = StandardScaler().fit(X_tr_imp_m1)
    X_tr_scaled_m1 = scaler_m1.transform(X_tr_imp_m1)

    col_means_m2 = np.nanmean(X_train_m2, axis=0)
    col_means_m2 = np.where(np.isnan(col_means_m2), 0.0, col_means_m2)
    X_tr_imp_m2 = np.where(np.isnan(X_train_m2), col_means_m2, X_train_m2)
    scaler_m2 = StandardScaler().fit(X_tr_imp_m2)
    X_tr_scaled_m2 = scaler_m2.transform(X_tr_imp_m2)

    exceptions_logged: List[Dict[str, Any]] = []

    # Fit M1
    m1_failed = False
    try:
        if injected_failure_model == "M1":
            raise RuntimeError("Injected failure for M1 model fitting")
        best_alpha_m1, scores_m1 = select_ridge_alpha("M1", M1_COLS)
        model_m1 = Ridge(alpha=best_alpha_m1, solver="auto", random_state=42)
        model_m1.fit(X_tr_scaled_m1, y_train_res)
    except Exception as e:
        m1_failed = True
        best_alpha_m1 = 1.0
        scores_m1 = {}
        model_m1 = None
        exceptions_logged.append({"model": "M1", "error": str(e), "traceback": traceback.format_exc()})

    # Fit M2
    m2_failed = False
    try:
        if injected_failure_model == "M2":
            raise RuntimeError("Injected failure for M2 model fitting")
        best_alpha_m2, scores_m2 = select_ridge_alpha("M2", M2_COLS)
        model_m2 = Ridge(alpha=best_alpha_m2, solver="auto", random_state=42)
        model_m2.fit(X_tr_scaled_m2, y_train_res)
    except Exception as e:
        m2_failed = True
        best_alpha_m2 = 1.0
        scores_m2 = {}
        model_m2 = None
        exceptions_logged.append({"model": "M2", "error": str(e), "traceback": traceback.format_exc()})

    # Fit M4
    m4_failed = False
    try:
        if injected_failure_model == "M4":
            raise RuntimeError("Injected failure for M4 model fitting")
        model_m4 = GradientBoostingRegressor(
            max_depth=2,
            n_estimators=100,
            learning_rate=0.05,
            random_state=42,
        )
        model_m4.fit(X_tr_scaled_m2, y_train_res)
    except Exception as e:
        m4_failed = True
        model_m4 = None
        exceptions_logged.append({"model": "M4", "error": str(e), "traceback": traceback.format_exc()})

    # Predict on test cohort
    test_baselines = []
    for _, r in test_cohort.iterrows():
        st_t = int(r["station_id"])
        yr_t = int(r["year"])
        state_t = str(r["state"])

        near_pool_st = near_pool_for_cohort.get(st_t, set())
        p_sub_test = cell_pool[
            (cell_pool["year"] != yr_t)
            & (~cell_pool["station_id"].isin(near_pool_st))
            & (~((cell_pool["station_id"] == st_t) & (cell_pool["year"] == yr_t)))
        ]
        val, contribs, mode = get_climatology_prediction(p_sub_test, state_t, target_col)
        test_baselines.append(val)
        climatology_contributors.append({
            "cell_id": cell_id,
            "role": "outer_test",
            "station_id": st_t,
            "year": yr_t,
            "target": target_name,
            "state": state_t,
            "climatology_mode": mode,
            "n_contributors": len(contribs),
            "contributor_ids": ";".join(contribs),
            "baseline_value": val,
        })

    X_test_m1 = test_cohort[M1_COLS].values.astype(float)
    X_test_m2 = test_cohort[M2_COLS].values.astype(float)

    X_te_imp_m1 = np.where(np.isnan(X_test_m1), col_means_m1, X_test_m1)
    X_te_scaled_m1 = scaler_m1.transform(X_te_imp_m1)

    X_te_imp_m2 = np.where(np.isnan(X_test_m2), col_means_m2, X_test_m2)
    X_te_scaled_m2 = scaler_m2.transform(X_te_imp_m2)

    pred_res_m1 = model_m1.predict(X_te_scaled_m1) if not m1_failed and model_m1 is not None else np.zeros(len(test_cohort))
    pred_res_m2 = model_m2.predict(X_te_scaled_m2) if not m2_failed and model_m2 is not None else np.zeros(len(test_cohort))
    pred_res_m4 = model_m4.predict(X_te_scaled_m2) if not m4_failed and model_m4 is not None else np.zeros(len(test_cohort))

    predictions = []
    for idx, (_, r) in enumerate(test_cohort.iterrows()):
        st_id = int(r["station_id"])
        yr = int(r["year"])
        base_val = test_baselines[idx]

        m1_pred = base_val + pred_res_m1[idx]
        m2_pred = base_val + pred_res_m2[idx]
        m4_pred = base_val + pred_res_m4[idx]

        if m1_failed:
            fallback_count += 1
        if m2_failed:
            fallback_count += 1
        if m4_failed:
            fallback_count += 1

        row_preds = [
            {"station_id": st_id, "year": yr, "target": target_name, "model": "M0", "prediction": base_val, "fallback": False, "cell_id": cell_id, "baseline_value": base_val, "selected_penalty": None},
            {"station_id": st_id, "year": yr, "target": target_name, "model": "M1", "prediction": m1_pred, "fallback": m1_failed, "cell_id": cell_id, "baseline_value": base_val, "selected_penalty": best_alpha_m1},
            {"station_id": st_id, "year": yr, "target": target_name, "model": "M2", "prediction": m2_pred, "fallback": m2_failed, "cell_id": cell_id, "baseline_value": base_val, "selected_penalty": best_alpha_m2},
        ]

        if target_name == "heading":
            if injected_failure_model == "M3":
                m3_pred = base_val
                m3_fb = True
                fallback_count += 1
            else:
                peak_val = r.get("peak_doy", np.nan)
                if pd.notna(peak_val):
                    m3_pred = float(peak_val)
                    m3_fb = False
                else:
                    m3_pred = base_val
                    m3_fb = True
                    fallback_count += 1
            row_preds.append(
                {"station_id": st_id, "year": yr, "target": target_name, "model": "M3", "prediction": m3_pred, "fallback": m3_fb, "cell_id": cell_id, "baseline_value": base_val, "selected_penalty": None}
            )

        row_preds.append(
            {"station_id": st_id, "year": yr, "target": target_name, "model": "M4", "prediction": m4_pred, "fallback": m4_failed, "cell_id": cell_id, "baseline_value": base_val, "selected_penalty": None}
        )

        predictions.extend(row_preds)

    return {
        "status": "success",
        "cell_id": cell_id,
        "target_name": target_name,
        "best_alpha_m1": best_alpha_m1,
        "best_alpha_m2": best_alpha_m2,
        "scores_m1": scores_m1,
        "scores_m2": scores_m2,
        "selected_penalties": {"M1": best_alpha_m1, "M2": best_alpha_m2},
        "ridge_m1_coef": model_m1.coef_.tolist() if model_m1 is not None else [],
        "ridge_m2_coef": model_m2.coef_.tolist() if model_m2 is not None else [],
        "gb_importances": model_m4.feature_importances_.tolist() if model_m4 is not None else [],
        "predictions": predictions,
        "climatology_contributors": climatology_contributors,
        "inner_contributors": inner_contributors,
        "penalty_scores": penalty_scores,
        "fallback_count": fallback_count,
        "exceptions_logged": exceptions_logged,
    }


def main():
    parser = argparse.ArgumentParser(description="Isolated Worker for DW2 / DW1")
    parser.add_argument("--pack", type=str, required=True, help="Path to input pack JSON")
    parser.add_argument("--output", type=str, required=True, help="Path to output predictions JSON")
    args = parser.parse_args()

    pack_path = pathlib.Path(args.pack).resolve()
    out_path = pathlib.Path(args.output).resolve()

    # Install sandbox on filesystem
    install_worker_filesystem_sandbox()

    with _REAL_OPEN(pack_path, "r", encoding="utf-8") as f:
        pack_data = json.load(f)

    result = run_worker_fitting(pack_data)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with _REAL_OPEN(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
