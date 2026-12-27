"""src/ext_dw1_models_v2.py — Corrected Feature Extraction, Climatology, M0-M4 Models, and Inner CV for Job DW1C.

Bound by ops/prereg_DW1.md (sha256 in ops/prereg_DW1.sha), ops/DW1/amendment_A2_inner_leakage.md, and ops/tasks/T-DW1C.md.
No network access; no software installs; new files only with _v2 suffix.

Core correction (Amendment A2):
Inner training residuals are recomputed per inner fold from inner pool P_f,
completely excluding observations of the inner held-out year / held-out group and 25 km buffer.
Outer test targets are strictly stripped before reaching fitting workers.
"""
from __future__ import annotations

import os
import sys

# Thread limits set before numerical library imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import hashlib
import json
import pathlib
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csgraph
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
DW1_V2_DIR = OPS_DIR / "DW1" / "v2"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
DW1_V2_DIR.mkdir(parents=True, exist_ok=True)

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


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in kilometers using the Haversine formula."""
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return float(R * c)


def compute_haversine_matrix(df: pd.DataFrame) -> np.ndarray:
    """Computes full NxN Haversine distance matrix in km."""
    lats = np.radians(df["lat"].values)
    lons = np.radians(df["lon"].values)
    dp = lats[:, None] - lats[None, :]
    dl = lons[:, None] - lons[None, :]
    a = np.sin(dp / 2.0) ** 2 + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dl / 2.0) ** 2
    return 6371.0 * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def precompute_distance_lookups(
    cohort_df: pd.DataFrame,
    pool_groups_df: pd.DataFrame,
) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]], Dict[int, Dict[str, float]], Dict[int, Dict[str, float]]]:
    """Precomputes 25km buffer station sets between cohort and pool, and within cohort.

    Returns:
    - near_pool_for_cohort: mapping cohort station_id -> set of pool station_ids within 25km
    - near_cohort_for_cohort: mapping cohort station_id -> set of cohort station_ids within 25km
    - cohort_coords: mapping cohort station_id -> {'lat': float, 'lon': float}
    - pool_coords: mapping pool station_id -> {'lat': float, 'lon': float}
    """
    cohort_st = cohort_df.drop_duplicates("station_id")
    c_ids = cohort_st["station_id"].values.astype(int)
    c_lats = cohort_st["lat"].values.astype(float)
    c_lons = cohort_st["lon"].values.astype(float)

    pool_st = pool_groups_df.drop_duplicates("station_id")
    p_ids = pool_st["station_id"].values.astype(int)
    p_lats = pool_st["lat"].values.astype(float)
    p_lons = pool_st["lon"].values.astype(float)

    cohort_coords = {int(c_ids[i]): {"lat": float(c_lats[i]), "lon": float(c_lons[i])} for i in range(len(c_ids))}
    pool_coords = {int(p_ids[i]): {"lat": float(p_lats[i]), "lon": float(p_lons[i])} for i in range(len(p_ids))}

    # Cohort to pool distances
    c_lats_r, c_lons_r = np.radians(c_lats)[:, None], np.radians(c_lons)[:, None]
    p_lats_r, p_lons_r = np.radians(p_lats)[None, :], np.radians(p_lons)[None, :]
    dp = p_lats_r - c_lats_r
    dl = p_lons_r - c_lons_r
    a = np.sin(dp / 2.0) ** 2 + np.cos(c_lats_r) * np.cos(p_lats_r) * np.sin(dl / 2.0) ** 2
    d_cp = 6371.0 * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    within_25_cp = d_cp <= 25.0

    near_pool_for_cohort = {int(c_ids[i]): set(p_ids[within_25_cp[i]]) for i in range(len(c_ids))}

    # Cohort to cohort distances
    c_lats_2b, c_lons_2b = np.radians(c_lats)[None, :], np.radians(c_lons)[None, :]
    dp_cc = c_lats_2b - c_lats_r
    dl_cc = c_lons_2b - c_lons_r
    a_cc = np.sin(dp_cc / 2.0) ** 2 + np.cos(c_lats_r) * np.cos(c_lats_2b) * np.sin(dl_cc / 2.0) ** 2
    d_cc = 6371.0 * 2.0 * np.arctan2(np.sqrt(a_cc), np.sqrt(1.0 - a_cc))
    within_25_cc = d_cc <= 25.0

    near_cohort_for_cohort = {int(c_ids[i]): set(c_ids[within_25_cc[i]]) for i in range(len(c_ids))}

    return near_pool_for_cohort, near_cohort_for_cohort, cohort_coords, pool_coords


def compute_training_connected_components(train_cohort_df: pd.DataFrame) -> int:
    """Computes number of single-linkage 25km connected components over unique stations in a training set."""
    st_df = train_cohort_df.drop_duplicates("station_id")
    n = len(st_df)
    if n == 0:
        return 0
    dist_mat = compute_haversine_matrix(st_df)
    adj = (dist_mat <= 25.0).astype(int)
    np.fill_diagonal(adj, 0)
    n_components, _ = csgraph.connected_components(adj, directed=False)
    return int(n_components)


def extract_curve_features(csv_path: pathlib.Path | str) -> Dict[str, float]:
    """Extracts the frozen 12 NDVI features from a corrected Sentinel-2 curve file (e2_v3)."""
    df = pd.read_csv(csv_path)
    clean = df[df["ndvi"].notna()].copy()
    clean = clean[clean["doy"] <= 240]

    grid_doys = np.arange(61, 241, 5)

    if len(clean) == 0:
        return {
            "mean_doy_61_90": np.nan,
            "mean_doy_91_120": np.nan,
            "mean_doy_121_150": np.nan,
            "mean_doy_151_180": np.nan,
            "mean_doy_181_210": np.nan,
            "mean_doy_211_240": np.nan,
            "peak_doy": np.nan,
            "peak_val": np.nan,
            "min_val": np.nan,
            "amp_val": np.nan,
            "max_slope_pos": np.nan,
            "max_slope_neg": np.nan,
        }

    clean_agg = clean.groupby("doy")["ndvi"].mean().reset_index()
    obs_doys = clean_agg["doy"].values.astype(float)
    obs_ndvi = clean_agg["ndvi"].values.astype(float)

    min_doy, max_doy = float(obs_doys.min()), float(obs_doys.max())

    y = np.full(len(grid_doys), np.nan, dtype=float)
    valid_grid_mask = (grid_doys >= min_doy) & (grid_doys <= max_doy)

    if valid_grid_mask.any():
        y[valid_grid_mask] = np.interp(grid_doys[valid_grid_mask], obs_doys, obs_ndvi)

    def safe_nanmean(arr: np.ndarray) -> float:
        v = arr[~np.isnan(arr)]
        return float(np.mean(v)) if len(v) > 0 else np.nan

    w1 = safe_nanmean(y[0:6])
    w2 = safe_nanmean(y[6:12])
    w3 = safe_nanmean(y[12:18])
    w4 = safe_nanmean(y[18:24])
    w5 = safe_nanmean(y[24:30])
    w6 = safe_nanmean(y[30:36])

    if np.all(np.isnan(y)):
        peak_val = np.nan
        peak_doy = np.nan
        min_val = np.nan
        amp_val = np.nan
    else:
        peak_val = float(np.nanmax(y))
        peak_idx = int(np.nanargmax(y))
        peak_doy = float(grid_doys[peak_idx])
        min_val = float(np.nanmin(y))
        amp_val = float(peak_val - min_val)

    slopes = np.diff(y) / 5.0
    valid_slopes = slopes[~np.isnan(slopes)]

    if len(valid_slopes) == 0:
        max_slope_pos = np.nan
        max_slope_neg = np.nan
    else:
        pos_slopes = valid_slopes[valid_slopes > 0]
        neg_slopes = valid_slopes[valid_slopes < 0]
        max_slope_pos = float(np.max(pos_slopes)) if len(pos_slopes) > 0 else np.nan
        max_slope_neg = float(np.min(neg_slopes)) if len(neg_slopes) > 0 else np.nan

    return {
        "mean_doy_61_90": w1,
        "mean_doy_91_120": w2,
        "mean_doy_121_150": w3,
        "mean_doy_151_180": w4,
        "mean_doy_181_210": w5,
        "mean_doy_211_240": w6,
        "peak_doy": peak_doy,
        "peak_val": peak_val,
        "min_val": min_val,
        "amp_val": amp_val,
        "max_slope_pos": max_slope_pos,
        "max_slope_neg": max_slope_neg,
    }


def get_climatology_prediction(
    permitted_pool_df: pd.DataFrame,
    state: str,
    target_col: str,
) -> Tuple[float, List[str], str]:
    """Computes M0 climatology:

    - State mean of permitted pool rows if >= 10 observations
    - Otherwise national fallback over all permitted pool rows
    - Returns (predicted_value, contributor_observation_ids, mode: 'state' | 'national_fallback')
    """
    p_state = permitted_pool_df[permitted_pool_df["state"] == state]
    valid_state = p_state[p_state[target_col].notna()]

    if len(valid_state) >= 10:
        val = float(valid_state[target_col].mean())
        contribs = [f"{st}_{yr}" for st, yr in zip(valid_state["station_id"], valid_state["year"])]
        mode = "state"
    else:
        valid_nat = permitted_pool_df[permitted_pool_df[target_col].notna()]
        if len(valid_nat) == 0:
            val = np.nan
            contribs = []
            mode = "empty_pool"
        else:
            val = float(valid_nat[target_col].mean())
            contribs = [f"{st}_{yr}" for st, yr in zip(valid_nat["station_id"], valid_nat["year"])]
            mode = "national_fallback"

    return val, contribs, mode


def fit_and_predict_cell_v2(
    cell_id: str,
    target_name: str,
    train_cohort: pd.DataFrame,
    test_cohort: pd.DataFrame,
    cell_pool: pd.DataFrame,
    pool_groups_df: pd.DataFrame,
    inner_folds_df: pd.DataFrame,
    near_pool_for_cohort: Dict[int, Set[int]],
    near_cohort_for_cohort: Dict[int, Set[int]],
    cohort_coords: Dict[int, Dict[str, float]],
    injected_failure_model: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Fits models M0, M1, M2, M4 (+ M3 for heading) on cell (g, y) for target_name.

    STRICT ISOLATION:
    - test_cohort MUST NOT contain any ground truth target columns ('heading_doy', 'yellow_ripeness_doy', 'harvest_doy').
    - inner training residuals are recomputed per inner fold from inner pool P_f (Amendment A2).

    Returns:
    - predictions: list of prediction dicts (WITHOUT observed column; joined post-sealing by evaluator)
    - climatology_contributors: outer baseline contributor records
    - inner_contributors: inner baseline contributor records
    - penalty_scores: per-cell, per-target, per-model, per-penalty scores across inner folds
    - fallback_count: number of fallback substitutions to M0 performed
    """
    target_col = TARGET_COLS[target_name]

    # Verify Strict Isolation: test_cohort must not contain any target columns
    for forbidden in ["heading_doy", "yellow_ripeness_doy", "harvest_doy"]:
        if forbidden in test_cohort.columns:
            raise ValueError(f"Isolation violation: test_cohort contains target column '{forbidden}'!")

    # Verify train_cohort contains target_col
    if target_col not in train_cohort.columns:
        raise ValueError(f"train_cohort missing target column '{target_col}'!")

    fallback_count = 0

    # 1. Compute Outer Test Baselines (M0) from cell_pool
    climatology_contributors = []
    test_baselines = {}

    for _, r in test_cohort.iterrows():
        st_id = int(r["station_id"])
        yr = int(r["year"])
        state = str(r["state"])
        val, contribs, mode = get_climatology_prediction(cell_pool, state, target_col)
        test_baselines[st_id] = val
        climatology_contributors.append({
            "cell_id": cell_id,
            "role": "outer_test",
            "station_id": st_id,
            "year": yr,
            "target": target_name,
            "state": state,
            "climatology_mode": mode,
            "n_contributors": len(contribs),
            "contributor_ids": ";".join(contribs),
            "baseline_value": val,
        })

    # 2. Compute Cross-Fitted Outer Training Baselines from cell_pool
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

    # 3. Inner Cross-Validation with Amendment A2 Corrected Residuals
    cell_inner_folds = inner_folds_df[inner_folds_df["outer_cell_id"] == cell_id]
    inner_contributors = []
    penalty_scores = []

    def select_ridge_alpha(model_name: str, cols: List[str]) -> float:
        alpha_fold_maes: Dict[float, List[float]] = {a: [] for a in RIDGE_PENALTIES}
        fold_details: List[Dict[str, Any]] = []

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

                # Exclude validation group stations and 25km buffer around them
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

            # Verify count equality against registered inner-fold table
            exp_val = int(ifold["n_inner_val"])
            exp_train = int(ifold["n_inner_train"])
            if len(df_ival) != exp_val:
                raise ValueError(f"Inner fold {fid} n_val mismatch: expected {exp_val}, got {len(df_ival)}")
            if len(df_itrain) != exp_train:
                raise ValueError(f"Inner fold {fid} n_train mismatch: expected {exp_train}, got {len(df_itrain)}")

            # A. Compute inner validation baselines from ival_pool
            val_baselines = []
            for _, r in df_ival.iterrows():
                val, contribs, mode = get_climatology_prediction(ival_pool, str(r["state"]), target_col)
                val_baselines.append(val)
                # Record inner validation contributor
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

            # B. Compute cross-fitted inner training baselines from ival_pool (Amendment A2)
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

            # C. Preprocessing strictly on inner training set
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

            # D. Evaluate penalties
            for a in RIDGE_PENALTIES:
                reg = Ridge(alpha=a, random_state=42).fit(X_itrain_scaled, y_itrain_res)
                pred_res = reg.predict(X_ival_scaled)
                pred_tot = df_ival["inner_baseline"].values + pred_res
                mae = float(np.mean(np.abs(pred_tot - df_ival[target_col].values)))
                alpha_fold_maes[a].append(mae)

                fold_details.append({
                    "cell_id": cell_id,
                    "target": target_name,
                    "model": model_name,
                    "penalty": a,
                    "fold_id": fid,
                    "fold_type": ftype,
                    "n_inner_val": exp_val,
                    "val_mae": mae,
                })

        # Calculate pooled mean MAE across folds
        mean_maes = {a: float(np.mean(alpha_fold_maes[a])) for a in RIDGE_PENALTIES}

        # Select best alpha: min mean MAE, ties to stronger penalty (larger alpha)
        # Sort in descending order so ties pick the larger alpha first
        sorted_alphas = sorted(RIDGE_PENALTIES, reverse=True)
        best_alpha = min(sorted_alphas, key=lambda a: mean_maes[a])

        # Record all fold details and pooled scores
        for fd in fold_details:
            a = fd["penalty"]
            fd["mean_mae"] = mean_maes[a]
            fd["selected"] = bool(a == best_alpha)
            penalty_scores.append(fd)

        return best_alpha

    alpha_m1 = select_ridge_alpha("M1", M1_COLS)
    alpha_m2 = select_ridge_alpha("M2", M2_COLS)

    # 4. Fit Final Models on Outer Training Cohort
    def prepare_train_test_data(cols: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_train_raw = train_cohort[cols].values.astype(float)
        y_train_res = train_cohort["outer_residual"].values.astype(float)
        X_test_raw = test_cohort[cols].values.astype(float)

        col_means = np.nanmean(X_train_raw, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)

        X_train_imp = np.where(np.isnan(X_train_raw), col_means, X_train_raw)
        scaler = StandardScaler().fit(X_train_imp)
        X_train_scaled = scaler.transform(X_train_imp)

        X_test_imp = np.where(np.isnan(X_test_raw), col_means, X_test_raw)
        X_test_scaled = scaler.transform(X_test_imp)

        return X_train_scaled, y_train_res, X_test_scaled

    # M1
    X1_tr, y_tr, X1_te = prepare_train_test_data(M1_COLS)
    reg_m1 = Ridge(alpha=alpha_m1, random_state=42).fit(X1_tr, y_tr)
    pred_res_m1 = reg_m1.predict(X1_te)

    # M2
    X2_tr, _, X2_te = prepare_train_test_data(M2_COLS)
    reg_m2 = Ridge(alpha=alpha_m2, random_state=42).fit(X2_tr, y_tr)
    pred_res_m2 = reg_m2.predict(X2_te)

    # M4
    gbr = GradientBoostingRegressor(
        max_depth=2,
        n_estimators=100,
        learning_rate=0.05,
        random_state=42,
    ).fit(X2_tr, y_tr)
    pred_res_m4 = gbr.predict(X2_te)

    # 5. Assemble Outer Test Predictions (Strictly NO observed target columns)
    predictions = []
    grid_doys = np.arange(61, 241, 5)
    win_90_230_mask = (grid_doys >= 90) & (grid_doys <= 230)
    win_90_230_doys = grid_doys[win_90_230_mask]

    for idx, r in test_cohort.reset_index(drop=True).iterrows():
        st_id = int(r["station_id"])
        yr = int(r["year"])
        base_val = test_baselines[st_id]

        # M0 Climatology
        predictions.append({
            "cell_id": cell_id,
            "station_id": st_id,
            "year": yr,
            "target": target_name,
            "model": "M0",
            "prediction": base_val,
            "baseline_value": base_val,
            "selected_penalty": np.nan,
            "fallback_used": False,
        })

        # M1 Lat + Elevation Ridge
        if injected_failure_model == "M1":
            p_m1 = base_val
            fb_m1 = True
            fallback_count += 1
        else:
            val_m1 = float(pred_res_m1[idx])
            if np.isnan(val_m1):
                p_m1 = base_val
                fb_m1 = True
                fallback_count += 1
            else:
                p_m1 = base_val + val_m1
                fb_m1 = False

        predictions.append({
            "cell_id": cell_id,
            "station_id": st_id,
            "year": yr,
            "target": target_name,
            "model": "M1",
            "prediction": p_m1,
            "baseline_value": base_val,
            "selected_penalty": alpha_m1,
            "fallback_used": fb_m1,
        })

        # M2 Lat + Elevation + 12 NDVI Features Ridge
        if injected_failure_model == "M2":
            p_m2 = base_val
            fb_m2 = True
            fallback_count += 1
        else:
            val_m2 = float(pred_res_m2[idx])
            if np.isnan(val_m2):
                p_m2 = base_val
                fb_m2 = True
                fallback_count += 1
            else:
                p_m2 = base_val + val_m2
                fb_m2 = False

        predictions.append({
            "cell_id": cell_id,
            "station_id": st_id,
            "year": yr,
            "target": target_name,
            "model": "M2",
            "prediction": p_m2,
            "baseline_value": base_val,
            "selected_penalty": alpha_m2,
            "fallback_used": fb_m2,
        })

        # M3 NDVI Peak Heuristic: HEADING ONLY
        if target_name == "heading":
            if injected_failure_model == "M3":
                p_m3 = base_val
                fb_m3 = True
                fallback_count += 1
            else:
                c_path = ROOT_DIR / str(r["curve_path"])
                cdf = pd.read_csv(c_path)
                clean = cdf[cdf["ndvi"].notna()]
                clean = clean[clean["doy"] <= 240]
                if len(clean) > 0:
                    clean_agg = clean.groupby("doy")["ndvi"].mean().reset_index()
                    obs_d = clean_agg["doy"].values.astype(float)
                    obs_n = clean_agg["ndvi"].values.astype(float)
                    min_d, max_d = float(obs_d.min()), float(obs_d.max())

                    y_win = np.full(len(win_90_230_doys), np.nan, dtype=float)
                    v_mask = (win_90_230_doys >= min_d) & (win_90_230_doys <= max_d)
                    if v_mask.any():
                        y_win[v_mask] = np.interp(win_90_230_doys[v_mask], obs_d, obs_n)

                    if not np.all(np.isnan(y_win)):
                        p_m3 = float(win_90_230_doys[np.nanargmax(y_win)])
                        fb_m3 = False
                    else:
                        p_m3 = base_val
                        fb_m3 = True
                        fallback_count += 1
                else:
                    p_m3 = base_val
                    fb_m3 = True
                    fallback_count += 1

            predictions.append({
                "cell_id": cell_id,
                "station_id": st_id,
                "year": yr,
                "target": target_name,
                "model": "M3",
                "prediction": p_m3,
                "baseline_value": base_val,
                "selected_penalty": np.nan,
                "fallback_used": fb_m3,
            })

        # M4 GradientBoostingRegressor on M2 Features
        if injected_failure_model == "M4":
            p_m4 = base_val
            fb_m4 = True
            fallback_count += 1
        else:
            val_m4 = float(pred_res_m4[idx])
            if np.isnan(val_m4):
                p_m4 = base_val
                fb_m4 = True
                fallback_count += 1
            else:
                p_m4 = base_val + val_m4
                fb_m4 = False

        predictions.append({
            "cell_id": cell_id,
            "station_id": st_id,
            "year": yr,
            "target": target_name,
            "model": "M4",
            "prediction": p_m4,
            "baseline_value": base_val,
            "selected_penalty": np.nan,
            "fallback_used": fb_m4,
        })

    return predictions, climatology_contributors, inner_contributors, penalty_scores, fallback_count
