"""src/ext_sens1_models.py — Sensitivity analysis with lyo_buffer flag for Job T-SENS1, Climatology, Feature Extraction, and Inner CV for Job DW2 (Stage 1).

Bound by ops/prereg_DW2.md (sha256 in ops/prereg_DW2.sha) and ops/tasks/T-DW2B.md.
No network access; no software installs; new files only.

Changes relative to DW1C (prereg_DW2 section 2):
a. Penalty selection = pooled inner MAE: sum |y - yhat| over all inner-validation rows / total rows (not mean of fold MAEs); ties -> stronger penalty (larger alpha: 100 > 10 > 1 > 0.1).
b. Strict worker isolation: test_cohort given to fitting worker contains NO outer-test target and NO equivalent date columns (date_*, *_doy, stem_elongation_doy, heading_doy, etc.).
c. Fallbacks: state pool (>= 10) -> national mean -> empty pool (infeasible).
d. Station is the unit everywhere.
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
DW2_DIR = OPS_DIR / "DW2"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
DW2_DIR.mkdir(parents=True, exist_ok=True)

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

FORBIDDEN_TARGET_AND_DATE_COLS = {
    "heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy",
    "date_heading", "date_yellow_ripeness", "date_harvest",
    "observed", "heading", "yellow_ripeness", "harvest", "stem_elongation",
}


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
    """Precomputes 25km buffer station sets between cohort and pool, and within cohort."""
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
    """Extracts the frozen 12 NDVI features from a corrected Sentinel-2 curve file."""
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

    min_d, max_d = float(obs_doys.min()), float(obs_doys.max())
    y_grid = np.full(len(grid_doys), np.nan, dtype=float)
    valid_grid_mask = (grid_doys >= min_d) & (grid_doys <= max_d)
    if valid_grid_mask.any():
        y_grid[valid_grid_mask] = np.interp(grid_doys[valid_grid_mask], obs_doys, obs_ndvi)

    def window_mean(d_start: int, d_end: int) -> float:
        w_mask = (grid_doys >= d_start) & (grid_doys <= d_end)
        w_vals = y_grid[w_mask]
        valid_vals = w_vals[~np.isnan(w_vals)]
        return float(np.mean(valid_vals)) if len(valid_vals) > 0 else np.nan

    m_61_90 = window_mean(61, 90)
    m_91_120 = window_mean(91, 120)
    m_121_150 = window_mean(121, 150)
    m_151_180 = window_mean(151, 180)
    m_181_210 = window_mean(181, 210)
    m_211_240 = window_mean(211, 240)

    valid_all = y_grid[~np.isnan(y_grid)]
    if len(valid_all) > 0:
        valid_indices = np.where(~np.isnan(y_grid))[0]
        max_idx = valid_indices[np.argmax(y_grid[valid_indices])]
        peak_doy = float(grid_doys[max_idx])
        peak_val = float(y_grid[max_idx])
        min_val = float(np.min(valid_all))
        amp_val = float(peak_val - min_val)

        d_step = 5.0
        diffs = np.diff(y_grid) / d_step
        valid_diffs = diffs[~np.isnan(diffs)]
        if len(valid_diffs) > 0:
            max_slope_pos = float(np.max(valid_diffs))
            max_slope_neg = float(np.min(valid_diffs))
        else:
            max_slope_pos = np.nan
            max_slope_neg = np.nan
    else:
        peak_doy = np.nan
        peak_val = np.nan
        min_val = np.nan
        amp_val = np.nan
        max_slope_pos = np.nan
        max_slope_neg = np.nan

    return {
        "mean_doy_61_90": m_61_90,
        "mean_doy_91_120": m_91_120,
        "mean_doy_121_150": m_121_150,
        "mean_doy_151_180": m_151_180,
        "mean_doy_181_210": m_181_210,
        "mean_doy_211_240": m_211_240,
        "peak_doy": peak_doy,
        "peak_val": peak_val,
        "min_val": min_val,
        "amp_val": amp_val,
        "max_slope_pos": max_slope_pos,
        "max_slope_neg": max_slope_neg,
    }


def extract_and_cache_cohort_features(
    cohort_df: pd.DataFrame,
    features_cache_path: pathlib.Path,
) -> pd.DataFrame:
    """Extracts 12 NDVI features for all cohort curves and caches to CSV."""
    if features_cache_path.exists():
        df_f = pd.read_csv(features_cache_path)
        if len(df_f) == len(cohort_df) and set(NDVI_FEATURE_COLS).issubset(df_f.columns):
            return df_f

    records = []
    for _, r in cohort_df.iterrows():
        st = int(r["station_id"])
        yr = int(r["year"])
        c_path = ROOT_DIR / str(r["curve_path"])
        f_dict = extract_curve_features(c_path)
        records.append({
            "station_id": st,
            "year": yr,
            **f_dict,
        })
    df_f = pd.DataFrame(records)
    df_f.to_csv(features_cache_path, index=False)
    return df_f


def get_climatology_prediction(
    permitted_pool_df: pd.DataFrame,
    state: str,
    target_col: str,
) -> Tuple[float, List[str], str]:
    """Computes M0 climatology baseline under prereg section 2 fallbacks:

    1. State mean if valid state pool >= 10 rows
    2. Otherwise national mean over all valid permitted pool rows
    3. If national pool is empty, returns NaN and mode 'empty_pool' (cell infeasible).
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


def fit_and_predict_cell(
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
    penalty_selection_rule: str = "pooled",  # "pooled" (prereg_DW2) or "mean_of_folds" (DW1C)
    strict_worker_isolation: bool = True,    # True (prereg_DW2) or False (DW1C)
    lyo_buffer: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Fits models M0, M1, M2, M4 (+ M3 for heading) on cell (g, y) for target_name.

    STRICT ISOLATION:
    - If strict_worker_isolation is True, test_cohort MUST NOT contain any date or target columns.
    - Inner training residuals are recomputed per inner fold from inner pool P_f (Amendment A2).
    - Penalty selection uses pooled inner MAE when penalty_selection_rule == "pooled".
    """
    target_col = TARGET_COLS[target_name]

    # Verify Isolation
    if strict_worker_isolation:
        for col in test_cohort.columns:
            if col in FORBIDDEN_TARGET_AND_DATE_COLS or col.startswith("date_") or (col.endswith("_doy") and col != "peak_doy"):
                raise ValueError(f"Strict worker isolation violation: test_cohort contains forbidden column '{col}'!")
    else:
        for forbidden in ["heading_doy", "yellow_ripeness_doy", "harvest_doy"]:
            if forbidden in test_cohort.columns:
                raise ValueError(f"Isolation violation: test_cohort contains target column '{forbidden}'!")

    if target_col not in train_cohort.columns:
        raise ValueError(f"train_cohort missing target column '{target_col}'!")

    fallback_count = 0
    climatology_contributors = []

    # 1. Outer Test Baselines
    test_baselines = {}
    for _, r in test_cohort.iterrows():
        st_i = int(r["station_id"])
        state_i = str(r["state"])
        val, contribs, mode = get_climatology_prediction(cell_pool, state_i, target_col)
        test_baselines[st_i] = val
        climatology_contributors.append({
            "cell_id": cell_id,
            "role": "outer_test",
            "station_id": st_i,
            "year": int(r["year"]),
            "target": target_name,
            "state": state_i,
            "climatology_mode": mode,
            "n_contributors": len(contribs),
            "contributor_ids": ";".join(contribs),
            "baseline_value": val,
        })

    # 2. Outer Train Cross-Fitted Baselines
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
        alpha_fold_sum_err: Dict[float, List[float]] = {a: [] for a in RIDGE_PENALTIES}
        alpha_fold_n_rows: Dict[float, List[int]] = {a: [] for a in RIDGE_PENALTIES}
        fold_details: List[Dict[str, Any]] = []

        for _, ifold in cell_inner_folds.iterrows():
            fid = str(ifold["inner_fold_id"])
            ftype = str(ifold["fold_type"])
            hy = int(ifold["held_out_year"])
            hg = int(ifold["held_out_group"])

            if ftype == "leave_year_out":
                if lyo_buffer:
                    ival_mask = train_cohort["year"] == hy
                    ival_st_ids = set(train_cohort[ival_mask]["station_id"])
                    buffered_pool_inner = set()
                    buffered_cohort_inner = set()
                    for s in ival_st_ids:
                        buffered_pool_inner.update(near_pool_for_cohort.get(s, set()))
                        buffered_cohort_inner.update(near_cohort_for_cohort.get(s, set()))
                    ival_pool = cell_pool[(cell_pool["year"] != hy) & (~cell_pool["station_id"].isin(buffered_pool_inner))].copy()
                    itrain_mask = (train_cohort["year"] != hy) & (~train_cohort["station_id"].isin(buffered_cohort_inner))
                else:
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

            exp_val = int(ifold["n_inner_val"])
            exp_train = int(ifold["n_inner_train"])
            if len(df_ival) != exp_val:
                raise ValueError(f"Inner fold {fid} n_val mismatch: expected {exp_val}, got {len(df_ival)}")
            if not lyo_buffer and len(df_itrain) != exp_train:
                raise ValueError(f"Inner fold {fid} n_train mismatch: expected {exp_train}, got {len(df_itrain)}")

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

            # Evaluate penalties
            for a in RIDGE_PENALTIES:
                reg = Ridge(alpha=a, random_state=42).fit(X_itrain_scaled, y_itrain_res)
                pred_res = reg.predict(X_ival_scaled)
                pred_tot = df_ival["inner_baseline"].values + pred_res
                abs_err = np.abs(pred_tot - df_ival[target_col].values)
                mae = float(np.mean(abs_err))
                sum_err = float(np.sum(abs_err))
                n_rows = len(df_ival)

                alpha_fold_maes[a].append(mae)
                alpha_fold_sum_err[a].append(sum_err)
                alpha_fold_n_rows[a].append(n_rows)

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

        # Score penalties
        if penalty_selection_rule == "pooled":
            # Pooled inner MAE: sum over inner folds of sum |y - yhat| / total number of inner-validation rows
            score_dict = {
                a: float(sum(alpha_fold_sum_err[a]) / sum(alpha_fold_n_rows[a]))
                for a in RIDGE_PENALTIES
            }
        else:
            # DW1C mean of fold MAEs
            score_dict = {a: float(np.mean(alpha_fold_maes[a])) for a in RIDGE_PENALTIES}

        # Tie-breaker: choose stronger penalty (larger alpha: 100 > 10 > 1 > 0.1) -> key: (score, -alpha)
        best_alpha = min(RIDGE_PENALTIES, key=lambda a: (score_dict[a], -a))

        for fd in fold_details:
            penalty_scores.append({
                **fd,
                "overall_score": score_dict[fd["penalty"]],
                "selected_penalty": best_alpha,
                "selection_rule": penalty_selection_rule,
            })

        return best_alpha

    # Select penalties
    alpha_m1 = select_ridge_alpha("M1", M1_COLS)
    alpha_m2 = select_ridge_alpha("M2", M2_COLS)

    # 4. Fit Final Outer Models
    def prepare_outer_data(cols: List[str]):
        X_tr = train_cohort[cols].values.astype(float)
        y_tr = train_cohort["outer_residual"].values.astype(float)
        c_means = np.nanmean(X_tr, axis=0)
        c_means = np.where(np.isnan(c_means), 0.0, c_means)

        X_tr_imp = np.where(np.isnan(X_tr), c_means, X_tr)
        scaler = StandardScaler().fit(X_tr_imp)
        X_tr_sc = scaler.transform(X_tr_imp)

        X_te = test_cohort[cols].values.astype(float)
        X_te_imp = np.where(np.isnan(X_te), c_means, X_te)
        X_te_sc = scaler.transform(X_te_imp)
        return X_tr_sc, y_tr, X_te_sc

    X1_tr, y_tr, X1_te = prepare_outer_data(M1_COLS)
    reg_m1 = Ridge(alpha=alpha_m1, random_state=42).fit(X1_tr, y_tr)
    pred_res_m1 = reg_m1.predict(X1_te)

    X2_tr, _, X2_te = prepare_outer_data(M2_COLS)
    reg_m2 = Ridge(alpha=alpha_m2, random_state=42).fit(X2_tr, y_tr)
    pred_res_m2 = reg_m2.predict(X2_te)

    gbr = GradientBoostingRegressor(
        max_depth=2,
        n_estimators=100,
        learning_rate=0.05,
        random_state=42,
    ).fit(X2_tr, y_tr)
    pred_res_m4 = gbr.predict(X2_te)

    # 5. Assemble Predictions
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
