"""src/ext_dw1_models.py — Feature extraction, Climatology, M0-M4 models, and Inner CV for Job DW1B.

Bound by ops/prereg_DW1.md (sha256 in ops/prereg_DW1.sha) and ops/tasks/T-DW1B.md.
No network access; no software installs; new files only.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
import pyproj
from scipy.sparse import csgraph
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
S2_E2_V3_DIR = ROOT_DIR / "data" / "external" / "s2" / "e2_v3"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
(OPS_DIR / "DW1").mkdir(parents=True, exist_ok=True)

RIDGE_PENALTIES = [0.1, 1.0, 10.0, 100.0]
TARGET_COLS = {
    "heading": "heading_doy",
    "yellow_ripeness": "yellow_ripeness_doy",
    "harvest": "harvest_doy",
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
    lats = df["lat"].values
    lons = df["lon"].values
    n = len(df)
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_km(lats[i], lons[i], lats[j], lons[j])
            mat[i, j] = d
            mat[j, i] = d
    return mat


# ==============================================================================
# Amendment A1: Spatial Group Refit, Pool Assignment, Clusters, Cells V2
# ==============================================================================


def run_amendment_a1_prep() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generates Amendment A1 tables:

    1. ext_DW1_pool_groups.csv (all 679 pool stations mapped to nearest frozen KMeans centre)
    2. ext_DW1_clusters.csv (single-linkage 25km connected components over 174 cohort stations)
    3. ext_DW1_outer_cells_v2.csv (per-cell permitted pool lists under Amendment A1)
    """
    f_cohort = TABLES_DIR / "ext_DW1_cohort.csv"
    f_groups = TABLES_DIR / "ext_DW1_groups.csv"
    f_pool = TABLES_DIR / "ext_DW1_background_pool.csv"
    f_old_cells = TABLES_DIR / "ext_DW1_outer_cells.csv"

    cohort = pd.read_csv(f_cohort)
    groups = pd.read_csv(f_groups)
    pool = pd.read_csv(f_pool)
    old_cells = pd.read_csv(f_old_cells)

    # 1. Refit KMeans on cohort stations (EPSG:3035) and verify reproduction
    st_meta = (
        cohort.groupby("station_id")
        .agg({
            "station_name": "first",
            "state": "first",
            "lat": "first",
            "lon": "first",
            "elevation": "first",
            "year": "count",
        })
        .rename(columns={"year": "n_cohort_years"})
        .reset_index()
    )

    trans = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = trans.transform(st_meta["lon"].values, st_meta["lat"].values)
    st_meta["x_laea"] = x
    st_meta["y_laea"] = y

    km = KMeans(n_clusters=5, random_state=42, n_init=20)
    st_meta["spatial_group_refit"] = km.fit_predict(st_meta[["x_laea", "y_laea"]])

    # Verify exact match against ext_DW1_groups.csv
    merged = pd.merge(st_meta, groups[["station_id", "spatial_group"]], on="station_id")
    mismatches = int((merged["spatial_group_refit"] != merged["spatial_group"]).sum())
    if mismatches != 0:
        raise ValueError(f"Refit KMeans produced {mismatches} mismatches vs ext_DW1_groups.csv!")

    centers = km.cluster_centers_

    # 2. Assign EVERY pool station to nearest frozen centre -> ext_DW1_pool_groups.csv
    pool_st = (
        pool.groupby("station_id")
        .agg({
            "station_name": "first",
            "state": "first",
            "lat": "first",
            "lon": "first",
            "elevation": "first",
            "is_pilot": "first",
            "in_cohort": "first",
        })
        .reset_index()
    )
    px, py = trans.transform(pool_st["lon"].values, pool_st["lat"].values)
    pool_st["x_laea"] = px
    pool_st["y_laea"] = py

    dists = cdist(pool_st[["x_laea", "y_laea"]].values, centers)
    pool_st["spatial_group"] = np.argmin(dists, axis=1)

    f_pool_groups = TABLES_DIR / "ext_DW1_pool_groups.csv"
    pool_st.to_csv(f_pool_groups, index=False)

    # 3. Build ext_DW1_clusters.csv = single-linkage 25km connected components over cohort stations
    n_cohort_st = len(groups)
    dist_mat = compute_haversine_matrix(groups)
    adj = (dist_mat <= 25.0).astype(int)
    np.fill_diagonal(adj, 0)

    n_components, cluster_labels = csgraph.connected_components(adj, directed=False)
    if n_components < 20:
        raise ValueError(f"Number of single-linkage 25km clusters {n_components} < 20!")

    df_clusters = groups[["station_id", "station_name", "state", "lat", "lon", "elevation", "spatial_group"]].copy()
    df_clusters["cluster_id"] = cluster_labels
    f_clusters = TABLES_DIR / "ext_DW1_clusters.csv"
    df_clusters.to_csv(f_clusters, index=False)

    # 4. Rebuild ext_DW1_outer_cells_v2.csv
    pool_coords = pool_st.set_index("station_id")[["lat", "lon"]].to_dict(orient="index")
    pool_st_grp = dict(zip(pool_st["station_id"], pool_st["spatial_group"]))
    pool_with_grp = pool.copy()
    pool_with_grp["spatial_group"] = pool_with_grp["station_id"].map(pool_st_grp)

    cohort_coords = groups.set_index("station_id")[["lat", "lon"]].to_dict(orient="index")

    v2_rows = []
    for _, r in old_cells.iterrows():
        cell_id = str(r["cell_id"])
        g = int(r["spatial_group"])
        yr = int(r["year"])

        test_st_ids = set(map(int, str(r["test_station_ids"]).split(";")))
        test_coords = [(cohort_coords[st]["lat"], cohort_coords[st]["lon"]) for st in test_st_ids]

        # 25 km buffer around test cohort stations applied to all pool stations
        buffered_pool_st = set()
        for pst_id, pcoord in pool_coords.items():
            plat, plon = pcoord["lat"], pcoord["lon"]
            for tlat, tlon in test_coords:
                if haversine_km(tlat, tlon, plat, plon) <= 25.0:
                    buffered_pool_st.add(pst_id)
                    break

        group_pool_st = set(pool_st[pool_st["spatial_group"] == g]["station_id"])
        excluded_pool_st = group_pool_st.union(buffered_pool_st)

        pool_mask = (
            (pool_with_grp["year"] != yr)
            & (~pool_with_grp["station_id"].isin(excluded_pool_st))
            & (~pool_with_grp["is_pilot"])
        )
        df_pool_permitted = pool_with_grp[pool_mask]
        n_pool_permitted = len(df_pool_permitted)
        n_pool_stations = df_pool_permitted["station_id"].nunique()
        permitted_st_ids = ";".join(map(str, sorted(df_pool_permitted["station_id"].unique())))

        v2_rows.append({
            "cell_id": cell_id,
            "spatial_group": g,
            "year": yr,
            "n_test_cohort": r["n_test_cohort"],
            "n_test_stations": r["n_test_stations"],
            "test_station_ids": r["test_station_ids"],
            "n_group_stations_excluded": r["n_group_stations_excluded"],
            "n_buffered_stations_25km": r["n_buffered_stations_25km"],
            "n_total_excluded_cohort_stations": r["n_total_excluded_cohort_stations"],
            "n_train_cohort": r["n_train_cohort"],
            "n_train_spatial_units": r["n_train_spatial_units"],
            "n_permitted_background_pool": n_pool_permitted,
            "n_permitted_pool_stations": n_pool_stations,
            "permitted_pool_station_ids": permitted_st_ids,
            "feasible": r["feasible"],
        })

    df_cells_v2 = pd.DataFrame(v2_rows)
    f_cells_v2 = TABLES_DIR / "ext_DW1_outer_cells_v2.csv"
    df_cells_v2.to_csv(f_cells_v2, index=False)

    return pool_st, df_clusters, df_cells_v2


# ==============================================================================
# Feature Extraction: 5-Day Grid NDVI Vector (DOY 61-240)
# ==============================================================================


def extract_curve_features(curve_input: Union[pd.DataFrame, str, pathlib.Path]) -> Dict[str, float]:
    """Computes the frozen NDVI feature vector of prereg section 3:

    - Grid steps: 5-day regular grid within DOY 61-240 (DOY 61, 66, ..., 236; 36 steps)
    - Clean observations filtered to DOY <= 240 (never use observations after DOY 240)
    - Grid values outside observed range [min(doy), max(doy)] are NaN (undefined)
    - Six window means: DOY 61-90, 91-120, 121-150, 151-180, 181-210, 211-240
    - Day and value of maximum within DOY 61-240
    - Minimum and amplitude within DOY 61-240
    - Maximum positive and maximum negative adjacent-step slopes per day within DOY 61-240
    - Target dates are NEVER used.
    """
    if isinstance(curve_input, (str, pathlib.Path)):
        cdf = pd.read_csv(curve_input)
    else:
        cdf = curve_input.copy()

    clean = cdf[cdf["ndvi"].notna()].copy()
    # Enforce: Never use observations after DOY 240
    clean = clean[clean["doy"] <= 240]

    grid_doys = np.arange(61, 241, 5)  # 36 points: 61, 66, ..., 236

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

    # Aggregate if multiple clean scenes on the same DOY
    clean_agg = clean.groupby("doy")["ndvi"].mean().reset_index()
    obs_doys = clean_agg["doy"].values
    obs_ndvi = clean_agg["ndvi"].values

    min_obs_doy = float(obs_doys.min())
    max_obs_doy = float(obs_doys.max())

    y = np.full(len(grid_doys), np.nan, dtype=float)
    valid_mask = (grid_doys >= min_obs_doy) & (grid_doys <= max_obs_doy)

    if valid_mask.any():
        y[valid_mask] = np.interp(grid_doys[valid_mask], obs_doys, obs_ndvi)

    # 1. Six Window Means (6 points each: 30-day windows)
    # W1: 61-90 (indices 0..5)
    # W2: 91-120 (indices 6..11)
    # W3: 121-150 (indices 12..17)
    # W4: 151-180 (indices 18..23)
    # W5: 181-210 (indices 24..29)
    # W6: 211-240 (indices 30..35)
    def safe_nanmean(sub_arr: np.ndarray) -> float:
        if np.all(np.isnan(sub_arr)):
            return np.nan
        return float(np.nanmean(sub_arr))

    w1 = safe_nanmean(y[0:6])
    w2 = safe_nanmean(y[6:12])
    w3 = safe_nanmean(y[12:18])
    w4 = safe_nanmean(y[18:24])
    w5 = safe_nanmean(y[24:30])
    w6 = safe_nanmean(y[30:36])

    # 2. Day and Value of Maximum within DOY 61-240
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

    # 3. Adjacent-step slopes per day within DOY 61-240
    # Step size is 5 days
    slopes = np.diff(y) / 5.0
    valid_slopes = slopes[~np.isnan(slopes)]

    if len(valid_slopes) == 0:
        max_slope_pos = np.nan
        max_slope_neg = np.nan
    else:
        pos_slopes = valid_slopes[valid_slopes > 0]
        neg_slopes = valid_slopes[valid_slopes < 0]

        max_slope_pos = float(np.max(pos_slopes)) if len(pos_slopes) > 0 else np.nan
        # Maximum negative slope = steepest downward rate (algebraic minimum)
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


def build_cohort_features_table() -> pd.DataFrame:
    """Builds results/tables/ext_DW1_features.csv for all 213 cohort station-years."""
    f_cohort = TABLES_DIR / "ext_DW1_cohort.csv"
    cohort = pd.read_csv(f_cohort)

    rows = []
    for _, r in cohort.iterrows():
        st_id = int(r["station_id"])
        yr = int(r["year"])
        c_path = ROOT_DIR / str(r["curve_path"])
        expected_sha = str(r["curve_sha256"]).strip()

        # Verify curve sha256
        with open(c_path, "rb") as fp:
            actual_sha = hashlib.sha256(fp.read()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f"Curve sha256 mismatch for {c_path}: expected {expected_sha}, got {actual_sha}")

        feats = extract_curve_features(c_path)
        row_dict = {
            "station_id": st_id,
            "year": yr,
            "lat": float(r["lat"]),
            "elevation": float(r["elevation"]) if pd.notna(r["elevation"]) else np.nan,
            "spatial_group": int(r["spatial_group"]),
        }
        row_dict.update(feats)
        rows.append(row_dict)

    df_feats = pd.DataFrame(rows)
    f_out = TABLES_DIR / "ext_DW1_features.csv"
    df_feats.to_csv(f_out, index=False)
    return df_feats


# ==============================================================================
# Climatology and Cross-Fitted Baselines
# ==============================================================================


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
        val = float(valid_nat[target_col].mean())
        contribs = [f"{st}_{yr}" for st, yr in zip(valid_nat["station_id"], valid_nat["year"])]
        mode = "national_fallback"

    return val, contribs, mode


# ==============================================================================
# Outer Cell Fitting, Inner CV and Model Predictor
# ==============================================================================


def fit_and_predict_cell(
    cell_id: str,
    target_name: str,
    cohort_df: pd.DataFrame,
    features_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    pool_groups_df: pd.DataFrame,
    outer_cells_v2_df: pd.DataFrame,
    inner_folds_df: pd.DataFrame,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fits models M0, M1, M2, M3, M4 on cell (g, y) for target_name.

    Returns:
    - List of prediction dicts for outer test rows
    - List of contributor records for ext_DW1_climatology_contributors.csv
    """
    target_col = TARGET_COLS[target_name]

    cell_meta = outer_cells_v2_df[outer_cells_v2_df["cell_id"] == cell_id].iloc[0]
    g = int(cell_meta["spatial_group"])
    y = int(cell_meta["year"])

    test_st_ids = set(map(int, str(cell_meta["test_station_ids"]).split(";")))

    # 1. Permitted Pool for Cell (g, y)
    permitted_pool_st_ids = set(map(int, str(cell_meta["permitted_pool_station_ids"]).split(";")))
    cell_pool = pool_df[
        (pool_df["year"] != y)
        & (pool_df["station_id"].isin(permitted_pool_st_ids))
        & (~pool_df["is_pilot"])
    ].copy()

    # Pre-map pool station coordinates for fast distance calculation
    pool_coords = (
        pool_groups_df.set_index("station_id")[["lat", "lon"]].to_dict(orient="index")
    )
    cohort_coords = (
        cohort_df.drop_duplicates("station_id").set_index("station_id")[["lat", "lon"]].to_dict(orient="index")
    )

    # 2. Partition Cohort into Outer Test and Outer Training
    test_cohort = cohort_df[(cohort_df["spatial_group"] == g) & (cohort_df["year"] == y)].copy()

    # Outer training cohort: cohort rows of cell
    # (year != y, spatial_group != g, station not within 25 km of test stations)
    cohort_test_coords = [(cohort_coords[st]["lat"], cohort_coords[st]["lon"]) for st in test_st_ids]
    buffered_cohort_st = set()
    for st_id, cdict in cohort_coords.items():
        clat, clon = cdict["lat"], cdict["lon"]
        for tlat, tlon in cohort_test_coords:
            if haversine_km(tlat, tlon, clat, clon) <= 25.0:
                buffered_cohort_st.add(st_id)
                break

    excluded_cohort_st = set(cohort_df[cohort_df["spatial_group"] == g]["station_id"]).union(buffered_cohort_st)
    train_cohort = cohort_df[(cohort_df["year"] != y) & (~cohort_df["station_id"].isin(excluded_cohort_st))].copy()

    # Merge features: lat and elevation are already in cohort_df
    ndvi_feature_cols = [
        "mean_doy_61_90", "mean_doy_91_120", "mean_doy_121_150",
        "mean_doy_151_180", "mean_doy_181_210", "mean_doy_211_240",
        "peak_doy", "peak_val", "min_val", "amp_val",
        "max_slope_pos", "max_slope_neg"
    ]
    m1_cols = ["lat", "elevation"]
    m2_cols = m1_cols + ndvi_feature_cols

    train_cohort = pd.merge(train_cohort, features_df[["station_id", "year"] + ndvi_feature_cols], on=["station_id", "year"], how="left")
    test_cohort = pd.merge(test_cohort, features_df[["station_id", "year"] + ndvi_feature_cols], on=["station_id", "year"], how="left")

    # 3. Compute Outer Test Baselines (M0)
    test_baselines = {}
    contributor_records = []

    for _, r in test_cohort.iterrows():
        st_id = int(r["station_id"])
        state = str(r["state"])
        val, contribs, mode = get_climatology_prediction(cell_pool, state, target_col)
        test_baselines[st_id] = val
        contributor_records.append({
            "cell_id": cell_id,
            "role": "outer_test",
            "station_id": st_id,
            "year": y,
            "target": target_name,
            "state": state,
            "climatology_mode": mode,
            "n_contributors": len(contribs),
            "contributor_ids": ";".join(contribs),
            "baseline_value": val,
        })

    # 4. Compute Cross-Fitted Training Baselines
    train_baselines = []
    for _, r in train_cohort.iterrows():
        st_i = int(r["station_id"])
        yr_i = int(r["year"])
        state_i = str(r["state"])
        st_lat, st_lon = cohort_coords[st_i]["lat"], cohort_coords[st_i]["lon"]

        # Rule: a row's own observation, its year, and its 25km neighbourhood never contribute
        near_pool_st = {
            pst for pst, pcoord in pool_coords.items()
            if haversine_km(st_lat, st_lon, pcoord["lat"], pcoord["lon"]) <= 25.0
        }

        # Also remove row's own observation explicitly
        p_sub = cell_pool[
            (cell_pool["year"] != yr_i)
            & (~cell_pool["station_id"].isin(near_pool_st))
            & (~((cell_pool["station_id"] == st_i) & (cell_pool["year"] == yr_i)))
        ]

        val, contribs, mode = get_climatology_prediction(p_sub, state_i, target_col)
        train_baselines.append(val)

        contributor_records.append({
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

    train_cohort["baseline"] = train_baselines
    train_cohort["residual"] = train_cohort[target_col] - train_cohort["baseline"]

    # 5. Inner Cross-Validation: Select Alpha for M1 and M2
    cell_inner_folds = inner_folds_df[inner_folds_df["outer_cell_id"] == cell_id]

    def select_ridge_alpha(cols: List[str]) -> float:
        alpha_maes: Dict[float, List[float]] = {a: [] for a in RIDGE_PENALTIES}

        for _, ifold in cell_inner_folds.iterrows():
            ftype = ifold["fold_type"]
            hy = int(ifold["held_out_year"])
            hg = int(ifold["held_out_group"])

            if ftype == "leave_year_out":
                ival_mask = train_cohort["year"] == hy
                itrain_mask = train_cohort["year"] != hy

                # Inner val pool: additionally remove held-out year hy from cell_pool
                ival_pool = cell_pool[cell_pool["year"] != hy]
            else:
                ival_mask = train_cohort["spatial_group"] == hg

                # Inner group val stations
                ival_st_ids = set(train_cohort[ival_mask]["station_id"])
                ival_coords = [(cohort_coords[s]["lat"], cohort_coords[s]["lon"]) for s in ival_st_ids]

                # Exclude validation group stations and 25km buffer around them
                buffered_pool_inner = {
                    pst for pst, pcoord in pool_coords.items()
                    if any(haversine_km(tlat, tlon, pcoord["lat"], pcoord["lon"]) <= 25.0 for tlat, tlon in ival_coords)
                }
                grp_pool_inner = set(pool_groups_df[pool_groups_df["spatial_group"] == hg]["station_id"])
                excl_pool_inner = grp_pool_inner.union(buffered_pool_inner)

                ival_pool = cell_pool[~cell_pool["station_id"].isin(excl_pool_inner)]

                # Inner train cohort: exclude group hg and buffer
                buffered_cohort_inner = {
                    s for s, sc in cohort_coords.items()
                    if any(haversine_km(tlat, tlon, sc["lat"], sc["lon"]) <= 25.0 for tlat, tlon in ival_coords)
                }
                excl_cohort_inner = set(cohort_df[cohort_df["spatial_group"] == hg]["station_id"]).union(buffered_cohort_inner)
                itrain_mask = ~train_cohort["station_id"].isin(excl_cohort_inner)

            df_itrain = train_cohort[itrain_mask].copy()
            df_ival = train_cohort[ival_mask].copy()

            if len(df_itrain) == 0 or len(df_ival) == 0:
                continue

            # Compute inner val baselines from ival_pool
            ival_baselines = []
            for _, r in df_ival.iterrows():
                val, _, _ = get_climatology_prediction(ival_pool, str(r["state"]), target_col)
                ival_baselines.append(val)
            df_ival["inner_baseline"] = ival_baselines

            # Preprocessing on inner training set ONLY:
            X_itrain = df_itrain[cols].values.astype(float)
            y_itrain_res = df_itrain["residual"].values.astype(float)

            # Impute training NaNs with training column means
            col_means = np.nanmean(X_itrain, axis=0)
            # Fallback for entirely NaN column in fold: 0.0
            col_means = np.where(np.isnan(col_means), 0.0, col_means)

            X_itrain_imp = np.where(np.isnan(X_itrain), col_means, X_itrain)
            scaler = StandardScaler().fit(X_itrain_imp)
            X_itrain_scaled = scaler.transform(X_itrain_imp)

            X_ival = df_ival[cols].values.astype(float)
            X_ival_imp = np.where(np.isnan(X_ival), col_means, X_ival)
            X_ival_scaled = scaler.transform(X_ival_imp)

            # Evaluate each alpha
            for a in RIDGE_PENALTIES:
                reg = Ridge(alpha=a, random_state=42).fit(X_itrain_scaled, y_itrain_res)
                pred_res = reg.predict(X_ival_scaled)
                pred_total = df_ival["inner_baseline"].values + pred_res
                mae = float(np.mean(np.abs(pred_total - df_ival[target_col].values)))
                alpha_maes[a].append(mae)

        # Select alpha with minimum mean MAE; ties -> stronger penalty (larger alpha)
        best_alpha = RIDGE_PENALTIES[-1]
        min_mae = float("inf")
        # Reverse iterate so stronger penalty is selected in case of tie
        for a in reversed(RIDGE_PENALTIES):
            mean_m = float(np.mean(alpha_maes[a])) if len(alpha_maes[a]) > 0 else float("inf")
            if mean_m < min_mae:
                min_mae = mean_m
                best_alpha = a

        return best_alpha

    alpha_m1 = select_ridge_alpha(m1_cols)
    alpha_m2 = select_ridge_alpha(m2_cols)

    # 6. Fit Final Models on Outer Training Cohort
    # Preprocessing strictly on outer training rows
    def prepare_train_test_data(cols: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_train_raw = train_cohort[cols].values.astype(float)
        y_train_res = train_cohort["residual"].values.astype(float)
        X_test_raw = test_cohort[cols].values.astype(float)

        col_means = np.nanmean(X_train_raw, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)

        X_train_imp = np.where(np.isnan(X_train_raw), col_means, X_train_raw)
        scaler = StandardScaler().fit(X_train_imp)
        X_train_scaled = scaler.transform(X_train_imp)

        X_test_imp = np.where(np.isnan(X_test_raw), col_means, X_test_raw)
        X_test_scaled = scaler.transform(X_test_imp)

        return X_train_scaled, y_train_res, X_test_scaled

    # M1: Lat + Elevation Ridge
    X1_tr, y_tr, X1_te = prepare_train_test_data(m1_cols)
    reg_m1 = Ridge(alpha=alpha_m1, random_state=42).fit(X1_tr, y_tr)
    pred_res_m1 = reg_m1.predict(X1_te)

    # M2: M1 + 12 NDVI Features Ridge
    X2_tr, _, X2_te = prepare_train_test_data(m2_cols)
    reg_m2 = Ridge(alpha=alpha_m2, random_state=42).fit(X2_tr, y_tr)
    pred_res_m2 = reg_m2.predict(X2_te)

    # M4: GradientBoostingRegressor on M2 Features predicting Residual
    # Depth 2, 100 trees, lr 0.05, fixed random_state 42
    gbr = GradientBoostingRegressor(
        max_depth=2,
        n_estimators=100,
        learning_rate=0.05,
        random_state=42,
    ).fit(X2_tr, y_tr)
    pred_res_m4 = gbr.predict(X2_te)

    # 7. Collect Outer Test Predictions
    predictions = []
    grid_doys = np.arange(61, 241, 5)
    win_90_230_mask = (grid_doys >= 90) & (grid_doys <= 230)
    win_90_230_doys = grid_doys[win_90_230_mask]

    for idx, r in test_cohort.reset_index(drop=True).iterrows():
        st_id = int(r["station_id"])
        obs_val = float(r[target_col])
        base_val = test_baselines[st_id]

        # M0: Climatology
        predictions.append({
            "cell_id": cell_id,
            "station_id": st_id,
            "year": y,
            "target": target_name,
            "model": "M0",
            "prediction": base_val,
            "observed": obs_val,
            "baseline_value": base_val,
            "selected_penalty": np.nan,
            "fallback_used": False,
        })

        # M1: Climatology + Lat/Elevation Ridge
        p_m1 = base_val + float(pred_res_m1[idx])
        predictions.append({
            "cell_id": cell_id,
            "station_id": st_id,
            "year": y,
            "target": target_name,
            "model": "M1",
            "prediction": p_m1,
            "observed": obs_val,
            "baseline_value": base_val,
            "selected_penalty": alpha_m1,
            "fallback_used": False,
        })

        # M2: Climatology + M1 + NDVI Ridge
        p_m2 = base_val + float(pred_res_m2[idx])
        predictions.append({
            "cell_id": cell_id,
            "station_id": st_id,
            "year": y,
            "target": target_name,
            "model": "M2",
            "prediction": p_m2,
            "observed": obs_val,
            "baseline_value": base_val,
            "selected_penalty": alpha_m2,
            "fallback_used": False,
        })

        # M3: Heuristic day of NDVI maximum within DOY 90-230
        # Re-derive 5-day curve for this station-year to find peak in [90, 230]
        c_path = ROOT_DIR / str(r["curve_path"])
        cdf = pd.read_csv(c_path)
        clean = cdf[cdf["ndvi"].notna()]
        clean = clean[clean["doy"] <= 240]
        if len(clean) > 0:
            clean_agg = clean.groupby("doy")["ndvi"].mean().reset_index()
            obs_d = clean_agg["doy"].values
            obs_n = clean_agg["ndvi"].values
            min_d, max_d = obs_d.min(), obs_d.max()

            y_win = np.full(len(win_90_230_doys), np.nan)
            v_mask = (win_90_230_doys >= min_d) & (win_90_230_doys <= max_d)
            if v_mask.any():
                y_win[v_mask] = np.interp(win_90_230_doys[v_mask], obs_d, obs_n)

            if not np.all(np.isnan(y_win)):
                p_m3 = float(win_90_230_doys[np.nanargmax(y_win)])
                fb_m3 = False
            else:
                p_m3 = base_val
                fb_m3 = True
        else:
            p_m3 = base_val
            fb_m3 = True

        predictions.append({
            "cell_id": cell_id,
            "station_id": st_id,
            "year": y,
            "target": target_name,
            "model": "M3",
            "prediction": p_m3,
            "observed": obs_val,
            "baseline_value": base_val,
            "selected_penalty": np.nan,
            "fallback_used": fb_m3,
        })

        # M4: GradientBoostingRegressor on M2 Features
        p_m4 = base_val + float(pred_res_m4[idx])
        predictions.append({
            "cell_id": cell_id,
            "station_id": st_id,
            "year": y,
            "target": target_name,
            "model": "M4",
            "prediction": p_m4,
            "observed": obs_val,
            "baseline_value": base_val,
            "selected_penalty": np.nan,
            "fallback_used": False,
        })

    return predictions, contributor_records
