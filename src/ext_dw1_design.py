"""ext_dw1_design.py — Spatial and temporal design (R2) for Job DW1A.

Produces:
  - results/tables/ext_DW1_groups.csv (174 stations mapped to 5 spatial groups)
  - results/tables/ext_DW1_outer_cells.csv (25 outer cells with test, exclusions, training & pool)
  - results/tables/ext_DW1_inner_folds.csv (inner fold cross-validation design)
  - results/tables/ext_DW1_feasibility.csv (per-cell and global feasibility audits)
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import pyproj
from sklearn.cluster import KMeans

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
DWD_DIR = ROOT_DIR / "data" / "external" / "dwd"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in kilometers using the Haversine formula."""
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return float(R * c)


def compute_pairwise_distances(df_stations: pd.DataFrame) -> Tuple[np.ndarray, Dict[int, int]]:
    """Computes full distance matrix in km for unique stations."""
    n = len(df_stations)
    st_idx = {int(st): i for i, st in enumerate(df_stations["station_id"])}
    lats = df_stations["lat"].values
    lons = df_stations["lon"].values

    dist_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                dist_mat[i, j] = 0.0
            else:
                dist_mat[i, j] = haversine_km(lats[i], lons[i], lats[j], lons[j])
    return dist_mat, st_idx


def assign_spatial_groups(df_stations: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Assigns 5 fixed spatial groups using KMeans on LAEA EPSG:3035 projected coordinates.

    Rationale:
    - Projected coordinates (LAEA EPSG:3035 in meters) preserve metric distances across Germany.
    - KMeans with fixed seed 42 produces compact, contiguous geographical zones.
    - Grouping occurs at the station level before inspecting any model scores or errors.
    - All years for a station belong to the identical spatial group.
    """
    trans = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = trans.transform(df_stations["lon"].values, df_stations["lat"].values)
    df_st = df_stations.copy()
    df_st["x_laea"] = x
    df_st["y_laea"] = y

    km = KMeans(n_clusters=5, random_state=random_state, n_init=20)
    df_st["spatial_group"] = km.fit_predict(df_st[["x_laea", "y_laea"]])
    return df_st


def build_design_tables() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Builds ext_DW1_groups.csv, ext_DW1_outer_cells.csv, ext_DW1_inner_folds.csv, ext_DW1_feasibility.csv."""
    # 1. Load Cohort and Background Pool
    f_cohort = TABLES_DIR / "ext_DW1_cohort.csv"
    f_pool = TABLES_DIR / "ext_DW1_background_pool.csv"

    if not f_cohort.exists() or not f_pool.exists():
        raise FileNotFoundError("Run src/ext_dw1_cohort.py first to generate cohort and pool tables.")

    df_cohort = pd.read_csv(f_cohort)
    df_pool = pd.read_csv(f_pool)

    # 2. Extract distinct 174 cohort stations
    st_meta = (
        df_cohort.groupby("station_id")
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

    # 3. Assign 5 spatial groups
    df_groups = assign_spatial_groups(st_meta, random_state=42)
    st_to_grp = dict(zip(df_groups["station_id"], df_groups["spatial_group"]))

    # Update df_cohort with spatial_group
    df_cohort["spatial_group"] = df_cohort["station_id"].map(st_to_grp)

    # 4. Pairwise distance audit among 174 cohort stations
    dist_mat, st_idx = compute_pairwise_distances(df_groups)

    # Count neighbors (excluding self by setting diagonal to inf)
    dist_mat_no_self = dist_mat.copy()
    np.fill_diagonal(dist_mat_no_self, np.inf)

    within_2km = (dist_mat_no_self <= 2.0).any(axis=1)
    within_10km = (dist_mat_no_self <= 10.0).any(axis=1)
    within_25km = (dist_mat_no_self <= 25.0).any(axis=1)

    count_within_2km = int(within_2km.sum())
    count_within_10km = int(within_10km.sum())
    count_within_25km = int(within_25km.sum())

    # Map pool stations coordinates
    pool_stations = (
        df_pool.groupby("station_id")
        .agg({
            "lat": "first",
            "lon": "first",
            "is_pilot": "first",
        })
        .reset_index()
    )

    # Distance function from test cohort stations to any station
    def get_stations_within_25km(test_st_ids: Set[int], candidate_df: pd.DataFrame) -> Set[int]:
        buffered = set()
        test_coords = [(df_groups.loc[df_groups["station_id"] == st, "lat"].iloc[0],
                        df_groups.loc[df_groups["station_id"] == st, "lon"].iloc[0])
                       for st in test_st_ids]
        for _, cand in candidate_df.iterrows():
            c_st = int(cand["station_id"])
            c_lat = cand["lat"]
            c_lon = cand["lon"]
            for t_lat, t_lon in test_coords:
                if haversine_km(t_lat, t_lon, c_lat, c_lon) <= 25.0:
                    buffered.add(c_st)
                    break
        return buffered

    # 5. Build 25 Outer Cells
    outer_cells = []
    inner_folds = []
    feasibility_rows = []

    years = sorted(df_cohort["year"].unique())
    groups = sorted(df_groups["spatial_group"].unique())

    for g in groups:
        group_stations = set(df_groups[df_groups["spatial_group"] == g]["station_id"])
        for y in years:
            cell_id = f"g{g}_y{y}"

            test_mask = (df_cohort["spatial_group"] == g) & (df_cohort["year"] == y)
            df_test = df_cohort[test_mask]
            n_test = len(df_test)
            test_stations = set(df_test["station_id"].unique())

            # 25 km buffer around test stations present in this cell
            buffered_cohort_stations = set()
            for t_st in test_stations:
                t_i = st_idx[t_st]
                for cand_st, c_i in st_idx.items():
                    if dist_mat[t_i, c_i] <= 25.0:
                        buffered_cohort_stations.add(cand_st)

            # Excluded cohort stations: all stations of test group g + buffered cohort stations
            excluded_cohort_stations = group_stations.union(buffered_cohort_stations)

            # Permitted training cohort rows
            train_mask = (df_cohort["year"] != y) & (~df_cohort["station_id"].isin(excluded_cohort_stations))
            df_train = df_cohort[train_mask]
            n_train = len(df_train)
            train_stations = set(df_train["station_id"].unique())
            n_train_resampling_units = len(train_stations)

            # Buffer applied to background pool:
            # Exclude test year y, all cohort stations of test group g, all pool stations within 25 km of test stations, and all pilot stations
            buffered_pool_stations = get_stations_within_25km(test_stations, pool_stations)
            excluded_pool_stations = group_stations.union(buffered_pool_stations)

            pool_mask = (
                (df_pool["year"] != y)
                & (~df_pool["station_id"].isin(excluded_pool_stations))
                & (~df_pool["is_pilot"])
            )
            df_pool_permitted = df_pool[pool_mask]
            n_pool_permitted = len(df_pool_permitted)
            n_pool_stations = df_pool_permitted["station_id"].nunique()

            # Feasibility criteria: >= 100 training rows and >= 20 spatial resampling units
            train_pass = n_train >= 100
            spatial_pass = n_train_resampling_units >= 20
            cell_feasible = train_pass and spatial_pass

            outer_cells.append({
                "cell_id": cell_id,
                "spatial_group": g,
                "year": y,
                "n_test_cohort": n_test,
                "n_test_stations": len(test_stations),
                "test_station_ids": ";".join(map(str, sorted(test_stations))),
                "n_group_stations_excluded": len(group_stations),
                "n_buffered_stations_25km": len(buffered_cohort_stations - group_stations),
                "n_total_excluded_cohort_stations": len(excluded_cohort_stations),
                "n_train_cohort": n_train,
                "n_train_spatial_units": n_train_resampling_units,
                "n_permitted_background_pool": n_pool_permitted,
                "n_permitted_pool_stations": n_pool_stations,
                "feasible": cell_feasible,
            })

            feasibility_rows.append({
                "cell_id": cell_id,
                "spatial_group": g,
                "year": y,
                "n_test": n_test,
                "n_train": n_train,
                "min_train_required": 100,
                "train_size_pass": train_pass,
                "n_train_spatial_units": n_train_resampling_units,
                "min_spatial_units_required": 20,
                "spatial_units_pass": spatial_pass,
                "n_permitted_background_pool": n_pool_permitted,
                "feasible": cell_feasible,
            })

            # Inner folds inside df_train:
            # 1. Leave-One-Year-Out (LOYO): 4 folds (holding out each other year)
            train_years = sorted(df_train["year"].unique())
            for inner_idx, vy in enumerate(train_years):
                inner_val_mask = df_train["year"] == vy
                inner_train_mask = df_train["year"] != vy
                n_ival = int(inner_val_mask.sum())
                n_itrain = int(inner_train_mask.sum())
                inner_folds.append({
                    "outer_cell_id": cell_id,
                    "inner_fold_id": f"{cell_id}_inner_year_{vy}",
                    "fold_type": "leave_year_out",
                    "held_out_year": vy,
                    "held_out_group": -1,
                    "n_inner_val": n_ival,
                    "n_inner_train": n_itrain,
                    "n_inner_train_stations": df_train[inner_train_mask]["station_id"].nunique(),
                })

            # 2. Leave-One-Spatial-Group-Out (LOGO): 4 folds (holding out each other spatial group)
            train_grps = sorted(df_train["spatial_group"].unique())
            for inner_idx, vg in enumerate(train_grps):
                val_grp_st = set(df_groups[df_groups["spatial_group"] == vg]["station_id"])
                # Inner buffer: 25 km around validation group stations within training set
                inner_val_stations = set(df_train[df_train["spatial_group"] == vg]["station_id"])
                inner_buffered_stations = set()
                for iv_st in inner_val_stations:
                    iv_i = st_idx[iv_st]
                    for cand_st, c_i in st_idx.items():
                        if dist_mat[iv_i, c_i] <= 25.0:
                            inner_buffered_stations.add(cand_st)
                inner_excluded_stations = val_grp_st.union(inner_buffered_stations)

                inner_val_mask = df_train["spatial_group"] == vg
                inner_train_mask = ~df_train["station_id"].isin(inner_excluded_stations)
                n_ival = int(inner_val_mask.sum())
                n_itrain = int(inner_train_mask.sum())
                inner_folds.append({
                    "outer_cell_id": cell_id,
                    "inner_fold_id": f"{cell_id}_inner_group_{vg}",
                    "fold_type": "leave_group_out",
                    "held_out_year": -1,
                    "held_out_group": vg,
                    "n_inner_val": n_ival,
                    "n_inner_train": n_itrain,
                    "n_inner_train_stations": df_train[inner_train_mask]["station_id"].nunique(),
                })

    df_outer_cells = pd.DataFrame(outer_cells)
    df_inner_folds = pd.DataFrame(inner_folds)
    df_feasibility = pd.DataFrame(feasibility_rows)

    # 6. Endpoint Missingness Report
    missingness = {
        "heading_doy_missing": int(df_cohort["heading_doy"].isna().sum()),
        "yellow_ripeness_doy_missing": int(df_cohort["yellow_ripeness_doy"].isna().sum()),
        "harvest_doy_missing": int(df_cohort["harvest_doy"].isna().sum()),
        "stem_elongation_doy_missing": int(df_cohort["stem_elongation_doy"].isna().sum()),
        "total_cohort_rows": len(df_cohort),
    }

    summary = {
        "groups_count": 5,
        "stations_per_group": df_groups["spatial_group"].value_counts().sort_index().to_dict(),
        "cohort_years_per_group": df_cohort["spatial_group"].value_counts().sort_index().to_dict(),
        "outer_cells_count": len(df_outer_cells),
        "all_outer_cells_feasible": bool(df_feasibility["feasible"].all()),
        "min_outer_train_rows": int(df_feasibility["n_train"].min()),
        "max_outer_train_rows": int(df_feasibility["n_train"].max()),
        "min_outer_spatial_units": int(df_feasibility["n_train_spatial_units"].min()),
        "max_outer_spatial_units": int(df_feasibility["n_train_spatial_units"].max()),
        "stations_within_2km": count_within_2km,
        "stations_within_10km": count_within_10km,
        "stations_within_25km": count_within_25km,
        "endpoint_missingness": missingness,
        "inner_folds_count": len(df_inner_folds),
    }

    return df_groups, df_outer_cells, df_inner_folds, df_feasibility, summary


def main():
    print("=== Step 3: Computing R2 Spatial/Temporal Design Tables ===")
    df_groups, df_outer, df_inner, df_feas, summary = build_design_tables()

    out_groups = TABLES_DIR / "ext_DW1_groups.csv"
    out_outer = TABLES_DIR / "ext_DW1_outer_cells.csv"
    out_inner = TABLES_DIR / "ext_DW1_inner_folds.csv"
    out_feas = TABLES_DIR / "ext_DW1_feasibility.csv"

    df_groups.to_csv(out_groups, index=False)
    df_outer.to_csv(out_outer, index=False)
    df_inner.to_csv(out_inner, index=False)
    df_feas.to_csv(out_feas, index=False)

    print(f"Saved {out_groups} ({len(df_groups)} stations)")
    print(f"Saved {out_outer} ({len(df_outer)} outer cells)")
    print(f"Saved {out_inner} ({len(df_inner)} inner folds)")
    print(f"Saved {out_feas} ({len(df_feas)} feasibility rows)")

    print("\nR2 Design Summary:")
    print(f"  Stations per group: {summary['stations_per_group']}")
    print(f"  Cohort station-years per group: {summary['cohort_years_per_group']}")
    print(f"  All 25 outer cells feasible (>=100 train, >=20 spatial units): {summary['all_outer_cells_feasible']}")
    print(f"  Min training rows: {summary['min_outer_train_rows']}, Max: {summary['max_outer_train_rows']}")
    print(f"  Min spatial resampling units: {summary['min_outer_spatial_units']}, Max: {summary['max_outer_spatial_units']}")
    print(f"  Recomputed buffer counts: 2km={summary['stations_within_2km']} (must be 0), 10km={summary['stations_within_10km']} (must be 24), 25km={summary['stations_within_25km']} (must be 112)")
    print(f"  Endpoint missingness: {summary['endpoint_missingness']}")


if __name__ == "__main__":
    main()
