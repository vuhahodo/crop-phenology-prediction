"""src/ext_dw2_design.py — Spatial and temporal design (KMeans, 25 outer cells, 200 inner folds, clusters) for Job DW2.

Bound by ops/prereg_DW2.md and ops/tasks/T-DW2B.md.
No network access; no software installs; new files only.
Produces:
  - results/tables/ext_DW2_groups.csv (cohort stations mapped to 5 spatial groups)
  - results/tables/ext_DW2_pool_groups.csv (pool stations mapped to nearest frozen KMeans centre)
  - results/tables/ext_DW2_outer_cells.csv (25 outer cells)
  - results/tables/ext_DW2_inner_folds.csv (200 inner folds)
  - results/tables/ext_DW2_clusters.csv (single-linkage 25km station components)
  - results/tables/ext_DW2_cell_feasibility.csv (feasibility per cell)
"""
from __future__ import annotations

import pathlib
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyproj
from scipy.sparse import csgraph
from sklearn.cluster import KMeans

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

TABLES_DIR = ROOT_DIR / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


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
    lats = df_stations["lat"].values.astype(float)
    lons = df_stations["lon"].values.astype(float)

    dist_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                dist_mat[i, j] = 0.0
            else:
                dist_mat[i, j] = haversine_km(lats[i], lons[i], lats[j], lons[j])
    return dist_mat, st_idx


def assign_spatial_groups(df_stations: pd.DataFrame, random_state: int = 42) -> Tuple[pd.DataFrame, KMeans, pyproj.Transformer]:
    """Assigns 5 spatial groups using KMeans on LAEA EPSG:3035 projected coordinates."""
    trans = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = trans.transform(df_stations["lon"].values.astype(float), df_stations["lat"].values.astype(float))
    df_st = df_stations.copy()
    df_st["x_laea"] = x
    df_st["y_laea"] = y

    km = KMeans(n_clusters=5, random_state=random_state, n_init=20)
    df_st["spatial_group"] = km.fit_predict(df_st[["x_laea", "y_laea"]])
    return df_st, km, trans


def compute_station_clusters(df_stations: pd.DataFrame, threshold_km: float = 25.0) -> pd.DataFrame:
    """Computes single-linkage 25km connected components over unique stations."""
    n = len(df_stations)
    if n == 0:
        return pd.DataFrame(columns=["station_id", "cluster_id"])

    dist_mat, st_idx = compute_pairwise_distances(df_stations)
    adj = (dist_mat <= threshold_km).astype(int)
    np.fill_diagonal(adj, 0)
    _, labels = csgraph.connected_components(adj, directed=False)

    res = []
    for st, idx in st_idx.items():
        res.append({"station_id": st, "cluster_id": int(labels[idx])})
    return pd.DataFrame(res)


def build_design_tables(
    df_cohort: pd.DataFrame,
    df_pool: pd.DataFrame,
    output_prefix: str = "ext_DW2_",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Builds groups, outer cells, inner folds, pool groups, clusters, and cell feasibility tables."""
    # 1. Distinct cohort stations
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

    # 2. Assign 5 spatial groups via KMeans k=5 on EPSG:3035
    df_groups, km, trans = assign_spatial_groups(st_meta, random_state=42)
    st_to_grp = dict(zip(df_groups["station_id"], df_groups["spatial_group"]))
    df_cohort = df_cohort.copy()
    df_cohort["spatial_group"] = df_cohort["station_id"].map(st_to_grp)

    # 3. Assign pool stations to nearest frozen centre
    pool_stations = (
        df_pool.groupby("station_id")
        .agg({
            "station_name": "first",
            "state": "first",
            "lat": "first",
            "lon": "first",
            "is_pilot": "first",
        })
        .reset_index()
    )
    p_x, p_y = trans.transform(pool_stations["lon"].values.astype(float), pool_stations["lat"].values.astype(float))
    pool_stations["x_laea"] = p_x
    pool_stations["y_laea"] = p_y
    pool_stations["spatial_group"] = km.predict(pool_stations[["x_laea", "y_laea"]])
    df_pool_groups = pool_stations[["station_id", "station_name", "state", "lat", "lon", "x_laea", "y_laea", "spatial_group", "is_pilot"]].copy()

    # 4. Station clusters (single-linkage 25km components)
    df_clusters = compute_station_clusters(df_groups, threshold_km=25.0)

    # 5. Distance lookups and outer cells
    dist_mat, st_idx = compute_pairwise_distances(df_groups)

    def get_pool_stations_within_25km(test_st_ids: Set[int]) -> Set[int]:
        buffered = set()
        test_coords = [(df_groups.loc[df_groups["station_id"] == st, "lat"].iloc[0],
                        df_groups.loc[df_groups["station_id"] == st, "lon"].iloc[0])
                       for st in test_st_ids]
        for _, cand in pool_stations.iterrows():
            c_st = int(cand["station_id"])
            c_lat = cand["lat"]
            c_lon = cand["lon"]
            for t_lat, t_lon in test_coords:
                if haversine_km(t_lat, t_lon, c_lat, c_lon) <= 25.0:
                    buffered.add(c_st)
                    break
        return buffered

    outer_cells = []
    inner_folds = []
    feasibility_rows = []

    years = sorted(df_cohort["year"].unique()) if len(df_cohort) > 0 else [2018, 2019, 2020, 2021, 2022]
    groups = sorted(df_groups["spatial_group"].unique()) if len(df_groups) > 0 else [0, 1, 2, 3, 4]

    for g in groups:
        group_stations = set(df_groups[df_groups["spatial_group"] == g]["station_id"])
        for y in years:
            cell_id = f"g{g}_y{y}"

            test_mask = (df_cohort["spatial_group"] == g) & (df_cohort["year"] == y)
            df_test = df_cohort[test_mask]
            n_test = len(df_test)
            test_stations = set(df_test["station_id"].unique()) if n_test > 0 else set()

            buffered_cohort_stations = set()
            for t_st in test_stations:
                if t_st in st_idx:
                    t_i = st_idx[t_st]
                    for cand_st, c_i in st_idx.items():
                        if dist_mat[t_i, c_i] <= 25.0:
                            buffered_cohort_stations.add(cand_st)

            excluded_cohort_stations = group_stations.union(buffered_cohort_stations)

            train_mask = (df_cohort["year"] != y) & (~df_cohort["station_id"].isin(excluded_cohort_stations))
            df_train = df_cohort[train_mask]
            n_train = len(df_train)
            train_stations = set(df_train["station_id"].unique())
            n_train_resampling_units = len(train_stations)

            buffered_pool_stations = get_pool_stations_within_25km(test_stations)
            grp_pool_st = set(df_pool_groups[df_pool_groups["spatial_group"] == g]["station_id"])
            excluded_pool_stations = group_stations.union(buffered_pool_stations).union(grp_pool_st)

            pool_mask = (
                (df_pool["year"] != y)
                & (~df_pool["station_id"].isin(excluded_pool_stations))
                & (~df_pool["is_pilot"])
            )
            df_pool_permitted = df_pool[pool_mask]
            n_pool_permitted = len(df_pool_permitted)
            n_pool_stations = df_pool_permitted["station_id"].nunique()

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
                "permitted_pool_station_ids": ";".join(map(str, sorted(df_pool_permitted["station_id"].unique()))),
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

            # Inner folds inside df_train
            train_years = sorted(df_train["year"].unique()) if n_train > 0 else [yr for yr in years if yr != y]
            for vy in [yr for yr in years if yr != y]:
                ival_mask = df_train["year"] == vy
                itrain_mask = df_train["year"] != vy
                n_ival = int(ival_mask.sum())
                n_itrain = int(itrain_mask.sum())
                inner_folds.append({
                    "outer_cell_id": cell_id,
                    "inner_fold_id": f"{cell_id}_inner_year_{vy}",
                    "fold_type": "leave_year_out",
                    "held_out_year": vy,
                    "held_out_group": -1,
                    "n_inner_val": n_ival,
                    "n_inner_train": n_itrain,
                    "n_inner_train_stations": df_train[itrain_mask]["station_id"].nunique() if n_itrain > 0 else 0,
                })

            for vg in [grp for grp in groups if grp != g]:
                val_grp_st = set(df_groups[df_groups["spatial_group"] == vg]["station_id"])
                inner_val_stations = set(df_train[df_train["spatial_group"] == vg]["station_id"]) if n_train > 0 else set()
                inner_buffered_stations = set()
                for iv_st in inner_val_stations:
                    if iv_st in st_idx:
                        iv_i = st_idx[iv_st]
                        for cand_st, c_i in st_idx.items():
                            if dist_mat[iv_i, c_i] <= 25.0:
                                inner_buffered_stations.add(cand_st)
                inner_excluded_stations = val_grp_st.union(inner_buffered_stations)

                ival_mask = df_train["spatial_group"] == vg
                itrain_mask = ~df_train["station_id"].isin(inner_excluded_stations)
                n_ival = int(ival_mask.sum())
                n_itrain = int(itrain_mask.sum())
                inner_folds.append({
                    "outer_cell_id": cell_id,
                    "inner_fold_id": f"{cell_id}_inner_group_{vg}",
                    "fold_type": "leave_group_out",
                    "held_out_year": -1,
                    "held_out_group": vg,
                    "n_inner_val": n_ival,
                    "n_inner_train": n_itrain,
                    "n_inner_train_stations": df_train[itrain_mask]["station_id"].nunique() if n_itrain > 0 else 0,
                })

    df_outer_cells = pd.DataFrame(outer_cells)
    df_inner_folds = pd.DataFrame(inner_folds)
    df_cell_feasibility = pd.DataFrame(feasibility_rows)

    summary = {
        "groups_count": 5,
        "stations_per_group": df_groups["spatial_group"].value_counts().sort_index().to_dict(),
        "outer_cells_count": len(df_outer_cells),
        "inner_folds_count": len(df_inner_folds),
        "clusters_count": df_clusters["cluster_id"].nunique() if len(df_clusters) > 0 else 0,
        "all_outer_cells_feasible": bool(df_cell_feasibility["feasible"].all()),
    }
    return df_groups, df_pool_groups, df_outer_cells, df_inner_folds, df_clusters, df_cell_feasibility, summary


def main():
    f_cohort = TABLES_DIR / "ext_DW2_cohort.csv"
    f_pool = TABLES_DIR / "ext_DW2_background_pool.csv"
    if not f_cohort.exists() or not f_pool.exists():
        print(f"Cohort or pool missing, running ext_dw2_cohort.py first...")
        import src.ext_dw2_cohort as C
        C.main()

    df_cohort = pd.read_csv(f_cohort)
    df_pool = pd.read_csv(f_pool)

    print(f"=== Computing DW2 Design Tables (cohort rows: {len(df_cohort)}) ===")
    df_groups, df_pool_groups, df_outer, df_inner, df_clusters, df_feas, summary = build_design_tables(df_cohort, df_pool)

    out_groups = TABLES_DIR / "ext_DW2_groups.csv"
    out_pool_groups = TABLES_DIR / "ext_DW2_pool_groups.csv"
    out_outer = TABLES_DIR / "ext_DW2_outer_cells.csv"
    out_inner = TABLES_DIR / "ext_DW2_inner_folds.csv"
    out_clusters = TABLES_DIR / "ext_DW2_clusters.csv"
    out_feas = TABLES_DIR / "ext_DW2_cell_feasibility.csv"

    df_groups.to_csv(out_groups, index=False)
    df_pool_groups.to_csv(out_pool_groups, index=False)
    df_outer.to_csv(out_outer, index=False)
    df_inner.to_csv(out_inner, index=False)
    df_clusters.to_csv(out_clusters, index=False)
    df_feas.to_csv(out_feas, index=False)

    print(f"Saved {out_groups} ({len(df_groups)} stations)")
    print(f"Saved {out_pool_groups} ({len(df_pool_groups)} pool stations)")
    print(f"Saved {out_outer} ({len(df_outer)} outer cells)")
    print(f"Saved {out_inner} ({len(df_inner)} inner folds)")
    print(f"Saved {out_clusters} ({len(df_clusters)} stations in {summary['clusters_count']} clusters)")
    print(f"Saved {out_feas} ({len(df_feas)} cell feasibility records)")
    print("Summary:", summary)


if __name__ == "__main__":
    main()
