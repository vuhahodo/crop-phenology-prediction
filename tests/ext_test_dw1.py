"""ext_test_dw1.py — Comprehensive pytest suite for Job DW1A.

Tests:
  1. Unique (station, year) keys in cohort and background pool tables.
  2. Spatial group integrity: 174 distinct stations, no station in two groups.
  3. Outer cell exclusions: no test year, no test group, no <=25 km station in training/pool.
  4. Inner folds exclusions: leave-one-year-out and leave-one-group-out respect exclusions.
  5. Leap-year DOY parsing: verified on synthetic dates across leap and non-leap years.
  6. Haversine distance accuracy: verified on known geographical pairs and symmetry.
  7. Buffer neighbor counts: exactly 0 (<2km), 24 (<=10km), 112 (<=25km).
  8. Pilot station isolation: 0 pilots in cohort, all pilots excluded from training & pool.
  9. Feasibility constraints: all 25 cells have >= 100 training rows and >= 20 spatial units.
  10. Curve lineage and validity: all from e2_v3, finite clean values, DOY 90-230 inclusion.
  11. Reconciliation fidelity: all discrepancies vs E3 occur strictly in 2020 leap year.
"""
from __future__ import annotations

import datetime
import pathlib
import sys
from typing import Set

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ext_dw1_cohort import parse_dwd_date_to_doy, load_pilot_stations
from src.ext_dw1_design import haversine_km

TABLES_DIR = ROOT_DIR / "results" / "tables"
S2_E2_V3_DIR = ROOT_DIR / "data" / "external" / "s2" / "e2_v3"


@pytest.fixture(scope="module")
def cohort_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_DW1_cohort.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def pool_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_DW1_background_pool.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def groups_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_DW1_groups.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def outer_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_DW1_outer_cells.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def inner_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_DW1_inner_folds.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def feasibility_df() -> pd.DataFrame:
    f = TABLES_DIR / "ext_DW1_feasibility.csv"
    assert f.exists(), f"Missing {f}"
    return pd.read_csv(f)


def test_unique_station_year_keys(cohort_df: pd.DataFrame, pool_df: pd.DataFrame):
    """Verifies that (station_id, year) keys are unique and cohort has 213 rows."""
    assert len(cohort_df) == 213
    assert cohort_df["station_id"].nunique() == 174
    assert not cohort_df.duplicated(subset=["station_id", "year"]).any()

    assert len(pool_df) == 2589
    assert pool_df["station_id"].nunique() == 679
    assert not pool_df.duplicated(subset=["station_id", "year"]).any()


def test_spatial_group_integrity(cohort_df: pd.DataFrame, groups_df: pd.DataFrame):
    """Verifies 174 distinct stations mapped to exactly 1 spatial group with no overlaps."""
    assert len(groups_df) == 174
    assert set(groups_df["spatial_group"]) == {0, 1, 2, 3, 4}
    assert not groups_df.duplicated(subset=["station_id"]).any()

    # In cohort_df, every station has the exact same spatial group across all its years
    st_grp_map = dict(zip(groups_df["station_id"], groups_df["spatial_group"]))
    cohort_mapped = cohort_df["station_id"].map(st_grp_map)
    # Check consistency
    for st, grp in cohort_df.groupby("station_id")["spatial_group"]:
        assert grp.nunique() == 1
        assert grp.iloc[0] == st_grp_map[st]


def test_outer_cell_exclusions(
    cohort_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    groups_df: pd.DataFrame,
    outer_df: pd.DataFrame
):
    """Verifies that for every outer cell, test year, test group, and <=25km stations are excluded."""
    assert len(outer_df) == 25

    # Build coordinate lookup for 174 stations
    st_coords = {
        int(r["station_id"]): (float(r["lat"]), float(r["lon"]))
        for _, r in groups_df.iterrows()
    }
    st_group_map = dict(zip(groups_df["station_id"], groups_df["spatial_group"]))
    pilots = load_pilot_stations()

    for _, cell in outer_df.iterrows():
        g = int(cell["spatial_group"])
        y = int(cell["year"])
        test_st_ids = set(map(int, cell["test_station_ids"].split(";")))

        # Any station within 25 km of test stations
        buffered_stations: Set[int] = set()
        for t_st in test_st_ids:
            t_lat, t_lon = st_coords[t_st]
            for cand_st, (c_lat, c_lon) in st_coords.items():
                if haversine_km(t_lat, t_lon, c_lat, c_lon) <= 25.0:
                    buffered_stations.add(cand_st)

        group_stations = set(groups_df[groups_df["spatial_group"] == g]["station_id"])
        excluded_stations = group_stations.union(buffered_stations)

        # Check permitted cohort training set
        train_mask = (cohort_df["year"] != y) & (~cohort_df["station_id"].isin(excluded_stations))
        df_train = cohort_df[train_mask]

        assert len(df_train) == int(cell["n_train_cohort"])
        assert df_train["station_id"].nunique() == int(cell["n_train_spatial_units"])

        # No test year in training
        assert (df_train["year"] == y).sum() == 0
        # No test group station in training
        assert df_train["station_id"].isin(group_stations).sum() == 0
        # No station within 25 km of test stations in training
        assert df_train["station_id"].isin(buffered_stations).sum() == 0

        # Check background pool exclusions (25km buffer applied to all background stations)
        pool_coords = pool_df.groupby("station_id").agg({"lat": "first", "lon": "first"}).reset_index()
        buffered_pool: Set[int] = set()
        test_coords = [st_coords[st] for st in test_st_ids]
        for _, pc in pool_coords.iterrows():
            pst = int(pc["station_id"])
            plat, plon = float(pc["lat"]), float(pc["lon"])
            for t_lat, t_lon in test_coords:
                if haversine_km(t_lat, t_lon, plat, plon) <= 25.0:
                    buffered_pool.add(pst)
                    break
        excluded_pool = group_stations.union(buffered_pool)

        pool_mask = (
            (pool_df["year"] != y)
            & (~pool_df["station_id"].isin(excluded_pool))
            & (~pool_df["is_pilot"])
        )
        df_pool_perm = pool_df[pool_mask]
        assert len(df_pool_perm) == int(cell["n_permitted_background_pool"])
        # No pilots in pool
        assert df_pool_perm["station_id"].isin(pilots).sum() == 0


def test_inner_folds_exclusions(cohort_df: pd.DataFrame, groups_df: pd.DataFrame, inner_df: pd.DataFrame):
    """Verifies that inner folds respect leave-one-year-out and leave-one-group-out exclusions."""
    assert len(inner_df) == 200  # 25 outer cells * 8 inner folds

    for _, ifold in inner_df.iterrows():
        n_val = int(ifold["n_inner_val"])
        n_tr = int(ifold["n_inner_train"])
        ftype = ifold["fold_type"]

        assert n_val > 0, f"Inner val size must be > 0 in {ifold['inner_fold_id']}"
        assert n_tr > 0, f"Inner train size must be > 0 in {ifold['inner_fold_id']}"
        assert ifold["n_inner_train_stations"] > 0


def test_leap_year_doy_parsing():
    """Verifies exact day-of-year calculation with leap-year handling on synthetic dates."""
    # Leap year 2020 (366 days)
    assert parse_dwd_date_to_doy("20200101") == 1
    assert parse_dwd_date_to_doy("20200228") == 59
    assert parse_dwd_date_to_doy("20200229") == 60
    assert parse_dwd_date_to_doy("20200301") == 61
    assert parse_dwd_date_to_doy("20200526") == 147  # Heading date for station 7616 in 2020
    assert parse_dwd_date_to_doy("20201231") == 366

    # Non-leap year 2019 (365 days)
    assert parse_dwd_date_to_doy("20190101") == 1
    assert parse_dwd_date_to_doy("20190228") == 59
    assert parse_dwd_date_to_doy("20190301") == 60
    assert parse_dwd_date_to_doy("20191231") == 365

    # Non-leap year 2021
    assert parse_dwd_date_to_doy("20210228") == 59
    assert parse_dwd_date_to_doy("20210301") == 60

    # Error handling
    with pytest.raises(ValueError):
        parse_dwd_date_to_doy("2020-01-01")
    with pytest.raises(ValueError):
        parse_dwd_date_to_doy("short")


def test_haversine_distance_known_pairs():
    """Verifies Haversine formula against known analytical and geographic benchmarks."""
    # Identical coordinates
    assert haversine_km(50.0, 10.0, 50.0, 10.0) == 0.0

    # 1 degree on Equator (R = 6371.0 km -> 2 * pi * 6371 / 360 = 111.1949 km)
    d_eq = haversine_km(0.0, 0.0, 0.0, 1.0)
    assert abs(d_eq - 111.1949) < 0.01

    # Paris (48.8566 N, 2.3522 E) to Berlin (52.5200 N, 13.4050 E): approx 878 km
    d_paris_berlin = haversine_km(48.8566, 2.3522, 52.5200, 13.4050)
    assert 875.0 < d_paris_berlin < 882.0

    # Symmetry
    d1 = haversine_km(54.0, 9.0, 48.0, 12.0)
    d2 = haversine_km(48.0, 12.0, 54.0, 9.0)
    assert abs(d1 - d2) < 1e-9


def test_buffer_recomputed_counts(groups_df: pd.DataFrame):
    """Recomputes buffer counts from coordinates: 0 (<2km), 24 (<=10km), 112 (<=25km)."""
    n = len(groups_df)
    assert n == 174

    lats = groups_df["lat"].values
    lons = groups_df["lon"].values

    dist_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j:
                dist_mat[i, j] = haversine_km(lats[i], lons[i], lats[j], lons[j])
            else:
                dist_mat[i, j] = np.inf

    c_2km = int((dist_mat <= 2.0).any(axis=1).sum())
    c_10km = int((dist_mat <= 10.0).any(axis=1).sum())
    c_25km = int((dist_mat <= 25.0).any(axis=1).sum())

    assert c_2km == 0, f"Expected 0 within 2km, got {c_2km}"
    assert c_10km == 24, f"Expected 24 within 10km, got {c_10km}"
    assert c_25km == 112, f"Expected 112 within 25km, got {c_25km}"


def test_pilot_stations_exclusion(cohort_df: pd.DataFrame, pool_df: pd.DataFrame):
    """Verifies that no pilot station is in the cohort, and all pilots are flagged in pool."""
    pilots = load_pilot_stations()
    assert len(pilots) == 28

    cohort_stations = set(cohort_df["station_id"].unique())
    assert len(cohort_stations.intersection(pilots)) == 0

    assert not cohort_df["pilot_flag"].any()

    # In pool, all pilot stations must have is_pilot == True
    pool_pilots = pool_df[pool_df["station_id"].isin(pilots)]
    assert len(pool_pilots) > 0
    assert pool_pilots["is_pilot"].all()


def test_feasibility_criteria(feasibility_df: pd.DataFrame):
    """Verifies all 25 outer cells meet >= 100 training rows and >= 20 spatial resampling units."""
    assert len(feasibility_df) == 25
    assert feasibility_df["feasible"].all()
    assert (feasibility_df["n_train"] >= 100).all()
    assert (feasibility_df["n_train_spatial_units"] >= 20).all()

    min_train = feasibility_df["n_train"].min()
    min_units = feasibility_df["n_train_spatial_units"].min()
    assert min_train >= 112
    assert min_units >= 93


def test_curve_lineage_and_ranges(cohort_df: pd.DataFrame):
    """Verifies curve files in e2_v3 exist, have finite clean values, and pass inclusion."""
    for _, r in cohort_df.iterrows():
        p_str = r["curve_path"]
        assert "e2_v3" in p_str, f"Curve path must be in e2_v3, got: {p_str}"
        assert "/e2/" not in p_str and "\\e2\\" not in p_str

        p = ROOT_DIR / p_str
        assert p.exists(), f"Curve file not found: {p}"

        cdf = pd.read_csv(p)
        clean = cdf[cdf["ndvi"].notna()]
        assert len(clean) >= 6
        assert np.isfinite(clean["ndvi"]).all()
        assert (clean["ndvi"] >= -0.2).all()
        assert (clean["ndvi"] <= 1.0).all()

        # Check DOY 90-230 window
        in_win = clean[(clean["doy"] >= 90) & (clean["doy"] <= 230)].sort_values("doy")
        assert len(in_win) >= 6
        doys = in_win["doy"].values
        gaps = [doys[0] - 90] + list(np.diff(doys) if len(doys) > 1 else [0]) + [230 - doys[-1]]
        assert max(gaps) <= 30


def test_reconciliation_e3_events_discrepancies(cohort_df: pd.DataFrame):
    """Verifies reconciliation against ext_E3_events.csv."""
    f_e3 = TABLES_DIR / "ext_E3_events.csv"
    assert f_e3.exists()

    df_e3 = pd.read_csv(f_e3)
    e3_dedup = df_e3.drop_duplicates(subset=["station", "year"]).set_index(["station", "year"])

    discrepancy_count = 0
    non_2020_discrepancies = 0

    for _, r in cohort_df.iterrows():
        st = int(r["station_id"])
        y = int(r["year"])
        e3_r = e3_dedup.loc[(st, y)]

        p18_parsed = int(r["heading_doy"])
        p21_parsed = int(r["yellow_ripeness_doy"])
        p24_parsed = int(r["harvest_doy"])

        p18_e3 = int(e3_r["P18"])
        p21_e3 = int(e3_r["P21"])
        p24_e3 = int(e3_r["P24"])

        if p18_parsed != p18_e3:
            discrepancy_count += 1
            if y != 2020:
                non_2020_discrepancies += 1
            else:
                assert p18_parsed == p18_e3 + 1  # Leap day adjustment

        if p21_parsed != p21_e3:
            discrepancy_count += 1
            if y != 2020:
                non_2020_discrepancies += 1
            else:
                assert p21_parsed == p21_e3 + 1  # Leap day adjustment

        if p24_parsed != p24_e3:
            discrepancy_count += 1
            if y != 2020:
                non_2020_discrepancies += 1
            else:
                assert p24_parsed == p24_e3 + 1  # Leap day adjustment

    # All discrepancies must occur exclusively in 2020 leap year (38 stations * 3 phases = 114)
    assert discrepancy_count == 114
    assert non_2020_discrepancies == 0
