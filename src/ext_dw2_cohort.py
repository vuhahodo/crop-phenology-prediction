"""src/ext_dw2_cohort.py — Cohort and background pool builder for Job DW2 (Stage 1).

Bound by ops/prereg_DW2.md (sha256 in ops/prereg_DW2.sha) and ops/tasks/T-DW2B.md.
No network access; no software installs; new files only.
Builds:
  - results/tables/ext_DW2_cohort.csv
  - results/tables/ext_DW2_background_pool.csv
  - results/tables/ext_DW2_feasibility.csv
"""
from __future__ import annotations

import datetime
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

DWD_DIR = ROOT_DIR / "data" / "external" / "dwd"
DW2_S2_DIR = ROOT_DIR / "data" / "external" / "s2" / "dw2_v3"
DW2_STATUS_CSV = ROOT_DIR / "data" / "external" / "s2" / "dw2_status_v3.csv"
DW2_SAMPLE_CSV = DWD_DIR / "dw2_sample.csv"
DW2_ORDER_CSV = DWD_DIR / "dw2_order.csv"
DW2_RESERVE_CSV = DWD_DIR / "dw2_reserve.csv"
INCLUSION_CSV = ROOT_DIR / "ops" / "DW2_inclusion.csv"
DW1_COHORT_CSV = ROOT_DIR / "results" / "tables" / "ext_DW1_cohort.csv"

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
OPS_DW2_DIR = OPS_DIR / "DW2"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
OPS_DW2_DIR.mkdir(parents=True, exist_ok=True)


def parse_dwd_date_to_doy(date_str: str) -> int:
    """Parses DWD Eintrittsdatum YYYYMMDD with exact leap-year calendar handling."""
    s = str(date_str).strip()
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"Invalid DWD date format: '{date_str}'")
    year = int(s[:4])
    month = int(s[4:6])
    day = int(s[6:8])
    dt = datetime.date(year, month, day)
    return dt.timetuple().tm_yday


def load_pilot_stations() -> Set[int]:
    """Loads all pilot stations from e0b_sample.csv and ext_dwd_s2.py."""
    f_pilot = DWD_DIR / "e0b_sample.csv"
    pilots: Set[int] = set()
    if f_pilot.exists():
        df_p = pd.read_csv(f_pilot)
        pilots.update(df_p["station_id"].astype(int).unique())
    pilots.update({7521, 8752, 10953, 12162, 13041})
    return pilots


def load_station_metadata() -> Dict[int, Dict[str, Any]]:
    """Loads station coordinates, elevation, name, and federal state from DWD metadata."""
    f_meta = DWD_DIR / "PH_Beschreibung_Phaenologie_Stationen_Jahresmelder.txt"
    meta = pd.read_csv(f_meta, sep=";", encoding="latin1", dtype=str, skipinitialspace=True)
    meta.columns = [c.strip() for c in meta.columns]
    meta["station_id"] = meta["Stations_id"].str.strip().astype(int)
    meta["lat"] = meta["geograph.Breite"].str.strip().astype(float)
    meta["lon"] = meta["geograph.Laenge"].str.strip().astype(float)
    meta["elevation"] = pd.to_numeric(meta["Stationshoehe"].str.strip(), errors="coerce")
    meta["station_name"] = meta["Stationsname"].str.strip()
    meta["state"] = meta["Bundesland"].str.strip()
    meta_dedup = meta.drop_duplicates(subset=["station_id"], keep="last").set_index("station_id")
    return meta_dedup.to_dict(orient="index")


def load_dwd_observations_2018_2022() -> pd.DataFrame:
    """Loads deduplicated DWD winter-wheat observations for 2018-2022."""
    f_hist = DWD_DIR / "PH_Jahresmelder_Landwirtschaft_Kulturpflanze_Winterweizen_1925_2024_hist.txt"
    f_akt = DWD_DIR / "PH_Jahresmelder_Landwirtschaft_Kulturpflanze_Winterweizen_akt.txt"

    obs_list = []
    for fn in [f_hist, f_akt]:
        for chunk in pd.read_csv(fn, sep=";", dtype=str, skipinitialspace=True, chunksize=100000):
            chunk.columns = [c.strip() for c in chunk.columns]
            y = pd.to_numeric(chunk["Referenzjahr"].str.strip(), errors="coerce")
            m = (y >= 2018) & (y <= 2022)
            if m.any():
                obs_list.append(chunk[m].copy())

    df_obs = pd.concat(obs_list, ignore_index=True)
    df_obs["station_id"] = df_obs["Stations_id"].str.strip().astype(int)
    df_obs["year"] = df_obs["Referenzjahr"].str.strip().astype(int)
    df_obs["phase_id"] = df_obs["Phase_id"].str.strip().astype(int)
    df_obs["qb"] = df_obs["Eintrittsdatum_QB"].str.strip()
    df_obs["qn"] = df_obs["Qualitaetsniveau"].str.strip().astype(int)
    df_obs["jultag"] = pd.to_numeric(df_obs["Jultag"].str.strip(), errors="coerce")
    df_obs["date_str"] = df_obs["Eintrittsdatum"].str.strip()

    df_obs = df_obs.drop_duplicates(subset=["station_id", "year", "phase_id"], keep="last")
    return df_obs


def evaluate_curve_inclusion(curve_path: pathlib.Path, mask_pixels: int) -> Tuple[bool, str, int, int]:
    """Evaluates the frozen inclusion rule on an extracted Sentinel-2 NDVI curve.

    Inclusion criteria:
      1. mask_pixels >= 50
      2. clean dates in DOY [90, 230] >= 6
      3. max gap between clean dates in DOY [90, 230] <= 30
    """
    if mask_pixels < 50:
        return False, "insufficient_mask_pixels", 0, 140

    if not curve_path.exists():
        return False, "curve_missing", 0, 140

    cdf = pd.read_csv(curve_path)
    clean_obs = cdf[cdf["ndvi"].notna()]
    in_win = clean_obs[(clean_obs["doy"] >= 90) & (clean_obs["doy"] <= 230)].sort_values("doy")
    n_clean = len(in_win)

    if n_clean == 0:
        return False, "no_clean_in_window", 0, 140

    doys = in_win["doy"].values
    gaps = [doys[0] - 90] + list(np.diff(doys) if len(doys) > 1 else [0]) + [230 - doys[-1]]
    max_gap = int(max(gaps))

    if n_clean < 6:
        return False, "few_clean_dates", n_clean, max_gap
    if max_gap > 30:
        return False, "large_doy_gap", n_clean, max_gap

    return True, "included", n_clean, max_gap


def load_or_build_inclusion_table() -> Tuple[pd.DataFrame, bool]:
    """Loads ops/DW2_inclusion.csv if finalized, or builds interim inclusion from dw2_status_v3.csv and curves."""
    if INCLUSION_CSV.exists():
        df_inc = pd.read_csv(INCLUSION_CSV)
        # Verify whether all 720 rows are evaluated
        is_final = len(df_inc) == 720
        return df_inc, is_final

    # Interim fallback from dw2_status_v3.csv and curve files
    if not DW2_STATUS_CSV.exists():
        raise FileNotFoundError(f"Neither {INCLUSION_CSV} nor {DW2_STATUS_CSV} exists!")

    status_df = pd.read_csv(DW2_STATUS_CSV)
    order_df = pd.read_csv(DW2_ORDER_CSV)

    rows = []
    for _, r in status_df.iterrows():
        st = int(r["station"])
        yr = int(r["year"])
        mp = int(r["mask_pixels"])
        st_status = str(r["status"])

        cpath = DW2_S2_DIR / f"{st}_{yr}.csv"
        if st_status == "ok" and cpath.exists():
            inc, reason, n_c, m_gap = evaluate_curve_inclusion(cpath, mp)
        else:
            inc = False
            reason = str(r.get("reason", "excluded"))
            n_c = 0
            m_gap = 140

        rows.append({
            "station": st,
            "year": yr,
            "status": st_status,
            "reason": reason,
            "mask_pixels": mp,
            "n_dates": int(r.get("n_dates", 0)),
            "n_clean": int(r.get("n_clean", 0)),
            "included": inc,
            "n_clean_90_230": n_c,
            "max_gap_90_230": m_gap,
        })

    df_inc = pd.DataFrame(rows)
    is_final = len(df_inc) == len(order_df)
    return df_inc, is_final


def build_cohort_table() -> Tuple[pd.DataFrame, Dict[str, Any], bool]:
    """Builds ext_DW2_cohort.csv from inclusion table, dw2_sample.csv, and raw DWD observations."""
    df_inc, is_final = load_or_build_inclusion_table()
    sample_df = pd.read_csv(DW2_SAMPLE_CSV)
    meta_dict = load_station_metadata()
    pilot_set = load_pilot_stations()
    df_obs = load_dwd_observations_2018_2022()

    # Included rows only
    inc_rows = df_inc[df_inc["included"] == True].copy()
    inc_keys = set(zip(inc_rows["station"].astype(int), inc_rows["year"].astype(int)))

    cohort_rows = []
    for _, r in sample_df.iterrows():
        st = int(r["station_id"])
        y = int(r["year"])
        if (st, y) not in inc_keys:
            continue

        m = meta_dict.get(st, {})
        lat = float(m.get("lat", r.get("lat", np.nan)))
        lon = float(m.get("lon", r.get("lon", np.nan)))
        elevation = float(m.get("elevation", r.get("elev", np.nan)))
        station_name = str(m.get("station_name", r.get("name", "")))
        state = str(m.get("state", r.get("state", "")))

        curve_file = DW2_S2_DIR / f"{st}_{y}.csv"
        if not curve_file.exists():
            continue

        with open(curve_file, "rb") as cf:
            curve_sha256 = hashlib.sha256(cf.read()).hexdigest()

        # DWD observation lookup for target dates
        obs_sub = df_obs[(df_obs["station_id"] == st) & (df_obs["year"] == y)]
        phase_map = dict(zip(obs_sub["phase_id"], obs_sub["date_str"]))
        qb_map = dict(zip(obs_sub["phase_id"], obs_sub["qb"]))
        qn_map = dict(zip(obs_sub["phase_id"], obs_sub["qn"]))

        heading_doy = parse_dwd_date_to_doy(phase_map[18]) if 18 in phase_map else float(r.get("p18_doy", np.nan))
        yellow_ripeness_doy = parse_dwd_date_to_doy(phase_map[21]) if 21 in phase_map else float(r.get("p21_doy", np.nan))
        harvest_doy = parse_dwd_date_to_doy(phase_map[24]) if 24 in phase_map else float(r.get("p24_doy", np.nan))
        stem_elongation_doy = parse_dwd_date_to_doy(phase_map[15]) if 15 in phase_map else float(r.get("p15_doy", np.nan))

        date_heading = phase_map.get(18, "")
        date_yellow_ripeness = phase_map.get(21, "")
        date_harvest = phase_map.get(24, "")

        cohort_rows.append({
            "station_id": st,
            "year": y,
            "station_name": station_name,
            "state": state,
            "lat": lat,
            "lon": lon,
            "elevation": elevation,
            "heading_doy": heading_doy,
            "yellow_ripeness_doy": yellow_ripeness_doy,
            "harvest_doy": harvest_doy,
            "stem_elongation_doy": stem_elongation_doy,
            "date_heading": date_heading,
            "date_yellow_ripeness": date_yellow_ripeness,
            "date_harvest": date_harvest,
            "quality_level_heading": qn_map.get(18, 10),
            "quality_byte_heading": qb_map.get(18, "1"),
            "quality_byte_yellow_ripeness": qb_map.get(21, "1"),
            "quality_byte_harvest": qb_map.get(24, "1"),
            "curve_path": f"data/external/s2/dw2_v3/{st}_{y}.csv",
            "curve_sha256": curve_sha256,
            "crop_mask_year": y,
            "crop_mask_classes": "1101,1102,1103 (Winterweizen, Wintergerste, Winterroggen)",
            "pilot_flag": False,
        })

    df_cohort = pd.DataFrame(cohort_rows)
    if len(df_cohort) > 0:
        # Spatial grouping via KMeans k=5 on EPSG:3035 coordinates
        trans = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
        st_uniq = df_cohort.groupby("station_id").agg({"lat": "first", "lon": "first"}).reset_index()
        x, y = trans.transform(st_uniq["lon"].values, st_uniq["lat"].values)
        km = KMeans(n_clusters=5, random_state=42, n_init=20)
        st_uniq["spatial_group"] = km.fit_predict(np.column_stack([x, y]))
        st_grp_map = dict(zip(st_uniq["station_id"], st_uniq["spatial_group"]))
        df_cohort["spatial_group"] = df_cohort["station_id"].map(st_grp_map)
        df_cohort = df_cohort.sort_values(["station_id", "year"]).reset_index(drop=True)
    else:
        df_cohort["spatial_group"] = []

    recon = {
        "cohort_rows": len(df_cohort),
        "distinct_stations": df_cohort["station_id"].nunique() if len(df_cohort) > 0 else 0,
        "per_year_counts": df_cohort["year"].value_counts().sort_index().to_dict() if len(df_cohort) > 0 else {},
        "is_final": is_final,
    }
    return df_cohort, recon, is_final


def build_background_pool_table(cohort_keys: Set[Tuple[int, int]]) -> pd.DataFrame:
    """Builds ext_DW2_background_pool.csv from local DWD 2018-2022 winter-wheat archive."""
    meta_dict = load_station_metadata()
    pilot_set = load_pilot_stations()
    df_obs = load_dwd_observations_2018_2022()

    clean_obs = df_obs[df_obs["qb"].isin(["1", "2", "3"])].copy()

    pool_rows = []
    for (st, y), grp in clean_obs.groupby(["station_id", "year"]):
        phases = set(grp["phase_id"])
        if {18, 21, 24}.issubset(phases):
            p18_sub = grp[grp["phase_id"] == 18].iloc[0]
            p21_sub = grp[grp["phase_id"] == 21].iloc[0]
            p24_sub = grp[grp["phase_id"] == 24].iloc[0]

            p18_doy = parse_dwd_date_to_doy(p18_sub["date_str"])
            p21_doy = parse_dwd_date_to_doy(p21_sub["date_str"])
            p24_doy = parse_dwd_date_to_doy(p24_sub["date_str"])

            p15_doy = np.nan
            if 15 in phases:
                p15_sub = grp[grp["phase_id"] == 15].iloc[0]
                p15_doy = parse_dwd_date_to_doy(p15_sub["date_str"])

            m = meta_dict.get(st, {})
            pool_rows.append({
                "station_id": st,
                "year": y,
                "station_name": m.get("station_name", ""),
                "state": m.get("state", ""),
                "lat": m.get("lat", np.nan),
                "lon": m.get("lon", np.nan),
                "elevation": m.get("elevation", np.nan),
                "heading_doy": p18_doy,
                "yellow_ripeness_doy": p21_doy,
                "harvest_doy": p24_doy,
                "stem_elongation_doy": p15_doy,
                "quality_level": int(p18_sub["qn"]),
                "quality_byte_heading": p18_sub["qb"],
                "quality_byte_yellow_ripeness": p21_sub["qb"],
                "quality_byte_harvest": p24_sub["qb"],
                "in_cohort": (st, y) in cohort_keys,
                "is_pilot": st in pilot_set,
            })

    df_pool = pd.DataFrame(pool_rows)
    df_pool = df_pool.sort_values(["station_id", "year"]).reset_index(drop=True)
    return df_pool


def build_feasibility_table(df_cohort: pd.DataFrame, is_final: bool) -> pd.DataFrame:
    """Builds ext_DW2_feasibility.csv recording station overlap and prereg section 1 rule."""
    sample_df = pd.read_csv(DW2_SAMPLE_CSV)

    dw1_stations = set()
    if DW1_COHORT_CSV.exists():
        df_dw1 = pd.read_csv(DW1_COHORT_CSV)
        dw1_stations = set(df_dw1["station_id"].unique())

    cohort_stations = set(df_cohort["station_id"].unique()) if len(df_cohort) > 0 else set()
    sample_stations = set(sample_df["station_id"].unique())

    overlap_cohort_dw1 = len(cohort_stations.intersection(dw1_stations))
    overlap_sample_dw1 = len(sample_stations.intersection(dw1_stations))

    per_year = df_cohort["year"].value_counts().sort_index().to_dict() if len(df_cohort) > 0 else {}
    n_total = len(df_cohort)
    years = [2018, 2019, 2020, 2021, 2022]
    all_years_ge_40 = all(per_year.get(y, 0) >= 40 for y in years) if len(per_year) > 0 else False
    feasibility_rule_pass = (n_total >= 300) and all_years_ge_40

    st_counts = df_cohort["station_id"].value_counts() if len(df_cohort) > 0 else pd.Series(dtype=int)
    repeated_stations = int((st_counts > 1).sum())

    feas_data = [{
        "status": "FINAL" if is_final else "INTERIM",
        "total_cohort_rows": n_total,
        "n_2018": per_year.get(2018, 0),
        "n_2019": per_year.get(2019, 0),
        "n_2020": per_year.get(2020, 0),
        "n_2021": per_year.get(2021, 0),
        "n_2022": per_year.get(2022, 0),
        "distinct_cohort_stations": len(cohort_stations),
        "repeated_cohort_stations": repeated_stations,
        "overlap_cohort_with_dw1_stations": overlap_cohort_dw1,
        "total_dw1_stations": len(dw1_stations),
        "total_sample_stations": len(sample_stations),
        "overlap_sample_with_dw1_stations": overlap_sample_dw1,
        "min_total_required": 300,
        "min_per_year_required": 40,
        "feasibility_rule_pass": feasibility_rule_pass,
    }]
    return pd.DataFrame(feas_data)


def main():
    print("=== Step 1: Building DW2 Cohort Table ===")
    df_cohort, recon, is_final = build_cohort_table()
    out_cohort = TABLES_DIR / "ext_DW2_cohort.csv"
    df_cohort.to_csv(out_cohort, index=False)
    print(f"Saved {out_cohort} ({len(df_cohort)} rows, is_final: {is_final})")

    cohort_keys = set(zip(df_cohort["station_id"], df_cohort["year"])) if len(df_cohort) > 0 else set()

    print("\n=== Step 2: Building DW2 Background Pool Table ===")
    df_pool = build_background_pool_table(cohort_keys)
    out_pool = TABLES_DIR / "ext_DW2_background_pool.csv"
    df_pool.to_csv(out_pool, index=False)
    print(f"Saved {out_pool} ({len(df_pool)} rows)")

    print("\n=== Step 3: Building DW2 Feasibility Table ===")
    df_feas = build_feasibility_table(df_cohort, is_final)
    out_feas = TABLES_DIR / "ext_DW2_feasibility.csv"
    df_feas.to_csv(out_feas, index=False)
    print(f"Saved {out_feas}")
    print(df_feas.to_string(index=False))


if __name__ == "__main__":
    main()
