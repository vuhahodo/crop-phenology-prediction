"""src/ext_dw7_features.py - Label-blind decision-date feature table for DW7.

Implements feature extraction according to prereg_DW7 (v2) sections 1 and 3:
- Decision dates tau in {90, 105, 120, 135}.
- Strict availability rule: raw observations with day > tau are removed BEFORE
  quality screening, de-duplication, grid construction, interpolation, etc.
- NDVI(tau): 5-day grid from origin 61, step 5, <= tau. Linear interpolation, no
  extrapolation, complete 15-day windows whose last day <= tau. Window mean averages
  all scheduled grid points (NaN if any missing).
- Temperature(tau): DWD daily TMK with DW4 quality rule (QN_4 in {3, 7, 8, 9, 10}),
  rebuilt directly without gap-filling interpolation. Strict NaN propagation across support.
- Output: results/tables/ext_DW7_features.csv (label-blind: NO target columns).
"""
from __future__ import annotations

import glob
import io
import pathlib
import pickle
import zipfile
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "external"
WEATHER_DIR = DATA_DIR / "weather"
RAW_WEATHER_DIR = WEATHER_DIR / "raw"
TABLES_DIR = ROOT / "results" / "tables"

TAU_VALUES = [90, 105, 120, 135]
NDVI_WINDOWS = [
    (61, 75, "ndvi_61_75"),
    (76, 90, "ndvi_76_90"),
    (91, 105, "ndvi_91_105"),
    (106, 120, "ndvi_106_120"),
    (121, 135, "ndvi_121_135"),
]


def verify_daily_tmk_pkl(sample_cids: Optional[List[int]] = None) -> Dict[str, Union[bool, int, List[dict]]]:
    """Verification step (T-DW7): checks daily_tmk_2018_2022.pkl against raw zips.
    
    Verifies whether the existing pickle file contains quality-screened values with
    missing days as NaN or if gap filling (interpolation) was applied.
    """
    pkl_path = WEATHER_DIR / "daily_tmk_2018_2022.pkl"
    with open(pkl_path, "rb") as f:
        pkl_data = pickle.load(f)
        
    if sample_cids is None:
        # Check first 10 climate stations from pickle keys
        sample_cids = list(pkl_data.keys())[:10]
        
    results = []
    has_gap_filling = False
    
    for cid in sample_cids:
        out = {}
        for pat, tag in ((f"tageswerte_KL_{cid:05d}_*_hist.zip", "h"), (f"tageswerte_KL_{cid:05d}_akt.zip", "r")):
            for z in glob.glob(str(RAW_WEATHER_DIR / pat)):
                with zipfile.ZipFile(z) as zf:
                    n = [x for x in zf.namelist() if x.startswith("produkt")][0]
                    d = pd.read_csv(io.StringIO(zf.read(n).decode("latin1")), sep=";", skipinitialspace=True)
                    d.columns = [c.strip() for c in d.columns]
                    d["date"] = pd.to_datetime(d["MESS_DATUM"].astype(str), format="%Y%m%d")
                    ok = (d["TMK"] != -999) & d["QN_4"].isin([3, 7, 8, 9, 10])
                    d = d[ok & (d["date"] >= "2018-01-01") & (d["date"] <= "2022-12-31")]
                    out[tag] = pd.Series(d["TMK"].values, index=pd.DatetimeIndex(d["date"].values))
        s_raw = pd.Series(dtype=float)
        if "h" in out:
            s_raw = out["h"]
        if "r" in out:
            s_raw = pd.concat([s_raw[~s_raw.index.isin(out["r"].index)], out["r"]])
        s_raw = s_raw[~s_raw.index.duplicated(keep="last")].reindex(pd.date_range("2018-01-01", "2022-12-31"))
        
        s_pkl = pkl_data.get(cid, pd.Series(dtype=float))
        interp_count = int((s_raw.isna() & s_pkl.notna()).sum())
        if interp_count > 0:
            has_gap_filling = True
            
        results.append({
            "climate_station_id": cid,
            "raw_missing_days": int(s_raw.isna().sum()),
            "pkl_missing_days": int(s_pkl.isna().sum()),
            "interpolated_days": interp_count,
        })
        
    return {
        "has_gap_filling": has_gap_filling,
        "sample_results": results,
    }


def load_climate_series_raw(cid: int) -> pd.Series:
    """Builds daily TMK for climate station cid from raw zips without gap filling.
    
    Implements prereg_DW7 section 1 Temperature(tau):
    - Quality rule: TMK != -999 and QN_4 in {3, 7, 8, 9, 10}.
    - Recent overrides historical.
    - Missing days remain NaN (NO gap-filling interpolation).
    """
    out = {}
    for pat, tag in ((f"tageswerte_KL_{cid:05d}_*_hist.zip", "h"), (f"tageswerte_KL_{cid:05d}_akt.zip", "r")):
        for z in glob.glob(str(RAW_WEATHER_DIR / pat)):
            with zipfile.ZipFile(z) as zf:
                n = [x for x in zf.namelist() if x.startswith("produkt")][0]
                d = pd.read_csv(io.StringIO(zf.read(n).decode("latin1")), sep=";", skipinitialspace=True)
                d.columns = [c.strip() for c in d.columns]
                d["date"] = pd.to_datetime(d["MESS_DATUM"].astype(str), format="%Y%m%d")
                ok = (d["TMK"] != -999) & d["QN_4"].isin([3, 7, 8, 9, 10])
                d = d[ok & (d["date"] >= "2018-01-01") & (d["date"] <= "2022-12-31")]
                out[tag] = pd.Series(d["TMK"].values, index=pd.DatetimeIndex(d["date"].values))
    s = pd.Series(dtype=float)
    if "h" in out:
        s = out["h"]
    if "r" in out:
        s = pd.concat([s[~s.index.isin(out["r"].index)], out["r"]])
    s = s[~s.index.duplicated(keep="last")].reindex(pd.date_range("2018-01-01", "2022-12-31"))
    return s


def compute_temperature_tau_features(
    daily_tmk_year: pd.Series,
    tau: int,
) -> Dict[str, float]:
    """Computes Temperature(tau) features from a 1-year daily TMK series.
    
    Implements prereg_DW7 section 1 Temperature(tau):
    - G(tau), G(tau-30), G(tau-60): degC-days base 0 summed from DOY 1 to horizon.
    - 30-day mean TMK over [tau-29, tau].
    - 30-day mean TMK over [tau-59, tau-30].
    - Strict support rule: any missing contributing day in the support makes that feature NaN.
    """
    # Daily TMK for the year is expected to have DatetimeIndex from Jan 1 to Dec 31
    # Day 1 is index 0, Day d is index d-1
    # Slice :tau covers days 1..tau
    vals_tau = daily_tmk_year.iloc[:tau].values.astype(float)
    
    # 1. G(tau)
    if len(vals_tau) < tau or np.isnan(vals_tau).any():
        g_tau = np.nan
    else:
        g_tau = float(np.maximum(vals_tau, 0.0).sum())
        
    # 2. G(tau-30)
    tau_30 = tau - 30
    vals_tau_30 = daily_tmk_year.iloc[:tau_30].values.astype(float)
    if len(vals_tau_30) < tau_30 or np.isnan(vals_tau_30).any():
        g_tau_minus_30 = np.nan
    else:
        g_tau_minus_30 = float(np.maximum(vals_tau_30, 0.0).sum())
        
    # 3. G(tau-60)
    tau_60 = tau - 60
    vals_tau_60 = daily_tmk_year.iloc[:tau_60].values.astype(float)
    if len(vals_tau_60) < tau_60 or np.isnan(vals_tau_60).any():
        g_tau_minus_60 = np.nan
    else:
        g_tau_minus_60 = float(np.maximum(vals_tau_60, 0.0).sum())
        
    # 4. 30-day mean over [tau-29, tau] (inclusive: 30 days)
    # in 0-indexed iloc, days tau-29..tau are [tau-30 : tau]
    vals_w1 = daily_tmk_year.iloc[tau - 30 : tau].values.astype(float)
    if len(vals_w1) < 30 or np.isnan(vals_w1).any():
        tmk_mean_tau_29_tau = np.nan
    else:
        tmk_mean_tau_29_tau = float(np.mean(vals_w1))
        
    # 5. 30-day mean over [tau-59, tau-30] (inclusive: 30 days)
    # in 0-indexed iloc, days tau-59..tau-30 are [tau-60 : tau-30]
    vals_w2 = daily_tmk_year.iloc[tau - 60 : tau - 30].values.astype(float)
    if len(vals_w2) < 30 or np.isnan(vals_w2).any():
        tmk_mean_tau_59_tau_30 = np.nan
    else:
        tmk_mean_tau_59_tau_30 = float(np.mean(vals_w2))
        
    return {
        "G_tau": g_tau,
        "G_tau_minus_30": g_tau_minus_30,
        "G_tau_minus_60": g_tau_minus_60,
        "tmk_mean_tau_29_tau": tmk_mean_tau_29_tau,
        "tmk_mean_tau_59_tau_30": tmk_mean_tau_59_tau_30,
    }


def extract_ndvi_tau_features(
    raw_curve_source: Union[pathlib.Path, str, pd.DataFrame],
    tau: int,
) -> Dict[str, float]:
    """Extracts NDVI(tau) features enforcing the frozen availability rule.
    
    Implements prereg_DW7 section 1 NDVI(tau):
    - Strict availability rule: EVERY observation with day > tau is removed
      from raw observations BEFORE quality screening, de-duplication, interpolation,
      grid construction, etc.
    - De-duplication: duplicate dates aggregated by the mean.
    - 5-day grid: DOY 61, 66, ... <= tau (origin 61, step 5).
    - No extrapolation: grid points before first or after last retained observation are NaN.
    - Linear interpolation on grid <= tau. No smoothing, no derivatives.
    - 15-day complete windows [61-75], [76-90], [91-105], [106-120], [121-135] whose last day <= tau.
    - Window mean averages all scheduled grid points (exactly 3 points per window).
      NaN if any scheduled point is missing.
    - Windows whose last day > tau evaluate to NaN.
    """
    if isinstance(raw_curve_source, pd.DataFrame):
        df_raw = raw_curve_source.copy()
    else:
        df_raw = pd.read_csv(raw_curve_source)
        
    # Frozen availability rule: filter day <= tau BEFORE anything else
    raw_retained = df_raw[df_raw["doy"] <= tau].copy()
    
    # Quality screening: keep valid ndvi
    clean = raw_retained[raw_retained["ndvi"].notna()].copy()
    
    # Initialize all window features to NaN
    features = {name: np.nan for _, _, name in NDVI_WINDOWS}
    
    if len(clean) == 0:
        return features
        
    # De-duplication
    clean_agg = clean.groupby("doy")["ndvi"].mean().reset_index()
    obs_doys = clean_agg["doy"].values.astype(float)
    obs_ndvi = clean_agg["ndvi"].values.astype(float)
    
    min_d, max_d = float(obs_doys.min()), float(obs_doys.max())
    
    # 5-day grid DOY 61, 66, ... <= tau
    grid_doys = np.arange(61, tau + 1, 5)
    y_grid = np.full(len(grid_doys), np.nan, dtype=float)
    
    # Valid interpolation range: no extrapolation at either boundary
    valid_mask = (grid_doys >= min_d) & (grid_doys <= max_d)
    if valid_mask.any():
        y_grid[valid_mask] = np.interp(grid_doys[valid_mask], obs_doys, obs_ndvi)
        
    # Compute 15-day complete windows whose last day <= tau
    for d_start, d_end, feat_name in NDVI_WINDOWS:
        if d_end > tau:
            # Window not scheduled at decision date tau
            features[feat_name] = np.nan
            continue
            
        # Scheduled grid points for window [d_start, d_end]
        # With origin 61 and step 5, every 15-day window contains exactly 3 scheduled points:
        # e.g. [61, 75] -> 61, 66, 71; [76, 90] -> 76, 81, 86; etc.
        sched_mask = (grid_doys >= d_start) & (grid_doys <= d_end)
        w_vals = y_grid[sched_mask]
        
        # Must have exactly 3 scheduled points and none can be NaN
        if len(w_vals) == 3 and not np.isnan(w_vals).any():
            features[feat_name] = float(np.mean(w_vals))
        else:
            features[feat_name] = np.nan
            
    return features


def build_dw7_features() -> pd.DataFrame:
    """Builds the label-blind decision-date feature table ext_DW7_features.csv."""
    cohort_path = TABLES_DIR / "ext_DW2_cohort.csv"
    station_map_path = TABLES_DIR / "ext_DW4_station_map.csv"
    out_path = TABLES_DIR / "ext_DW7_features.csv"
    
    cohort = pd.read_csv(cohort_path)
    smap = pd.read_csv(station_map_path)
    
    # Station map mapping
    # Note: Station 8430 in full pool had distance > 30 km; in DW2 cohort all stations are <= 30 km
    m = cohort.merge(smap, left_on="station_id", right_on="phenology_station_id", how="left")
    
    # Pre-load un-interpolated daily TMK series for all cohort climate stations
    cids = sorted(m["climate_station_id"].dropna().unique())
    print(f"Loading raw un-interpolated daily TMK for {len(cids)} climate stations...")
    tmk_cache = {}
    for cid in cids:
        tmk_cache[int(cid)] = load_climate_series_raw(int(cid))
        
    rows = []
    
    for r in m.itertuples():
        sid = int(r.station_id)
        yr = int(r.year)
        curve_file = ROOT / r.curve_path
        
        # Climate station info
        has_climate = pd.notna(r.climate_station_id) and (r.distance_km <= 30.0)
        cid = int(r.climate_station_id) if has_climate else None
        
        if has_climate and cid in tmk_cache:
            tmk_full = tmk_cache[cid]
            tmk_yr = tmk_full[tmk_full.index.year == yr]
        else:
            tmk_yr = None
            
        for tau in TAU_VALUES:
            # 1. NDVI features
            ndvi_feats = extract_ndvi_tau_features(curve_file, tau)
            
            # 2. Temperature features
            if tmk_yr is not None:
                temp_feats = compute_temperature_tau_features(tmk_yr, tau)
                # Check if any temperature feature is NaN
                any_temp_nan = any(np.isnan(v) for v in temp_feats.values())
                weather_missing = bool(any_temp_nan)
            else:
                temp_feats = {
                    "G_tau": np.nan,
                    "G_tau_minus_30": np.nan,
                    "G_tau_minus_60": np.nan,
                    "tmk_mean_tau_29_tau": np.nan,
                    "tmk_mean_tau_59_tau_30": np.nan,
                }
                weather_missing = True
                
            row_dict = {
                "station_id": sid,
                "year": yr,
                "tau": tau,
                **ndvi_feats,
                **temp_feats,
                "weather_missing": weather_missing,
            }
            rows.append(row_dict)
            
    df_out = pd.DataFrame(rows)
    
    # Verify label-blindness: NO label or target date columns
    forbidden_cols = [
        "heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy",
        "date_heading", "date_yellow_ripeness", "date_harvest",
        "quality_level_heading", "quality_byte_heading"
    ]
    for c in forbidden_cols:
        assert c not in df_out.columns, f"Label column {c} found in output!"
        
    df_out.to_csv(out_path, index=False)
    print(f"Saved {len(df_out)} rows to {out_path}")
    return df_out


if __name__ == "__main__":
    print("Running TMK pickle verification against raw zips...")
    verif = verify_daily_tmk_pkl()
    print(f"Has gap-filling interpolation: {verif['has_gap_filling']}")
    for res in verif["sample_results"][:5]:
        print(" ", res)
        
    print("\nBuilding ext_DW7_features.csv...")
    df_feats = build_dw7_features()
    print("\nFeature summary:")
    print(df_feats.groupby("tau").agg({
        "weather_missing": "sum",
        "ndvi_61_75": lambda s: s.isna().sum(),
        "G_tau": lambda s: s.isna().sum(),
    }))
