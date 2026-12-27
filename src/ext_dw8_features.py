"""src/ext_dw8_features.py - Lapse-rate corrected weather feature builder (DW8).

Implements feature extraction according to prereg_DW8 (v2) sections 1 and 3:
- Elev diff: Delta_z = elevation(phenology) - elevation(climate) (elev_diff_m).
- Lapse rate: T' = TMK - 0.0065 degC/m * Delta_z, applied per day BEFORE any clipping.
- G'(d) = sum_{j<=d} max(T'_j, 0) for d in {60, 90, 120, 150}.
- Monthly means: Feb, Mar, Apr, May means of T'.
- Photothermal & chill: PT_120, PT_150, CHILL_60 from T' with DW6 definitions
  (chill membership: 0 <= T' < 8).
- Parity mode: flag that bypasses elevation correction entirely, reproducing
  ext_DW4_features_claude.csv and ext_DW6_features.csv to 1e-12.
- Output: results/tables/ext_DW8_features.csv (label-blind: NO target columns).
"""
from __future__ import annotations

import pathlib
import pickle
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
WEATHER_DIR = ROOT / "data" / "external" / "weather"

W_COLS = ["G_60", "G_90", "G_120", "G_150", "tmk_mean_feb", "tmk_mean_mar", "tmk_mean_apr", "tmk_mean_may"]
X_COLS = ["PT_120", "PT_150", "CHILL_60"]
ALL_FEATURE_COLS = W_COLS + X_COLS


def daylength(lat_deg: float, doy: np.ndarray) -> np.ndarray:
    """Astronomical daylength in hours for a given latitude and day-of-year array (DW6 convention)."""
    phi = np.radians(lat_deg)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    x = np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0)
    return 24.0 / np.pi * np.arccos(x)


def compute_lapse_corrected_features(
    tmk_year_values: np.ndarray,
    dates_idx: pd.DatetimeIndex,
    elev_diff_m: Optional[float],
    lat_deg: float,
    bypass_elevation: bool = False,
) -> Tuple[Dict[str, float], bool]:
    """Computes lapse-rate corrected weather features for a single station-year.
    
    Implements prereg_DW8 section 1:
    - Delta_z = elev_diff_m.
    - If bypass_elevation is True, Delta_z is treated as 0.0 (parity mode).
    - If elev_diff_m is NaN/None and not bypass_elevation, delta_z_missing is True
      and all features evaluate to NaN.
    - T' = TMK - 0.0065 * Delta_z per day before clipping.
    - G'(d) = sum_{j<=d} max(T'_j, 0) for d in {60, 90, 120, 150}.
    - Feb-May means of T'.
    - PT_120, PT_150: sum(max(T', 0) * L / 12) over 1..d.
    - CHILL_60: count of days in 1..60 with 0 <= T' < 8.
    - Any missing day in support makes that feature NaN.
    """
    if bypass_elevation:
        delta_z_missing = False
        eff_delta_z = 0.0
    else:
        if elev_diff_m is None or np.isnan(elev_diff_m):
            delta_z_missing = True
            eff_delta_z = None
        else:
            delta_z_missing = False
            eff_delta_z = float(elev_diff_m)

    if delta_z_missing or eff_delta_z is None:
        # Elevation is missing; all features NaN
        feats = {col: np.nan for col in ALL_FEATURE_COLS}
        return feats, True

    # Apply lapse-rate correction per day before clipping
    # T' = TMK - 0.0065 * Delta_z
    y_raw = tmk_year_values.astype(float)
    y_prime = y_raw - 0.0065 * eff_delta_z

    feats = {}
    
    # 1. G'(d) for d in {60, 90, 120, 150}
    for d in (60, 90, 120, 150):
        w = y_prime[:d]
        feats[f"G_{d}"] = np.nan if np.isnan(w).any() else float(np.maximum(w, 0.0).sum())

    # 2. Monthly means of T' for Feb-May
    for month_num, month_name in ((2, "feb"), (3, "mar"), (4, "apr"), (5, "may")):
        w = y_prime[dates_idx.month == month_num]
        feats[f"tmk_mean_{month_name}"] = np.nan if np.isnan(w).any() else float(w.mean())

    # 3. Daylength and photothermal / chill features
    doy_arr = np.arange(1, len(y_prime) + 1, dtype=float)
    L = daylength(lat_deg, doy_arr)

    # PT_120 and PT_150
    for d in (120, 150):
        w = y_prime[:d]
        L_w = L[:d]
        feats[f"PT_{d}"] = np.nan if np.isnan(w).any() else float((np.maximum(w, 0.0) * L_w / 12.0).sum())

    # CHILL_60: chill membership exactly 0 <= T' < 8
    w_60 = y_prime[:60]
    feats["CHILL_60"] = np.nan if np.isnan(w_60).any() else float(((w_60 >= 0.0) & (w_60 < 8.0)).sum())

    return feats, False


def build_dw8_features(bypass_elevation: bool = False) -> pd.DataFrame:
    """Builds the lapse-rate corrected feature table ext_DW8_features.csv."""
    cohort_path = TABLES_DIR / "ext_DW2_cohort.csv"
    station_map_path = TABLES_DIR / "ext_DW4_station_map.csv"
    out_path = TABLES_DIR / "ext_DW8_features.csv"
    tmk_pkl_path = WEATHER_DIR / "daily_tmk_2018_2022.pkl"

    cohort = pd.read_csv(cohort_path)
    smap = pd.read_csv(station_map_path)
    with open(tmk_pkl_path, "rb") as f:
        daily_tmk = pickle.load(f)

    # Merge cohort with station map
    m = cohort.merge(smap, left_on="station_id", right_on="phenology_station_id", how="left")

    rows = []
    for r in m.itertuples():
        sid = int(r.station_id)
        yr = int(r.year)
        lat_deg = float(r.lat)

        has_climate = pd.notna(r.climate_station_id) and (r.distance_km <= 30.0)
        cid = int(r.climate_station_id) if has_climate else None
        elev_diff = float(r.elev_diff_m) if pd.notna(r.elev_diff_m) else np.nan

        if has_climate and cid in daily_tmk:
            s_full = daily_tmk[cid]
            s_yr = s_full[s_full.index.year == yr]
            y_vals = s_yr.values
            dates_idx = s_yr.index
        else:
            y_vals = np.full(365, np.nan)
            dates_idx = pd.date_range(f"{yr}-01-01", f"{yr}-12-31")

        feats, delta_z_missing = compute_lapse_corrected_features(
            tmk_year_values=y_vals,
            dates_idx=dates_idx,
            elev_diff_m=elev_diff,
            lat_deg=lat_deg,
            bypass_elevation=bypass_elevation,
        )

        w_ok = bool(has_climate and not delta_z_missing and not any(np.isnan(feats[k]) for k in W_COLS))
        w6_ok = bool(w_ok and not any(np.isnan(feats[k]) for k in X_COLS))

        row_dict = {
            "station_id": sid,
            "year": yr,
            "climate_station": cid if cid is not None else np.nan,
            "distance_km": float(r.distance_km) if pd.notna(r.distance_km) else np.nan,
            **feats,
            "w_ok": w_ok,
            "w6_ok": w6_ok,
            "delta_z_missing": delta_z_missing,
        }
        rows.append(row_dict)

    df_out = pd.DataFrame(rows)

    # Label-blind verification: NO target or target date columns
    forbidden = [
        "heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy",
        "date_heading", "date_yellow_ripeness", "date_harvest",
        "quality_level_heading", "quality_byte_heading"
    ]
    for c in forbidden:
        assert c not in df_out.columns, f"Forbidden label column {c} found in output!"

    df_out.to_csv(out_path, index=False)
    print(f"Saved {len(df_out)} rows to {out_path} (bypass_elevation={bypass_elevation})")
    return df_out


if __name__ == "__main__":
    df_dw8 = build_dw8_features(bypass_elevation=False)
    print("Features summary:")
    print(df_dw8[W_COLS + X_COLS].describe().T[["count", "mean", "std", "min", "50%", "max"]])
