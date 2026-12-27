"""src/ext_sickle_grid.py — Grid construction and model input builder for SICKLE.

Task Reference: T-J13 Step 1
Bound by: ops/tasks/T-J13.md, ops/prereg_S.md section 4

For each included row:
- 73-step 5-day grid starting at 1st day of the standard season's start month (365 days).
- Linear interpolation onto regular 5-day steps, edge-constant outside observed range.
- Savitzky-Golay smoothing (window 9, polyorder 2) via scipy.signal.savgol_filter.
- Features: [smoothed_ndvi, sin_doy, cos_doy] with true calendar DOY (rad = 2*pi*DOY/365.0).
- Stores calendar dates for every grid step to ensure unambiguous conversion.
"""
import calendar
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT_DIR = Path(__file__).resolve().parent.parent
SERIES_PATH = ROOT_DIR / "data" / "external" / "sickle" / "processed" / "ndvi_series.csv"
QC_PATH = ROOT_DIR / "results" / "tables" / "ext_sickle_row_qc.csv"
TABULAR_PATH = ROOT_DIR / "data" / "external" / "sickle" / "tabular" / "sickle_dataset_tabular.csv"

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

def get_season_start_date(season_str: str, year: int) -> datetime.date:
    start_month_str = season_str.strip().split("-")[0]
    m_start = MONTH_MAP[start_month_str]
    return datetime.date(year, m_start, 1)

def build_73step_grid(season_start: datetime.date) -> tuple[list[datetime.date], np.ndarray, np.ndarray]:
    """Builds 73 steps spaced by 5 days starting from season_start.
    Returns:
        grid_dates: list of 73 datetime.date objects
        grid_days: 1-based day offsets (1, 6, 11, ..., 361)
        grid_doys: calendar DOY (1..366)
    """
    grid_dates = [season_start + datetime.timedelta(days=5 * k) for k in range(73)]
    grid_days = np.array([1 + 5 * k for k in range(73)], dtype=float)
    grid_doys = np.array([d.timetuple().tm_yday for d in grid_dates], dtype=float)
    return grid_dates, grid_days, grid_doys

def resample_and_smooth_sickle(
    obs_dates: list[datetime.date],
    obs_ndvis: list[float] | np.ndarray,
    season_start: datetime.date,
    window: int = 9,
    polyorder: int = 2,
) -> tuple[np.ndarray, list[datetime.date], np.ndarray, np.ndarray]:
    """Resamples and smooths NDVI onto the 73-step 5-day grid.
    
    Parameters:
        obs_dates: observed scene calendar dates (sorted)
        obs_ndvis: observed median NDVI values
        season_start: 1st of the season's start month of YEAR
        
    Returns:
        smoothed_ndvi: (73,) float32
        grid_dates: list of 73 datetime.date
        grid_days: (73,) 1-based days since origin
        features_x: (73, 3) float32 [smoothed_ndvi, sin_doy, cos_doy]
    """
    grid_dates, grid_days, grid_doys = build_73step_grid(season_start)

    # Convert observation dates to 1-based days relative to season_start
    obs_days = np.array([1 + (d - season_start).days for d in obs_dates], dtype=float)
    obs_vals = np.array(obs_ndvis, dtype=float)

    # Linear interpolation with edge-constant outside range (np.interp default)
    interp = np.interp(grid_days, obs_days, obs_vals, left=obs_vals[0], right=obs_vals[-1])

    # Savitzky-Golay smoothing exactly matching breizhcrops_loader._resample_and_smooth
    win = window if window % 2 == 1 else window + 1
    win = min(win, len(interp) - (1 if len(interp) % 2 == 0 else 0))
    win = max(win, polyorder + 1 + (polyorder + 1) % 2 + 1)
    smoothed = savgol_filter(interp, window_length=win, polyorder=polyorder).astype(np.float32)

    # Features: [NDVI, sin DOY, cos DOY] with true calendar DOY
    rad = 2.0 * np.pi * grid_doys / 365.0
    sin_doy = np.sin(rad).astype(np.float32)
    cos_doy = np.cos(rad).astype(np.float32)
    features_x = np.stack([smoothed, sin_doy, cos_doy], axis=-1)

    return smoothed, grid_dates, grid_days, features_x

def load_all_included_grids():
    """Loads all included rows from ext_sickle_row_qc.csv and builds model input grids."""
    df_qc = pd.read_csv(QC_PATH)
    df_series = pd.read_csv(SERIES_PATH)
    df_tab = pd.read_csv(TABULAR_PATH)

    inc_qc = df_qc[df_qc["included"]].copy()
    print(f"Loading grids for {len(inc_qc)} included rows...")

    grids_dict = {}

    for _, row in inc_qc.iterrows():
        uid = int(row["unique_id"])
        pid = float(row["plot_id"])
        season_str = str(row["season"]).strip()
        yr = int(row["year"])
        season_start = get_season_start_date(season_str, yr)

        # Usable observations
        sub_s = df_series[df_series["unique_id"] == uid].sort_values(by="date")
        obs_dates = [datetime.date.fromisoformat(d) for d in sub_s["date"]]
        obs_ndvis = sub_s["ndvi"].values

        # Observed range interval I: [first_usable_date, last_usable_date]
        # Restrict interval I inside standard-season span
        d_first = datetime.date.fromisoformat(row["first_usable_date"])
        d_last = datetime.date.fromisoformat(row["last_usable_date"])

        smoothed, grid_dates, grid_days, feat_x = resample_and_smooth_sickle(
            obs_dates, obs_ndvis, season_start
        )

        # Tabular metadata for ground truth harvest date/day
        tab_row = df_tab[df_tab["UNIQUE_ID"] == uid].iloc[0]
        h_day = float(tab_row["HARVESTING_DAY"])
        s_day = float(tab_row["SOWING_DAY"])
        t_day = float(tab_row["TRANSPLANTING_DAY"])

        grids_dict[uid] = {
            "unique_id": uid,
            "plot_id": pid,
            "season": season_str,
            "year": yr,
            "season_start": season_start,
            "interval_I_dates": (d_first, d_last),
            "smoothed_ndvi": smoothed,
            "grid_dates": grid_dates,
            "grid_days": grid_days,
            "features_x": feat_x,
            "harvest_day_rec": h_day,
            "sowing_day_rec": s_day,
            "transplant_day_rec": t_day,
            "split": tab_row["SPLIT"],
            "river_part": tab_row["RIVER_PART"],
        }

    print(f"[OK] Built model input grids for {len(grids_dict)} included rows.")
    return grids_dict

def run_synthetic_unit_tests():
    """Unit tests on synthetic series."""
    start = datetime.date(2020, 10, 1)
    grid_dates, grid_days, grid_doys = build_73step_grid(start)
    assert len(grid_dates) == 73
    assert len(grid_days) == 73
    assert grid_days[0] == 1.0
    assert grid_days[-1] == 361.0
    assert grid_dates[0] == start
    assert grid_dates[-1] == start + datetime.timedelta(days=360)

    # Synthetic observations: bell-curve around day 100
    obs_days_synth = np.array([20, 40, 60, 80, 100, 120, 140, 160, 180, 200])
    obs_dates_synth = [start + datetime.timedelta(days=int(d - 1)) for d in obs_days_synth]
    obs_ndvis_synth = 0.2 + 0.6 * np.exp(-((obs_days_synth - 100) ** 2) / (2 * 30 ** 2))

    smoothed, g_dates, g_days, feat_x = resample_and_smooth_sickle(
        obs_dates_synth, obs_ndvis_synth, start
    )
    assert feat_x.shape == (73, 3)
    assert smoothed.shape == (73,)
    assert not np.any(np.isnan(smoothed))
    # Peak of smoothed should be near day 100
    peak_grid_day = g_days[np.argmax(smoothed)]
    assert abs(peak_grid_day - 100) <= 5.0, f"Expected peak near 100, got {peak_grid_day}"
    print("[OK] Synthetic unit tests in ext_sickle_grid.py PASSED.")

if __name__ == "__main__":
    run_synthetic_unit_tests()
    load_all_included_grids()
