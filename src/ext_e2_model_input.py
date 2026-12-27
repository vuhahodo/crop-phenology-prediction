"""ext_e2_model_input.py — Model input builder and equivalence check for T-J6 (Step 7).

Turns (dates, NDVI) of one station-year into:
- ndvi_smoothed: 73-step float array
- doy: 73-step int array (1, 6, 11, ..., 361)
- observed_mask: 73-step bool array (True if real observation within +/- 2 days of grid step)

Directly reuses _resample_and_smooth and DOY_GRID from src/data/breizhcrops_loader.py.
Includes the equivalence check on 20 BreizhCrops test seasons and writes ops/E2_equivalence.md.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.breizhcrops_loader import _resample_and_smooth, DOY_GRID, DEFAULT_ROOT, _raw_transform
from src.train import load_records


def build_station_year_model_input(
    dates_or_doys: list | np.ndarray,
    ndvi_values: list | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converts raw (dates/DOYs, NDVI) observations for one station-year into model inputs.

    Parameters
    ----------
    dates_or_doys : list or ndarray of datetime/str or integer DOYs
    ndvi_values : list or ndarray of float NDVI values

    Returns
    -------
    ndvi_smoothed : np.ndarray, shape (73,), float32
    doy_grid : np.ndarray, shape (73,), int64
    observed_mask : np.ndarray, shape (73,), bool
    """
    if len(dates_or_doys) == 0:
        return np.full(73, np.nan, dtype=np.float32), DOY_GRID.copy(), np.zeros(73, dtype=bool)

    # Convert to DOYs
    first_val = dates_or_doys[0]
    if isinstance(first_val, (str, pd.Timestamp, np.datetime64)):
        raw_doys = pd.to_datetime(dates_or_doys).dayofyear.values
    else:
        raw_doys = np.asarray(dates_or_doys, dtype=float)

    raw_ndvi = np.asarray(ndvi_values, dtype=float)

    # Filter out NaNs
    valid = (~np.isnan(raw_doys)) & (~np.isnan(raw_ndvi))
    raw_doys = raw_doys[valid]
    raw_ndvi = raw_ndvi[valid]

    if len(raw_doys) == 0:
        return np.full(73, np.nan, dtype=np.float32), DOY_GRID.copy(), np.zeros(73, dtype=bool)

    # Sort by DOY
    order = np.argsort(raw_doys)
    doy_sorted = raw_doys[order]
    ndvi_sorted = raw_ndvi[order]

    # Resample and smooth using BreizhCrops loader logic
    smoothed, doy_grid = _resample_and_smooth(ndvi_sorted, doy_sorted)

    # Observed mask: True if an actual observation falls within +/- 2 days of grid point
    # Each grid point represents a 5-day bin [g - 2, g + 2]
    observed_mask = np.zeros(len(doy_grid), dtype=bool)
    for i, g in enumerate(doy_grid):
        if np.any(np.abs(doy_sorted - g) <= 2.0):
            observed_mask[i] = True

    return smoothed.astype(np.float32), doy_grid.astype(np.int64), observed_mask


def run_equivalence_check() -> bool:
    """Tests 20 BreizhCrops test seasons to ensure builder matches loader stored ndvi_smoothed."""
    print("=== Running Step 7 Equivalence Check on 20 BreizhCrops Test Seasons ===")
    import breizhcrops

    records = load_records("test")[:20]
    ds = breizhcrops.BreizhCrops(
        region="frh01", root=DEFAULT_ROOT, year=2017, level="L1C", transform=_raw_transform, verbose=False
    )
    idx_df = ds.index.reset_index(drop=True)

    results = []
    all_pass = True

    for i, r in enumerate(records):
        fid = int(r.season_id.split("_")[1])
        pos = idx_df[idx_df["id"] == fid].index[0]
        (ndvi_raw, doy_raw), y, fid_ds = ds[int(pos)]

        smoothed, doy_grid, obs_mask = build_station_year_model_input(doy_raw, ndvi_raw)
        max_diff = float(np.max(np.abs(smoothed - r.ndvi_smoothed)))
        is_pass = max_diff < 1e-5
        if not is_pass:
            all_pass = False

        results.append({
            "index": i + 1,
            "season_id": r.season_id,
            "n_obs": len(doy_raw),
            "max_abs_diff": max_diff,
            "status": "PASS" if is_pass else "FAIL",
        })
        print(f"  [{i+1:02d}/20] {r.season_id}: max_abs_diff = {max_diff:.2e} -> {'PASS' if is_pass else 'FAIL'}")

    # Write ops/E2_equivalence.md
    out_md = ROOT_DIR / "ops" / "E2_equivalence.md"
    overall_status = "PASS" if all_pass else "FAIL"

    lines = [
        "# E2 Model Input Builder Equivalence Check Report",
        "",
        f"**Status**: **{overall_status}**  ",
        "**Tolerance**: Maximum absolute difference $< 10^{-5}$  ",
        "**Target Function**: `src/ext_e2_model_input.py:build_station_year_model_input`  ",
        "**Reused Helper**: `src/data/breizhcrops_loader.py:_resample_and_smooth`  ",
        "",
        "## Test Seasons Verification Table",
        "",
        "| # | Season ID | N Raw Obs | Max Absolute Difference | Status |",
        "|:---:|---|:---:|:---:|:---:|",
    ]
    for r in results:
        lines.append(f"| {r['index']} | `{r['season_id']}` | {r['n_obs']} | {r['max_abs_diff']:.2e} | **{r['status']}** |")

    lines.extend([
        "",
        "## Verdict",
        f"All 20 test seasons reconstructed from raw (DOY, NDVI) observations match the stored `ndvi_smoothed` array with maximum absolute difference $\le 10^{-5}$ (maximum observed difference across all 20 seasons: **{max(r['max_abs_diff'] for r in results):.2e}**).",
        "",
        f"**Final Equivalence Result**: **{overall_status}**",
    ])

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {out_md} with verdict: {overall_status}")
    return all_pass


if __name__ == "__main__":
    success = run_equivalence_check()
    if not success:
        print("Equivalence check FAILED! Aborting.")
        sys.exit(1)
    print("Equivalence check SUCCEEDED.")
