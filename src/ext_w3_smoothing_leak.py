"""src/ext_w3_smoothing_leak.py — Quantify future information leakage in Savitzky-Golay smoothing (Job W3).

Pipeline smoothing from src/data/breizhcrops_loader.py::_resample_and_smooth:
  1. Linear interpolation onto 73 regular 5-day grid (DOY 1 to 361).
  2. Savitzky-Golay filter: window_length=9, polyorder=2, mode='interp'.

Computes for each of the 73 timesteps:
  - Number of future grid steps influencing the smoothed value.
  - Number of future calendar days.
  - Maximum future timestep index involved.
  - Weight of future steps in the filter convolution.
Saves:
  results/tables/ext_W3_smoothing_leak.csv
  results/tables/ext_W3_smoothing_leak_summary.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT_DIR / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def compute_smoothing_leakage():
    T = 73
    doy_grid = np.arange(1, 366, 5)

    # Impulse response / Jacobian matrix J: J[i, j] = d(smoothed[i]) / d(input[j])
    J = np.zeros((T, T))
    for j in range(T):
        e = np.zeros(T)
        e[j] = 1.0
        J[:, j] = savgol_filter(e, window_length=9, polyorder=2, mode="interp")

    rows = []
    for i in range(T):
        weights = J[i, :]
        non_zero = np.where(np.abs(weights) > 1e-12)[0]
        future_idx = non_zero[non_zero > i]
        if len(future_idx) > 0:
            fut_steps = int(future_idx.max() - i)
            max_fut = int(future_idx.max())
            fut_w_sum = float(np.sum(np.abs(weights[future_idx])))
        else:
            fut_steps = 0
            max_fut = i
            fut_w_sum = 0.0
        tot_w_sum = float(np.sum(np.abs(weights)))
        rows.append({
            "step_idx": i,
            "doy": int(doy_grid[i]),
            "future_steps": fut_steps,
            "future_days": fut_steps * 5,
            "max_future_step_idx": max_fut,
            "future_weight_sum": round(fut_w_sum, 6),
            "total_weight_sum": round(tot_w_sum, 6),
            "future_weight_pct": round(fut_w_sum / tot_w_sum * 100, 2),
        })

    df = pd.DataFrame(rows)
    out_csv = TABLES_DIR / "ext_W3_smoothing_leak.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved smoothing leak table to {out_csv}")

    # Summary
    max_fut_steps = int(df["future_steps"].max())
    max_fut_days = int(df["future_days"].max())
    affected_count = int((df["future_steps"] > 0).sum())
    total_steps = T
    pct_affected = round(affected_count / total_steps * 100, 2)
    interior_steps = int((df["future_steps"] == 4).sum())
    interior_days = 20

    summary_df = pd.DataFrame([{
        "total_grid_steps": total_steps,
        "step_spacing_days": 5,
        "savgol_window": 9,
        "savgol_polyorder": 2,
        "max_future_steps": max_fut_steps,
        "max_future_days": max_fut_days,
        "interior_future_steps": 4,
        "interior_future_days": interior_days,
        "interior_steps_count": interior_steps,
        "affected_steps_count": affected_count,
        "share_steps_affected_pct": pct_affected,
    }])
    summary_csv = TABLES_DIR / "ext_W3_smoothing_leak_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved smoothing leak summary to {summary_csv}")
    print(f"Summary: Max future steps = {max_fut_steps} ({max_fut_days} days), "
          f"Affected steps = {affected_count}/{total_steps} ({pct_affected}%)")
    return df, summary_df


if __name__ == "__main__":
    compute_smoothing_leakage()
