"""src/ext_dw5_feats.py - K4 double-logistic curve-fit features (prereg_DW5 v2 section 2; Claude; label-blind).
v(t) = a + b*(1/(1+exp(-c1 (t-t1))) - 1/(1+exp(-c2 (t-t2)))), t2 = t1 + w; fitted to the row's own non-NaN 5-day-grid NDVI values (DOY 61..240 grid, linear
interpolation inside the observed range only, as the frozen M2 features) with scipy least_squares (trf, soft_l1 f_scale 0.05, max 2000 evaluations).
Box bounds: a [-0.2,0.6], b [0.1,1.2], c1,c2 [0.02,0.5], t1 [61,160], w [10,120]. Fewer than 8 grid values -> not fitted (k4_ok False).
A fit is failed (k4_ok False) if success is False or any of t1,w,c1,c2 lies within 1e-3 (relative to the box width) of a bound.
Outputs ext_DW5_dl_features_{dw2,dw1}.csv with station_id, year, k4_ok, t1, t2, c1, c2, a, b, peak_fit, half_fit, rmse.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parent.parent
GRID = np.arange(61, 241, 5, dtype=float)
LO = np.array([-0.2, 0.1, 0.02, 0.02, 61.0, 10.0])
HI = np.array([0.6, 1.2, 0.5, 0.5, 160.0, 120.0])           # a, b, c1, c2, t1, w


def grid_values(curve_csv) -> np.ndarray:
    d = pd.read_csv(curve_csv)
    d = d[d["ndvi"].notna() & (d["doy"] <= 240)]
    y = np.full(len(GRID), np.nan)
    if len(d) == 0:
        return y
    a = d.groupby("doy")["ndvi"].mean()
    x, v = a.index.values.astype(float), a.values
    m = (GRID >= x.min()) & (GRID <= x.max())
    y[m] = np.interp(GRID[m], x, v)
    return y


def model(p, t):
    a, b, c1, c2, t1, w = p
    return a + b * (1.0 / (1.0 + np.exp(-c1 * (t - t1))) - 1.0 / (1.0 + np.exp(-c2 * (t - (t1 + w)))))


def fit_row(y: np.ndarray) -> dict:
    out = {"k4_ok": False, "t1": np.nan, "t2": np.nan, "c1": np.nan, "c2": np.nan, "a": np.nan, "b": np.nan, "peak_fit": np.nan, "half_fit": np.nan, "rmse": np.nan}
    ok = ~np.isnan(y)
    if ok.sum() < 8:
        return out
    t, v = GRID[ok], y[ok]
    a0, b0 = float(v.min()), float(v.max() - v.min())
    half = a0 + 0.5 * b0
    above = np.where(v >= half)[0]
    t1_0 = float(t[above[0]]) if len(above) else 100.0
    t2_0 = float(t[above[-1]]) if len(above) else t1_0 + 60.0
    if t2_0 <= t1_0 + 10:
        t2_0 = t1_0 + 60.0
    w0 = float(np.clip(t2_0 - t1_0, 10.0, 120.0))
    p0 = np.array([a0, b0, 0.1, 0.1, t1_0, w0])
    p0 = np.clip(p0, LO + 1e-6, HI - 1e-6)
    try:
        r = least_squares(lambda p: model(p, t) - v, p0, bounds=(LO, HI), loss="soft_l1", f_scale=0.05, method="trf", max_nfev=2000)
    except Exception:
        return out
    p = r.x
    width = HI - LO
    hit = (np.abs(p[[2, 3, 4, 5]] - LO[[2, 3, 4, 5]]) < 1e-3 * width[[2, 3, 4, 5]]) | (np.abs(p[[2, 3, 4, 5]] - HI[[2, 3, 4, 5]]) < 1e-3 * width[[2, 3, 4, 5]])
    if (not r.success) or hit.any() or not np.isfinite(p).all():
        return out
    tt = np.arange(61.0, 241.0, 1.0)
    f = model(p, tt)
    rise = np.where(f >= p[0] + 0.5 * p[1])[0]
    out.update({"k4_ok": True, "t1": float(p[4]), "t2": float(p[4] + p[5]), "c1": float(p[2]), "c2": float(p[3]), "a": float(p[0]), "b": float(p[1]),
                "peak_fit": float(tt[int(np.argmax(f))]), "half_fit": float(tt[rise[0]]) if len(rise) else np.nan,
                "rmse": float(np.sqrt(np.mean((model(p, t) - v) ** 2)))})
    return out


def build(cohort: str) -> pd.DataFrame:
    name = {"dw2": "ext_DW2_cohort.csv", "dw1": "ext_DW1_cohort.csv"}[cohort]
    coh = pd.read_csv(ROOT / "results" / "tables" / name)
    rows = []
    for r in coh.itertuples():
        rows.append({"station_id": int(r.station_id), "year": int(r.year), **fit_row(grid_values(ROOT / str(r.curve_path)))})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / f"ext_DW5_dl_features_{cohort}.csv", index=False)
    return df


if __name__ == "__main__":
    for c in sys.argv[1:] or ["dw2", "dw1"]:
        d = build(c)
        print(c, len(d), "fitted", int(d["k4_ok"].sum()), "| t1 median", round(d["t1"].median(), 1), "t2 median", round(d["t2"].median(), 1),
              "peak_fit median", round(d["peak_fit"].median(), 1))
