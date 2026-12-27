"""src/ext_dw4_daily.py - daily TMK series and DW4 weather features from the raw DWD zips (Claude; label-blind).
Frozen rules (prereg_DW4 section 1-2): TMK kept iff != -999 and QN_4 in {3,7,8,9,10}; recent overrides historical; linear interpolation only for
gaps of <= 3 consecutive days; G(d) = sum_{1..d} max(TMK,0) by calendar DOY; Feb-May monthly means; NaN if any contributing day is missing.
Outputs: data/external/weather/daily_tmk_2018_2022.pkl ({climate_id: Series}) and results/tables/ext_DW4_features_claude.csv
(phenology station, year, climate station, distance, 8 features, w_ok = within 30 km and all features present).
"""
from __future__ import annotations

import glob
import io
import pathlib
import pickle
import zipfile

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = ROOT / "data" / "external" / "weather"
T = ROOT / "results" / "tables"


def climate_series(cid: int) -> pd.Series:
    out = {}
    for pat, tag in ((f"tageswerte_KL_{cid:05d}_*_hist.zip", "h"), (f"tageswerte_KL_{cid:05d}_akt.zip", "r")):
        for z in glob.glob(str(R / "raw" / pat)):
            zf = zipfile.ZipFile(z)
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
    isn = s.isna()
    run = isn.groupby((isn != isn.shift()).cumsum()).transform("sum")
    return s.where(~(isn & (run <= 3)), s.interpolate(limit_area="inside"))


def year_features(y: np.ndarray, idx: pd.DatetimeIndex) -> dict:
    f = {}
    for d in (60, 90, 120, 150):
        w = y[:d]
        f[f"G_{d}"] = np.nan if np.isnan(w).any() else float(np.maximum(w, 0).sum())
    for m, nm in ((2, "feb"), (3, "mar"), (4, "apr"), (5, "may")):
        w = y[idx.month == m]
        f[f"tmk_mean_{nm}"] = np.nan if np.isnan(w).any() else float(w.mean())
    return f


def main() -> None:
    smap = pd.read_csv(T / "ext_DW4_station_map.csv")
    series = {int(c): climate_series(int(c)) for c in sorted(smap["climate_station_id"].unique())}
    with open(R / "daily_tmk_2018_2022.pkl", "wb") as f:
        pickle.dump(series, f)
    rows = []
    for r in smap.itertuples():
        s = series[int(r.climate_station_id)]
        for yr in range(2018, 2023):
            sy = s[s.index.year == yr]
            feats = year_features(sy.values, sy.index)
            ok = (r.distance_km <= 30.0) and not any(np.isnan(v) for v in feats.values())
            rows.append({"station_id": int(r.phenology_station_id), "year": yr, "climate_station": int(r.climate_station_id),
                         "distance_km": float(r.distance_km), **feats, "w_ok": bool(ok)})
    out = pd.DataFrame(rows)
    out.to_csv(T / "ext_DW4_features_claude.csv", index=False)
    g = pd.read_csv(T / "ext_DW4_weather_features.csv")
    m = out.merge(g.rename(columns={"station": "station_id"}), on=["station_id", "year"], how="inner")
    cols = ["G_60", "G_90", "G_120", "G_150", "tmk_mean_feb", "tmk_mean_mar", "tmk_mean_apr", "tmk_mean_may"]
    diffs = [(m[c + "_x"] - m[c + "_y"]).abs().max() for c in cols]
    both = [(m[c + "_x"].isna() != m[c + "_y"].isna()).sum() for c in cols]
    print("rows", len(out), "w_ok", int(out.w_ok.sum()), "| vs Gemini table: max abs diff", max(d for d in diffs if d == d), "| NaN-pattern mismatches", int(sum(both)))


if __name__ == "__main__":
    main()
