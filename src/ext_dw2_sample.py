"""ext_dw2_sample.py — Draw the DW2 fresh-confirmation extraction sample (tier 1) from DWD station-years.

Eligibility is identical to src/ext_e2_sample.py (years 2018-2022, quality byte in {1,2,3}, phases 18/21/24 present,
P18 < P21 < P24, P15 < P18 where present, pilot stations of e0b_sample.csv excluded) with one additional exclusion:
every station-year already in e2_sample.csv (the 360 DW1/E3 station-years) is removed, so the new cohort is disjoint
from everything analysed so far.

Tier 1 = 144 station-years per year (720 total) drawn with numpy.random.default_rng(2) after sorting by station_id.
All remaining eligible station-years are written to dw2_reserve.csv (tier 2, not extracted unless approved).
The processing order is a permutation drawn with default_rng(3) so any prefix is approximately year-balanced.
Outputs: data/external/dwd/dw2_sample.csv, dw2_order.csv, dw2_reserve.csv (+ SHA256 printed).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DWD_DIR = ROOT_DIR / "data" / "external" / "dwd"
N_PER_YEAR = 144


def load_candidates() -> pd.DataFrame:
    f_hist = DWD_DIR / "PH_Jahresmelder_Landwirtschaft_Kulturpflanze_Winterweizen_1925_2024_hist.txt"
    f_akt = DWD_DIR / "PH_Jahresmelder_Landwirtschaft_Kulturpflanze_Winterweizen_akt.txt"
    f_meta = DWD_DIR / "PH_Beschreibung_Phaenologie_Stationen_Jahresmelder.txt"
    pilot_stations = set(pd.read_csv(DWD_DIR / "e0b_sample.csv")["station_id"].unique())

    meta = pd.read_csv(f_meta, sep=";", encoding="latin1", dtype=str, skipinitialspace=True)
    meta.columns = [c.strip() for c in meta.columns]
    meta["st_id_int"] = meta["Stations_id"].str.strip().astype(int)
    meta["lat"] = meta["geograph.Breite"].str.strip().astype(float)
    meta["lon"] = meta["geograph.Laenge"].str.strip().astype(float)
    meta["elev"] = pd.to_numeric(meta["Stationshoehe"].str.strip(), errors="coerce")
    meta["station_name"] = meta["Stationsname"].str.strip()
    meta["bundesland"] = meta["Bundesland"].str.strip()
    meta = meta.drop_duplicates(subset=["st_id_int"], keep="last")
    meta_dict = meta.set_index("st_id_int").to_dict(orient="index")

    df_h = pd.read_csv(f_hist, sep=";", dtype=str, skipinitialspace=True)
    df_a = pd.read_csv(f_akt, sep=";", dtype=str, skipinitialspace=True)
    for d in (df_h, df_a):
        d.columns = [c.strip() for c in d.columns]
    obs = pd.concat([df_h, df_a], ignore_index=True)
    obs["st_id_int"] = obs["Stations_id"].str.strip().astype(int)
    obs["year"] = obs["Referenzjahr"].str.strip().astype(int)
    obs["phase_id"] = obs["Phase_id"].str.strip().astype(int)
    obs["qb"] = obs["Eintrittsdatum_QB"].str.strip()
    obs["doy"] = pd.to_numeric(obs["Jultag"].str.strip(), errors="coerce")
    obs = obs[(obs["year"] >= 2018) & (obs["year"] <= 2022) & (obs["qb"].isin(["1", "2", "3"]))].copy()
    obs = obs.drop_duplicates(subset=["st_id_int", "year", "phase_id"], keep="last")

    rows = []
    for (st, y), grp in obs.groupby(["st_id_int", "year"]):
        if st in pilot_stations:
            continue
        p = dict(zip(grp["phase_id"], grp["doy"]))
        if not (18 in p and 21 in p and 24 in p):
            continue
        p18, p21, p24, p15 = p[18], p[21], p[24], p.get(15, None)
        if pd.isna(p18) or pd.isna(p21) or pd.isna(p24):
            continue
        if not (p18 < p21 < p24):
            continue
        if p15 is not None and not pd.isna(p15) and not (p15 < p18):
            continue
        m = meta_dict.get(st, {})
        rows.append({
            "year": y, "station_id": st, "name": m.get("station_name", ""), "state": m.get("bundesland", ""),
            "lat": m.get("lat", np.nan), "lon": m.get("lon", np.nan), "elev": m.get("elev", np.nan),
            "p15_doy": int(p15) if (p15 is not None and not pd.isna(p15)) else "",
            "p18_doy": int(p18), "p21_doy": int(p21), "p24_doy": int(p24),
        })
    return pd.DataFrame(rows)


def main():
    cand = load_candidates()
    old = pd.read_csv(DWD_DIR / "e2_sample.csv")
    old_keys = set(zip(old["station_id"].astype(int), old["year"].astype(int)))
    keep = [(int(s), int(y)) not in old_keys for s, y in zip(cand["station_id"], cand["year"])]
    cand = cand[keep].sort_values(["year", "station_id"]).reset_index(drop=True)
    print(f"eligible, disjoint from the 360: {len(cand)}  by year: {cand['year'].value_counts().sort_index().to_dict()}")

    rng = np.random.default_rng(2)
    drawn, reserve = [], []
    for y in sorted(cand["year"].unique()):
        sub = cand[cand["year"] == y].reset_index(drop=True)
        n = min(N_PER_YEAR, len(sub))
        idx = np.sort(rng.choice(len(sub), size=n, replace=False))
        mask = np.zeros(len(sub), dtype=bool)
        mask[idx] = True
        drawn.append(sub[mask])
        reserve.append(sub[~mask])
    sample = pd.concat(drawn, ignore_index=True)
    reserve = pd.concat(reserve, ignore_index=True)

    order = sample.iloc[np.random.default_rng(3).permutation(len(sample))].reset_index(drop=True)
    order["processing_order"] = np.arange(len(order))

    sample.to_csv(DWD_DIR / "dw2_sample.csv", index=False)
    order.to_csv(DWD_DIR / "dw2_order.csv", index=False)
    reserve.to_csv(DWD_DIR / "dw2_reserve.csv", index=False)
    for n in ("dw2_sample.csv", "dw2_order.csv", "dw2_reserve.csv"):
        print(n, hashlib.sha256((DWD_DIR / n).read_bytes()).hexdigest())
    print(f"sample {len(sample)} (stations {sample['station_id'].nunique()}), reserve {len(reserve)}")
    assert not (set(zip(sample['station_id'], sample['year'])) & old_keys)


if __name__ == "__main__":
    main()
