"""ext_e2_sample.py — Draw pre-registered sample of 360 DWD station-years for E2.

Follows ops/tasks/T-J6.md Step 2 and ops/prereg_E.md revision 2:
- Years: 2018–2022
- Target phases: 18 (heading), 21 (yellow ripeness), 24 (harvest) present with quality byte in {1, 2, 3}
- Order check: P15 < P18 < P21 < P24 where P15 is present
- Pilot exclusion: Exclude every station appearing in data/external/dwd/e0b_sample.csv
- Sampling: numpy.random.default_rng(0), stratified 72 per year (total 360)
- Writes data/external/dwd/e2_sample.csv with timestamp earlier than extraction output
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DWD_DIR = ROOT_DIR / "data" / "external" / "dwd"


def main():
    print("=== T-J6 Step 2: Drawing Pre-Registered E2 Sample ===")
    f_hist = DWD_DIR / "PH_Jahresmelder_Landwirtschaft_Kulturpflanze_Winterweizen_1925_2024_hist.txt"
    f_akt = DWD_DIR / "PH_Jahresmelder_Landwirtschaft_Kulturpflanze_Winterweizen_akt.txt"
    f_meta = DWD_DIR / "PH_Beschreibung_Phaenologie_Stationen_Jahresmelder.txt"
    f_pilot = DWD_DIR / "e0b_sample.csv"
    out_sample = DWD_DIR / "e2_sample.csv"

    # 1. Load pilot stations to exclude
    df_pilot = pd.read_csv(f_pilot)
    pilot_stations = set(df_pilot["station_id"].unique())
    print(f"Pilot stations to exclude: {len(pilot_stations)} unique stations ({sorted(pilot_stations)})")

    # 2. Station metadata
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

    # 3. Observations
    df_h = pd.read_csv(f_hist, sep=";", dtype=str, skipinitialspace=True)
    df_h.columns = [c.strip() for c in df_h.columns]
    df_a = pd.read_csv(f_akt, sep=";", dtype=str, skipinitialspace=True)
    df_a.columns = [c.strip() for c in df_a.columns]
    obs = pd.concat([df_h, df_a], ignore_index=True)
    obs["st_id_int"] = obs["Stations_id"].str.strip().astype(int)
    obs["year"] = obs["Referenzjahr"].str.strip().astype(int)
    obs["phase_id"] = obs["Phase_id"].str.strip().astype(int)
    obs["qb"] = obs["Eintrittsdatum_QB"].str.strip()
    obs["doy"] = pd.to_numeric(obs["Jultag"].str.strip(), errors="coerce")

    # 4. Filter years 2018–2022 and quality byte in {1, 2, 3}
    obs_clean = obs[(obs["year"] >= 2018) & (obs["year"] <= 2022) & (obs["qb"].isin(["1", "2", "3"]))].copy()
    obs_clean = obs_clean.drop_duplicates(subset=["st_id_int", "year", "phase_id"], keep="last")

    # 5. Build candidate set
    candidates = []
    for (st, y), grp in obs_clean.groupby(["st_id_int", "year"]):
        if st in pilot_stations:
            continue
        p_doy = dict(zip(grp["phase_id"], grp["doy"]))
        if not (18 in p_doy and 21 in p_doy and 24 in p_doy):
            continue
        p18, p21, p24 = p_doy[18], p_doy[21], p_doy[24]
        p15 = p_doy.get(15, None)

        if pd.isna(p18) or pd.isna(p21) or pd.isna(p24):
            continue
        if not (p18 < p21 < p24):
            continue
        if p15 is not None and not pd.isna(p15):
            if not (p15 < p18):
                continue

        m = meta_dict.get(st, {})
        candidates.append({
            "year": y,
            "station_id": st,
            "name": m.get("station_name", ""),
            "state": m.get("bundesland", ""),
            "lat": m.get("lat", np.nan),
            "lon": m.get("lon", np.nan),
            "elev": m.get("elev", np.nan),
            "p15_doy": int(p15) if (p15 is not None and not pd.isna(p15)) else "",
            "p18_doy": int(p18),
            "p21_doy": int(p21),
            "p24_doy": int(p24),
        })

    df_cand = pd.DataFrame(candidates)
    print(f"Total eligible candidate station-years (excluding pilot): {len(df_cand)}")
    counts_per_year = df_cand["year"].value_counts().sort_index()
    for y, cnt in counts_per_year.items():
        print(f"  Year {y}: {cnt} candidates")

    # 6. Stratified random draw: 72 per year with default_rng(0)
    rng = np.random.default_rng(0)
    sampled_dfs = []
    years = sorted(df_cand["year"].unique())
    for y in years:
        sub_y = df_cand[df_cand["year"] == y].sort_values("station_id").reset_index(drop=True)
        n_draw = min(72, len(sub_y))
        idx = rng.choice(len(sub_y), size=n_draw, replace=False)
        sub_sample = sub_y.iloc[idx].sort_values("station_id")
        sampled_dfs.append(sub_sample)
        print(f"  Drawn {len(sub_sample)} from year {y}")

    sample_df = pd.concat(sampled_dfs, ignore_index=True)
    sample_df.to_csv(out_sample, index=False)

    with open(out_sample, "rb") as f:
        sha256 = hashlib.sha256(f.read()).hexdigest()

    print(f"\nSaved {out_sample} ({len(sample_df)} rows)")
    print(f"SHA256: {sha256}")
    print(f"Unique stations: {sample_df['station_id'].nunique()}")
    overlap = len(set(sample_df["station_id"]).intersection(pilot_stations))
    print(f"Pilot overlap count: {overlap} (must be 0)")
    assert overlap == 0, "Error: Pilot stations found in E2 sample!"
    assert len(sample_df) == 360, f"Error: Expected 360 sample rows, got {len(sample_df)}"


if __name__ == "__main__":
    main()
