"""src/ext_sickle_dates.py — Date conversion and verification for SICKLE tabular data.

Task Reference: T-J12 Step 1
Checks 0-based (origin + DAY) and 1-based (origin + DAY - 1) date conversion
against recorded non-zero calendar dates for SOWING, TRANSPLANTING, HARVESTING.
"""
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
TABULAR_PATH = ROOT_DIR / "data" / "external" / "sickle" / "tabular" / "sickle_dataset_tabular.csv"
OUT_CSV = ROOT_DIR / "results" / "tables" / "ext_sickle_date_check.csv"
OUT_SUMMARY_CSV = ROOT_DIR / "results" / "tables" / "ext_sickle_date_summary.csv"

SEASON_START_MONTH = {
    "apr-aug": 4,
    "may-sep": 5,
    "jun-oct": 6,
    "aug-jan": 8,
    "sep-feb": 9,
    "oct-mar": 10,
    "dec-may": 12,
}

def parse_date(date_str):
    if pd.isna(date_str):
        return None
    s = str(date_str).strip()
    if s in ["0", "0.0", ""]:
        return None
    try:
        parts = s.split("/")
        if len(parts) == 3:
            m, d, y = int(parts[0]), int(parts[1]), int(parts[2])
            return datetime.date(y, m, d)
    except Exception:
        pass
    return None

def check_dates():
    df = pd.read_csv(TABULAR_PATH)
    non_test = df[df["SPLIT"] != "test"].copy()
    print(f"Total non-test rows: {len(non_test)}")

    events = ["SOWING", "TRANSPLANTING", "HARVESTING"]
    results = []
    
    # Track stats
    stats = {
        "event": [],
        "indexing": [],
        "total_non_zero": [],
        "matches": [],
        "match_rate": [],
    }

    mismatch_rows = []

    for idx, row in non_test.iterrows():
        uid = row["UNIQUE_ID"]
        plot_id = row["PLOT_ID"]
        crop = row["CROP"]
        split = row["SPLIT"]
        season = str(row["STANDARD_SEASON"]).strip()
        year = int(row["YEAR"])
        start_month = SEASON_START_MONTH[season]
        origin = datetime.date(year, start_month, 1)

        for ev in events:
            date_col = f"{ev}_DATE"
            day_col = f"{ev}_DAY"
            actual_date = parse_date(row[date_col])
            day_val = row[day_col]

            if actual_date is not None and not pd.isna(day_val):
                try:
                    d_int = int(round(float(day_val)))
                except Exception:
                    continue
                if d_int <= 0:
                    continue

                # 0-based: origin + DAY
                date_0 = origin + datetime.timedelta(days=d_int)
                # 1-based: origin + DAY - 1
                date_1 = origin + datetime.timedelta(days=d_int - 1)

                m0 = (date_0 == actual_date)
                m1 = (date_1 == actual_date)

                results.append({
                    "unique_id": uid,
                    "plot_id": plot_id,
                    "crop": crop,
                    "split": split,
                    "season": season,
                    "year": year,
                    "event": ev,
                    "actual_date": actual_date.isoformat(),
                    "day_val": d_int,
                    "date_0based": date_0.isoformat(),
                    "date_1based": date_1.isoformat(),
                    "match_0based": m0,
                    "match_1based": m1,
                })

                if not m1:
                    mismatch_rows.append({
                        "unique_id": uid,
                        "plot_id": plot_id,
                        "crop": crop,
                        "split": split,
                        "season": season,
                        "year": year,
                        "event": ev,
                        "recorded_date": actual_date.isoformat(),
                        "day_val": d_int,
                        "derived_1based": date_1.isoformat(),
                        "derived_0based": date_0.isoformat(),
                        "diff_days_1based": (date_1 - actual_date).days,
                    })

    res_df = pd.DataFrame(results)
    print(f"Total non-zero date comparisons: {len(res_df)}")

    # Overall rates
    r0 = res_df["match_0based"].mean()
    r1 = res_df["match_1based"].mean()
    print(f"Overall 0-based match rate: {r0 * 100:.2f}% ({res_df['match_0based'].sum()}/{len(res_df)})")
    print(f"Overall 1-based match rate: {r1 * 100:.2f}% ({res_df['match_1based'].sum()}/{len(res_df)})")

    # Per-event rates
    summary_list = []
    for ev in events:
        sub = res_df[res_df["event"] == ev]
        n = len(sub)
        m0_sum = sub["match_0based"].sum()
        m1_sum = sub["match_1based"].sum()
        rate0 = m0_sum / n if n > 0 else 0
        rate1 = m1_sum / n if n > 0 else 0
        print(f"[{ev}] N={n} | 0-based: {rate0*100:.2f}% | 1-based: {rate1*100:.2f}%")
        summary_list.append({
            "category": "per_event",
            "group": ev,
            "n_non_zero": n,
            "matches_0based": int(m0_sum),
            "rate_0based": rate0,
            "matches_1based": int(m1_sum),
            "rate_1based": rate1,
        })

    # Per-season rates
    for season in sorted(SEASON_START_MONTH.keys()):
        sub = res_df[res_df["season"] == season]
        n = len(sub)
        m0_sum = sub["match_0based"].sum()
        m1_sum = sub["match_1based"].sum()
        rate0 = m0_sum / n if n > 0 else 0
        rate1 = m1_sum / n if n > 0 else 0
        print(f"[Season {season}] N={n} | 0-based: {rate0*100:.2f}% | 1-based: {rate1*100:.2f}%")
        summary_list.append({
            "category": "per_season",
            "group": season,
            "n_non_zero": n,
            "matches_0based": int(m0_sum),
            "rate_0based": rate0,
            "matches_1based": int(m1_sum),
            "rate_1based": rate1,
        })

    df_summary = pd.DataFrame(summary_list)
    OUT_SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_summary.to_csv(OUT_SUMMARY_CSV, index=False)
    print(f"Saved summary to {OUT_SUMMARY_CSV}")

    df_mismatch = pd.DataFrame(mismatch_rows)
    df_mismatch.to_csv(OUT_CSV, index=False)
    print(f"Saved mismatches ({len(df_mismatch)} rows) to {OUT_CSV}")

    return r0, r1, df_summary, df_mismatch

if __name__ == "__main__":
    check_dates()
