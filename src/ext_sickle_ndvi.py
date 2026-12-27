"""src/ext_sickle_ndvi.py — SICKLE NDVI extraction, quality masking, QC, and range audit.

Task Reference: T-J12 Steps 4, 5, 6
Bound by: ops/tasks/T-J12.md, ops/prereg_S.md sections 2, 3

Outputs:
- data/external/sickle/processed/ndvi_series.csv
- results/tables/ext_sickle_row_qc.csv
- results/tables/ext_sickle_selection_bias.csv
- results/tables/ext_sickle_range_audit.csv
- results/figures/ext_sickle_examples.png
"""
import calendar
import datetime
import io
import re
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

ROOT_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT_DIR / "data" / "external" / "sickle" / "raw" / "sickle_dataset.zip"
TABULAR_PATH = ROOT_DIR / "data" / "external" / "sickle" / "tabular" / "sickle_dataset_tabular.csv"
OUT_SERIES_CSV = ROOT_DIR / "data" / "external" / "sickle" / "processed" / "ndvi_series.csv"
OUT_QC_CSV = ROOT_DIR / "results" / "tables" / "ext_sickle_row_qc.csv"
OUT_BIAS_CSV = ROOT_DIR / "results" / "tables" / "ext_sickle_selection_bias.csv"
OUT_RANGE_CSV = ROOT_DIR / "results" / "tables" / "ext_sickle_range_audit.csv"
OUT_FIG = ROOT_DIR / "results" / "figures" / "ext_sickle_examples.png"

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

def get_season_dates(season_str, year):
    """Return (start_date, end_date) for standard season in given year."""
    parts = season_str.strip().split("-")
    m_start = MONTH_MAP[parts[0]]
    m_end = MONTH_MAP[parts[1]]
    y_start = year
    y_end = year if m_end >= m_start else year + 1

    d_start = datetime.date(y_start, m_start, 1)
    _, last_day = calendar.monthrange(y_end, m_end)
    d_end = datetime.date(y_end, m_end, last_day)
    return d_start, d_end

def parse_cal_date(date_str):
    if pd.isna(date_str):
        return None
    s = str(date_str).strip()
    if s in ["0", "0.0", ""]:
        return None
    try:
        parts = s.split("/")
        if len(parts) == 3:
            return datetime.date(int(parts[2]), int(parts[0]), int(parts[1]))
    except Exception:
        pass
    return None

def extract_sickle_ndvi():
    print("=" * 70)
    print("SICKLE NDVI EXTRACTION AND QUALITY AUDIT (T-J12)")
    print("=" * 70)

    df_tab = pd.read_csv(TABULAR_PATH)
    paddy = df_tab[(df_tab["SPLIT"] != "test") & (df_tab["CROP"] == "Paddy")].copy()
    print(f"Total non-test paddy rows: {len(paddy)} across {paddy['PLOT_ID'].nunique()} plots.")

    t0 = time.time()
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        print(f"Zip opened in {time.time() - t0:.2f}s. Building file catalog...")
        
        # Build index of S2 scenes per UID in one pass
        scenes_by_uid = {}
        t_cat = time.time()
        for name in zf.namelist():
            if name.startswith("images/S2/npy/") and name.endswith(".npz"):
                parts = name.split("/")
                uid = int(parts[3])
                if uid not in scenes_by_uid:
                    scenes_by_uid[uid] = []
                scenes_by_uid[uid].append(name)
        print(f"Catalog indexed in {time.time() - t_cat:.2f}s. Found scenes for {len(scenes_by_uid)} UIDs.")

        all_ndvi_records = []
        row_qc_records = []

        total_rows = len(paddy)
        print(f"Extracting NDVI for {total_rows} paddy rows...")

        for idx, (_, row) in enumerate(paddy.iterrows()):
            uid = int(row["UNIQUE_ID"])
            pid = float(row["PLOT_ID"])
            season_str = str(row["STANDARD_SEASON"]).strip()
            yr = int(row["YEAR"])
            d_season_start, d_season_end = get_season_dates(season_str, yr)

            # 1. Read mask
            mask_member = f"masks/10m/{uid}.tif"
            try:
                m_data = zf.read(mask_member)
                m_arr = tifffile.imread(io.BytesIO(m_data))
                plot_mask = (m_arr[0] == pid) if m_arr.ndim == 3 else (m_arr == pid)
                n_mask = int(np.count_nonzero(plot_mask))
            except Exception as e:
                n_mask = 0
                plot_mask = None

            sc_list = scenes_by_uid.get(uid, [])
            n_scenes_total = len(sc_list)

            # Group scenes by calendar date
            scenes_by_date = {}
            for sc_path in sc_list:
                fname = sc_path.split("/")[-1]
                m_dt = re.match(r"^(\d{4})(\d{2})(\d{2})T.*", fname)
                if m_dt:
                    cal_date = datetime.date(int(m_dt.group(1)), int(m_dt.group(2)), int(m_dt.group(3)))
                    if cal_date not in scenes_by_date:
                        scenes_by_date[cal_date] = []
                    scenes_by_date[cal_date].append(sc_path)

            usable_dates_season = []
            
            # Process each calendar date
            for cal_date, paths in scenes_by_date.items():
                pooled_clear_ndvis = []

                if plot_mask is not None and n_mask > 0:
                    for sc_path in paths:
                        try:
                            sc_data = zf.read(sc_path)
                            npz = np.load(io.BytesIO(sc_data))
                            b4 = npz["B4"]
                            b8 = npz["B8"]
                            scl = npz["SCL"]
                            cld = npz["MSK_CLDPRB"]
                            npz.close()

                            h_b, w_b = b4.shape
                            # Upsample SCL & CLDPRB nearest neighbour from 17x17 to (h_b, w_b)
                            y_idx = (np.arange(h_b) * 17) // h_b
                            x_idx = (np.arange(w_b) * 17) // w_b
                            scl_up = scl[np.ix_(y_idx, x_idx)]
                            cld_up = cld[np.ix_(y_idx, x_idx)]

                            # Align mask
                            if plot_mask.shape != (h_b, w_b):
                                cur_mask = np.zeros((h_b, w_b), dtype=bool)
                                mh, mw = min(h_b, plot_mask.shape[0]), min(w_b, plot_mask.shape[1])
                                cur_mask[:mh, :mw] = plot_mask[:mh, :mw]
                            else:
                                cur_mask = plot_mask

                            # Clear pixel definition per prereg_S section 2:
                            # SCL in {4,5,6,7} and MSK_CLDPRB <= 20 and DN(B4)>0 and DN(B8)>0 and B8+B4>0
                            is_clear = (
                                cur_mask
                                & np.isin(scl_up, [4, 5, 6, 7])
                                & (cld_up <= 20)
                                & (b4 > 0)
                                & (b8 > 0)
                                & ((b8 + b4) > 0)
                            )

                            if np.any(is_clear):
                                b4_clr = b4[is_clear]
                                b8_clr = b8[is_clear]
                                ndvi_px = (b8_clr - b4_clr) / (b8_clr + b4_clr)
                                # Hard range check [-1, 1]
                                valid_px = (ndvi_px >= -1.0) & (ndvi_px <= 1.0)
                                pooled_clear_ndvis.extend(ndvi_px[valid_px].tolist())
                        except Exception:
                            continue

                n_clear = len(pooled_clear_ndvis)
                # Usable scene threshold: clear pixels >= max(3, 50% of plot-mask pixels)
                min_clear_req = max(3, int(np.ceil(0.5 * n_mask))) if n_mask > 0 else 3
                
                if n_clear >= min_clear_req:
                    med_ndvi = float(np.median(pooled_clear_ndvis))
                    doy = cal_date.timetuple().tm_yday
                    all_ndvi_records.append({
                        "unique_id": uid,
                        "plot_id": pid,
                        "date": cal_date.isoformat(),
                        "doy": doy,
                        "ndvi": med_ndvi,
                        "n_clear": n_clear,
                        "n_mask": n_mask,
                    })

                    # Check if inside standard-season span
                    if d_season_start <= cal_date <= d_season_end:
                        usable_dates_season.append(cal_date)

            usable_dates_season.sort()
            n_usable = len(usable_dates_season)

            # Inclusion criteria per prereg_S section 3:
            # - >= 6 usable dates
            # - max gap between consecutive usable dates <= 30 days
            # - first usable date <= 30 days after season start
            # - last usable date >= season end - 30 days (end edge gap <= 30 days)
            reasons = []
            if n_usable < 6:
                reasons.append(f"usable_dates<{6}(n={n_usable})")
                start_edge_gap = (usable_dates_season[0] - d_season_start).days if n_usable > 0 else 999
                end_edge_gap = (d_season_end - usable_dates_season[-1]).days if n_usable > 0 else 999
                max_gap = max([(usable_dates_season[i+1] - usable_dates_season[i]).days for i in range(n_usable - 1)]) if n_usable > 1 else 999
            else:
                start_edge_gap = (usable_dates_season[0] - d_season_start).days
                end_edge_gap = (d_season_end - usable_dates_season[-1]).days
                gaps = [(usable_dates_season[i+1] - usable_dates_season[i]).days for i in range(n_usable - 1)]
                max_gap = max(gaps) if gaps else 0

                if start_edge_gap > 30:
                    reasons.append(f"start_edge_gap>{30}({start_edge_gap}d)")
                if end_edge_gap > 30:
                    reasons.append(f"end_edge_gap>{30}({end_edge_gap}d)")
                if max_gap > 30:
                    reasons.append(f"max_gap>{30}({max_gap}d)")

            included = (len(reasons) == 0)
            excl_str = "NONE" if included else "; ".join(reasons)

            row_qc_records.append({
                "unique_id": uid,
                "plot_id": pid,
                "crop": row["CROP"],
                "season": season_str,
                "year": yr,
                "river_part": row["RIVER_PART"],
                "area_acres": float(row["AREA"]),
                "n_mask": n_mask,
                "n_scenes_total": n_scenes_total,
                "n_usable_dates": n_usable,
                "first_usable_date": usable_dates_season[0].isoformat() if n_usable > 0 else "NONE",
                "last_usable_date": usable_dates_season[-1].isoformat() if n_usable > 0 else "NONE",
                "start_edge_gap": start_edge_gap,
                "end_edge_gap": end_edge_gap,
                "max_gap": max_gap,
                "included": included,
                "exclusion_reason": excl_str,
            })

            if (idx + 1) % 150 == 0 or (idx + 1) == total_rows:
                print(f"  Processed {idx + 1} / {total_rows} rows ({time.time() - t_cat:.1f}s)")

    # 1. Save NDVI series
    df_ndvi = pd.DataFrame(all_ndvi_records)
    OUT_SERIES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_ndvi.to_csv(OUT_SERIES_CSV, index=False)
    print(f"\n[OK] Saved {OUT_SERIES_CSV} ({len(df_ndvi)} rows across {df_ndvi['unique_id'].nunique()} sequences)")

    # 2. Save Row QC
    df_qc = pd.DataFrame(row_qc_records)
    OUT_QC_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_qc.to_csv(OUT_QC_CSV, index=False)
    n_inc = int(df_qc["included"].sum())
    n_exc = len(df_qc) - n_inc
    n_inc_plots = int(df_qc[df_qc["included"]]["plot_id"].nunique())
    print(f"[OK] Saved {OUT_QC_CSV}")
    print(f"Inclusion summary: {n_inc} / {len(df_qc)} rows included ({n_inc/len(df_qc)*100:.1f}%), {n_inc_plots} unique plots.")
    print(f"Exclusion summary: {n_exc} rows excluded.")
    print("Exclusion reasons breakdown:")
    print(df_qc["exclusion_reason"].value_counts().head(10))

    # 3. Step 5: Range Audit (usable scenes)
    print("\n=== STEP 5: NDVI RANGE AUDIT ===")
    df_ndvi["year"] = pd.to_datetime(df_ndvi["date"]).dt.year
    range_rows = []
    for y in sorted(df_ndvi["year"].unique()):
        sub_y = df_ndvi[df_ndvi["year"] == y]
        vals = sub_y["ndvi"].values
        n_sc = len(vals)
        share_gt_1 = float(np.mean(vals > 1.0))
        share_lt_0 = float(np.mean(vals < 0.0))
        share_lt_neg03 = float(np.mean(vals < -0.3))
        
        range_rows.append({
            "year": y,
            "n_usable_scenes": n_sc,
            "ndvi_min": float(np.min(vals)),
            "ndvi_p1": float(np.percentile(vals, 1)),
            "ndvi_median": float(np.percentile(vals, 50)),
            "ndvi_p99": float(np.percentile(vals, 99)),
            "ndvi_max": float(np.max(vals)),
            "share_gt_1_0": share_gt_1,
            "share_lt_0_0": share_lt_0,
            "share_lt_minus_0_3": share_lt_neg03,
            "range_gate_passed": bool(share_gt_1 <= 0.01),
        })

    df_range = pd.DataFrame(range_rows)
    OUT_RANGE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_range.to_csv(OUT_RANGE_CSV, index=False)
    print(f"[OK] Saved range audit to {OUT_RANGE_CSV}")
    print(df_range[["year", "n_usable_scenes", "ndvi_min", "ndvi_p1", "ndvi_median", "ndvi_p99", "ndvi_max", "share_gt_1_0", "share_lt_0_0"]])

    # Selection bias comparison table (ext_sickle_selection_bias.csv)
    bias_rows = []
    # By season
    for s in sorted(paddy["STANDARD_SEASON"].unique()):
        sub = df_qc[df_qc["season"] == s]
        bias_rows.append({
            "dimension": "season",
            "category": s,
            "total_rows": len(sub),
            "included_rows": int(sub["included"].sum()),
            "excluded_rows": int((~sub["included"]).sum()),
            "inclusion_rate": float(sub["included"].mean()),
        })
    # By year
    for y in sorted(paddy["YEAR"].unique()):
        sub = df_qc[df_qc["year"] == y]
        bias_rows.append({
            "dimension": "year",
            "category": str(int(y)),
            "total_rows": len(sub),
            "included_rows": int(sub["included"].sum()),
            "excluded_rows": int((~sub["included"]).sum()),
            "inclusion_rate": float(sub["included"].mean()),
        })
    # By river part
    for rp in sorted(paddy["RIVER_PART"].dropna().unique()):
        sub = df_qc[df_qc["river_part"] == rp]
        bias_rows.append({
            "dimension": "river_part",
            "category": rp,
            "total_rows": len(sub),
            "included_rows": int(sub["included"].sum()),
            "excluded_rows": int((~sub["included"]).sum()),
            "inclusion_rate": float(sub["included"].mean()),
        })

    df_bias = pd.DataFrame(bias_rows)
    OUT_BIAS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_bias.to_csv(OUT_BIAS_CSV, index=False)
    print(f"[OK] Saved selection bias table to {OUT_BIAS_CSV}")

    # 4. Step 6: Plot 6 example NDVI curves
    print(f"\n--- Generating Figure {OUT_FIG} ---")
    # Select 6 included rows with good event dates
    inc_uids = df_qc[df_qc["included"]]["unique_id"].tolist()
    example_uids = []
    for u in inc_uids:
        r = paddy[paddy["UNIQUE_ID"] == u].iloc[0]
        s_date = parse_cal_date(r["SOWING_DATE"])
        h_date = parse_cal_date(r["HARVESTING_DATE"])
        if s_date is not None and h_date is not None:
            example_uids.append(u)
        if len(example_uids) >= 6:
            break

    if len(example_uids) < 6:
        example_uids = inc_uids[:6]

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), dpi=250)
    axes = axes.flatten()

    for ax_idx, uid in enumerate(example_uids):
        ax = axes[ax_idx]
        r = paddy[paddy["UNIQUE_ID"] == uid].iloc[0]
        sub_ndvi = df_ndvi[df_ndvi["unique_id"] == uid].sort_values(by="date")
        
        dates = [datetime.date.fromisoformat(d) for d in sub_ndvi["date"]]
        ndvis = sub_ndvi["ndvi"].values
        
        ax.plot(dates, ndvis, "o-", color="#1f77b4", linewidth=1.5, markersize=5, label="Sentinel-2 NDVI", zorder=3)

        # Plot recorded dates
        s_date = parse_cal_date(r["SOWING_DATE"])
        t_date = parse_cal_date(r["TRANSPLANTING_DATE"])
        h_date = parse_cal_date(r["HARVESTING_DATE"])

        if s_date is not None:
            ax.axvline(s_date, color="#2ca02c", linestyle="--", linewidth=1.4, label=f"Sowing ({s_date.strftime('%b %d')})")
        if t_date is not None:
            ax.axvline(t_date, color="#ff7f0e", linestyle=":", linewidth=1.4, label=f"Transplant ({t_date.strftime('%b %d')})")
        if h_date is not None:
            ax.axvline(h_date, color="#d62728", linestyle="-.", linewidth=1.4, label=f"Harvest ({h_date.strftime('%b %d')})")

        ax.set_title(f"UID {uid} | Plot {r['PLOT_ID']:.0f} | Season: {r['STANDARD_SEASON']} {int(r['YEAR'])} ({r['RIVER_PART']})", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Median NDVI", fontsize=9)
        ax.set_ylim(-0.1, 1.0)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=7.5, framealpha=0.85)

    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[OK] Saved figure to {OUT_FIG}")

    return df_ndvi, df_qc, df_range, df_bias

if __name__ == "__main__":
    extract_sickle_ndvi()
