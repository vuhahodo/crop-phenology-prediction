"""src/ext_desc1_run.py — Descriptive analysis runner for Job T-DESC1.

Performs Items 2, 3, and 4 as specified in ops/tasks/T-DESC1.md (Scope Update 12:10).
Outputs:
  - results/tables/ext_DESC1_fallbacks.csv
  - results/tables/ext_DESC1_per_year.csv
  - results/tables/ext_DESC1_secondary_endpoints.csv
  - results/tables/ext_DESC1_secondary_contrasts.csv
  - ops/DESC1/report.md
"""
from __future__ import annotations

import pathlib
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results" / "tables"
OPS_DESC1 = ROOT / "ops" / "DESC1"
OPS_DESC1.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
cohort = pd.read_csv(TABLES_DIR / "ext_DW2_cohort.csv")
dw2c_preds = pd.read_csv(TABLES_DIR / "ext_DW2c_predictions.csv")
dw4_preds = pd.read_csv(TABLES_DIR / "ext_DW4_predictions.csv")
dw5_preds = pd.read_csv(TABLES_DIR / "ext_DW5_predictions.csv")
dw5_meta = pd.read_csv(TABLES_DIR / "ext_DW5_meta.csv")
dw3_preds = pd.read_csv(TABLES_DIR / "ext_DW3_predictions.csv")

dw5_meta["selected"] = dw5_meta["selected"].astype(str).str.strip('"')

target_map = {
    "heading": "heading_doy",
    "yellow_ripeness": "yellow_ripeness_doy",
    "harvest": "harvest_doy",
}

# Average S1 and S2 seeds in DW3 to get unified S1 and S2 predictions
dw3_records = []
for (cell_id, st_id, yr, target), grp in dw3_preds.groupby(["cell_id", "station_id", "year", "target"]):
    for base_m in ["S1", "S2"]:
        sub_m = grp[grp["model"].str.startswith(f"{base_m}_s")]
        if len(sub_m) > 0:
            dw3_records.append({
                "cell_id": cell_id,
                "station_id": st_id,
                "year": yr,
                "target": target,
                "model": base_m,
                "prediction": sub_m["prediction"].mean(),
                "fallback_used": False,
            })
df_dw3_avg = pd.DataFrame(dw3_records)

# ----------------------------------------------------------------------------
# Item 2: Fallback Accounting (heading)
# ----------------------------------------------------------------------------
# Build SEL predictions for heading
h_meta = dw5_meta[dw5_meta["target"] == "heading"]
h_dw5_preds = dw5_preds[dw5_preds["target"] == "heading"]
sel_heading_rows = []
for _, r in h_meta.iterrows():
    cid = r["cell_id"]
    winner = r["selected"]
    sub = h_dw5_preds[(h_dw5_preds["cell_id"] == cid) & (h_dw5_preds["model"] == winner)].copy()
    sub["model"] = "SEL"
    sel_heading_rows.append(sub)
df_sel_heading = pd.concat(sel_heading_rows, ignore_index=True)

# Combine heading predictions for fallback models: M5, M6, K3, K4, K5, SEL
fb_models_preds = []
# M5, M6 from DW4
for m in ["M5", "M6"]:
    sub = dw4_preds[(dw4_preds["target"] == "heading") & (dw4_preds["model"] == m)].copy()
    fb_models_preds.append(sub[["station_id", "year", "target", "model", "prediction", "fallback_used"]])

# K3, K4, K5 from DW5
for m in ["K3", "K4", "K5"]:
    sub = dw5_preds[(dw5_preds["target"] == "heading") & (dw5_preds["model"] == m)].copy()
    fb_models_preds.append(sub[["station_id", "year", "target", "model", "prediction", "fallback_used"]])

# SEL
fb_models_preds.append(df_sel_heading[["station_id", "year", "target", "model", "prediction", "fallback_used"]])

df_fb_all = pd.concat(fb_models_preds, ignore_index=True)
df_fb_all = df_fb_all.merge(cohort[["station_id", "year", "heading_doy"]], on=["station_id", "year"])
df_fb_all["abs_err"] = (df_fb_all["prediction"] - df_fb_all["heading_doy"]).abs()

fallback_summary = []
for m in ["M5", "M6", "K3", "K4", "K5", "SEL"]:
    sub = df_fb_all[df_fb_all["model"] == m]
    total_n = len(sub)
    fb_sub = sub[sub["fallback_used"] == True]
    comp_sub = sub[sub["fallback_used"] == False]
    
    n_fb = len(fb_sub)
    n_comp = len(comp_sub)
    mae_fb = fb_sub["abs_err"].mean() if n_fb > 0 else np.nan
    mae_comp = comp_sub["abs_err"].mean() if n_comp > 0 else np.nan
    mae_total = sub["abs_err"].mean()
    
    notes = ""
    if m in ["M5", "M6"]:
        notes = "Same 38 unique rows; verdict key 76 is sum across both models"
    elif m == "SEL":
        notes = "Inherited fallback from winning inner models (56 rows); sealed evaluator reported 0"
        
    fallback_summary.append({
        "model": m,
        "endpoint": "heading",
        "total_rows": total_n,
        "fallback_rows": n_fb,
        "fallback_share": n_fb / total_n,
        "complete_rows": n_comp,
        "mae_fallback_rows": mae_fb,
        "mae_complete_rows": mae_comp,
        "mae_overall": mae_total,
        "notes": notes,
    })

df_fallback_out = pd.DataFrame(fallback_summary)
out_fb_path = TABLES_DIR / "ext_DESC1_fallbacks.csv"
df_fallback_out.to_csv(out_fb_path, index=False)
print(f"Saved {out_fb_path}")

# ----------------------------------------------------------------------------
# Item 3: Per-Year MAE Table (Heading)
# ----------------------------------------------------------------------------
# Models to include: M0, M1, M2, M5, M6, M7, S1, S2, K0, K1, K2, K3, K4, K5, SEL
all_heading_preds = []

# M0, M1, M2 from DW2c
for m in ["M0", "M1", "M2"]:
    sub = dw2c_preds[(dw2c_preds["target"] == "heading") & (dw2c_preds["model"] == m)].copy()
    all_heading_preds.append(sub[["station_id", "year", "model", "prediction"]])

# M5, M6, M7 from DW4
for m in ["M5", "M6", "M7"]:
    sub = dw4_preds[(dw4_preds["target"] == "heading") & (dw4_preds["model"] == m)].copy()
    all_heading_preds.append(sub[["station_id", "year", "model", "prediction"]])

# S1, S2 from DW3 avg
for m in ["S1", "S2"]:
    sub = df_dw3_avg[(df_dw3_avg["target"] == "heading") & (df_dw3_avg["model"] == m)].copy()
    all_heading_preds.append(sub[["station_id", "year", "model", "prediction"]])

# K0..K5 from DW5
for m in ["K0", "K1", "K2", "K3", "K4", "K5"]:
    sub = dw5_preds[(dw5_preds["target"] == "heading") & (dw5_preds["model"] == m)].copy()
    all_heading_preds.append(sub[["station_id", "year", "model", "prediction"]])

# SEL
all_heading_preds.append(df_sel_heading[["station_id", "year", "model", "prediction"]])

df_h_all = pd.concat(all_heading_preds, ignore_index=True)
df_h_all = df_h_all.merge(cohort[["station_id", "year", "heading_doy"]], on=["station_id", "year"])
df_h_all["abs_err"] = (df_h_all["prediction"] - df_h_all["heading_doy"]).abs()

per_year_rows = []
model_order = ["M0", "M1", "M2", "M5", "M6", "M7", "S1", "S2", "K0", "K1", "K2", "K3", "K4", "K5", "SEL"]

for m in model_order:
    sub = df_h_all[df_h_all["model"] == m]
    if len(sub) == 0:
        continue
    y_maes = sub.groupby("year")["abs_err"].mean().to_dict()
    overall_mae = sub["abs_err"].mean()
    
    worst_yr = max(y_maes, key=y_maes.get)
    best_yr = min(y_maes, key=y_maes.get)
    
    per_year_rows.append({
        "model": m,
        "overall_mae": overall_mae,
        "mae_2018": y_maes.get(2018, np.nan),
        "mae_2019": y_maes.get(2019, np.nan),
        "mae_2020": y_maes.get(2020, np.nan),
        "mae_2021": y_maes.get(2021, np.nan),
        "mae_2022": y_maes.get(2022, np.nan),
        "worst_year": worst_yr,
        "worst_year_mae": y_maes[worst_yr],
        "best_year": best_yr,
        "best_year_mae": y_maes[best_yr],
    })

df_per_year_out = pd.DataFrame(per_year_rows)
out_yr_path = TABLES_DIR / "ext_DESC1_per_year.csv"
df_per_year_out.to_csv(out_yr_path, index=False)
print(f"Saved {out_yr_path}")

# ----------------------------------------------------------------------------
# Item 4: Secondary Endpoints (yellow_ripeness & harvest)
# ----------------------------------------------------------------------------
# Models from ext_DW5_metrics.csv
df5_metrics = pd.read_csv(TABLES_DIR / "ext_DW5_metrics.csv")
sec_metrics = df5_metrics[df5_metrics["target"].isin(["yellow_ripeness", "harvest"])].copy()
sec_metrics = sec_metrics.rename(columns={"target": "endpoint"})
sec_summary_out = sec_metrics[["endpoint", "model", "n", "fallback_rows", "mae", "median_ae", "signed_bias", "share_within_7d", "share_within_14d"]]
out_sec_path = TABLES_DIR / "ext_DESC1_secondary_endpoints.csv"
sec_summary_out.to_csv(out_sec_path, index=False)
print(f"Saved {out_sec_path}")

# Paired contrasts from sealed bootstrap tables
boot_files = [
    ("DW2c", TABLES_DIR / "ext_DW2c_bootstrap.csv"),
    ("DW3", TABLES_DIR / "ext_DW3_bootstrap.csv"),
    ("DW4", TABLES_DIR / "ext_DW4_bootstrap.csv"),
    ("DW5", TABLES_DIR / "ext_DW5_bootstrap.csv"),
]

sec_contrasts = []
for stage, p in boot_files:
    if not p.exists():
        continue
    b_df = pd.read_csv(p)
    b_sec = b_df[b_df["target"].isin(["yellow_ripeness", "harvest"])]
    for _, r in b_sec.iterrows():
        # determine confidence interval low/high columns
        ci_low = r.get("ci_two_sided_90_low", r.get("ci90_low", np.nan))
        ci_high = r.get("ci_two_sided_90_high", r.get("ci90_high", np.nan))
        lb95 = r.get("one_sided_95_lb", r.get("lb95_one_sided", np.nan))
        
        sec_contrasts.append({
            "stage": stage,
            "endpoint": r["target"],
            "model_a": r["model_a"],
            "model_b": r["model_b"],
            "contrast": f"{r['model_a']} - {r['model_b']}",
            "mae_a": r["mae_a"],
            "mae_b": r["mae_b"],
            "point_delta": r["point_delta"],
            "lb95": lb95,
            "ci90_low": ci_low,
            "ci90_high": ci_high,
        })

df_sec_contrasts = pd.DataFrame(sec_contrasts)
out_contrasts_path = TABLES_DIR / "ext_DESC1_secondary_contrasts.csv"
df_sec_contrasts.to_csv(out_contrasts_path, index=False)
print(f"Saved {out_contrasts_path} ({len(df_sec_contrasts)} contrasts)")

# ----------------------------------------------------------------------------
# Generate ops/DESC1/report.md
# ----------------------------------------------------------------------------
md = []
md.append("# T-DESC1 — Descriptive Benchmark Tables")
md.append("")
md.append("Scope: Items 2, 3, and 4 (Items 1 and 5 produced in prior audit).")
md.append("")
md.append("## Item 2: Fallback Accounting (Heading)")
md.append("")
md.append(df_fallback_out.to_markdown(index=False))
md.append("")
md.append("## Item 3: Per-Year MAE Performance (Heading)")
md.append("")
md.append(df_per_year_out.to_markdown(index=False))
md.append("")
md.append("## Item 4A: Secondary Endpoints Performance (Yellow Ripeness & Harvest)")
md.append("")
md.append(sec_summary_out.to_markdown(index=False))
md.append("")
md.append(f"## Item 4B: Paired Contrasts in Sealed Bootstrap Tables ({len(df_sec_contrasts)} Total Contrasts)")
md.append("")
md.append(f"- Yellow Ripeness Contrasts: {len(df_sec_contrasts[df_sec_contrasts['endpoint'] == 'yellow_ripeness'])}")
md.append(f"- Harvest Contrasts: {len(df_sec_contrasts[df_sec_contrasts['endpoint'] == 'harvest'])}")
md.append("")
md.append(df_sec_contrasts.to_markdown(index=False))
md.append("")

report_path = OPS_DESC1 / "report.md"
report_path.write_text("\n".join(md), encoding="utf-8")
print(f"Saved {report_path}")
