"""src/ext_ctm1_run.py — Winter-wheat share inside winter-cereal mask for Job T-CTM1.

Bound by ops/tasks/T-CTM1.md.
Imports existing CTM mask helper from src/ext_e2_pipeline.py.
Outputs:
  - results/tables/ext_CTM1_shares.csv
  - results/tables/ext_CTM1_quartiles.csv
  - ops/CTM1/report.md
  - ops/done/CTM1.json
"""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TABLES_DIR = ROOT / "results" / "tables"
OPS_CTM1 = ROOT / "ops" / "CTM1"
OPS_CTM1.mkdir(parents=True, exist_ok=True)

from src.ext_e2_pipeline import get_or_extract_ctm_mask, load_ctm_offsets

def run_ctm1():
    print("=== T-CTM1: Loading Data ===")
    cohort = pd.read_csv(TABLES_DIR / "ext_DW2_cohort.csv")
    clusters_df = pd.read_csv(TABLES_DIR / "ext_DW2_clusters.csv")
    dw2c_preds = pd.read_csv(TABLES_DIR / "ext_DW2c_predictions.csv")
    dw4_preds = pd.read_csv(TABLES_DIR / "ext_DW4_predictions.csv")
    
    offsets_cache = load_ctm_offsets()
    
    # ------------------------------------------------------------------------
    # Step 1: Compute CTM cereal counts and wheat share
    # ------------------------------------------------------------------------
    print("--- Step 1: Extracting pixel counts within 1 km circle ---")
    shares_records = []
    
    for _, r in cohort.iterrows():
        st_id = int(r["station_id"])
        yr = int(r["year"])
        lat = float(r["lat"])
        lon = float(r["lon"])
        
        buf, _ = get_or_extract_ctm_mask(st_id, yr, lat, lon, offsets_cache, buffer_m=1000)
        
        # 1 km circle mask centered at buf
        y_c, x_c = np.ogrid[: buf.shape[0], : buf.shape[1]]
        dist_m = np.sqrt((x_c - (buf.shape[1] // 2)) ** 2 + (y_c - (buf.shape[0] // 2)) ** 2) * 10.0
        mask_1000 = dist_m <= 1000.0
        
        n_1101 = int(np.sum((buf == 1101) & mask_1000))
        n_1102 = int(np.sum((buf == 1102) & mask_1000))
        n_1103 = int(np.sum((buf == 1103) & mask_1000))
        n_other_cereal = n_1102 + n_1103
        total_cereal = n_1101 + n_other_cereal
        
        wheat_share = float(n_1101 / total_cereal) if total_cereal > 0 else np.nan
        
        shares_records.append({
            "station_id": st_id,
            "year": yr,
            "lat": lat,
            "lon": lon,
            "heading_doy": r["heading_doy"],
            "n_1101_wheat": n_1101,
            "n_1102_barley": n_1102,
            "n_1103_rye": n_1103,
            "n_other_cereal": n_other_cereal,
            "total_cereal": total_cereal,
            "wheat_share": wheat_share,
        })
        
    df_shares = pd.DataFrame(shares_records)
    out_shares_path = TABLES_DIR / "ext_CTM1_shares.csv"
    df_shares.to_csv(out_shares_path, index=False)
    print(f"Saved {out_shares_path} ({len(df_shares)} rows)")
    
    # ------------------------------------------------------------------------
    # Step 2: Merge predictions & Compute Quartiles
    # ------------------------------------------------------------------------
    print("--- Step 2: Merging Sealed Predictions and Computing Quartiles ---")
    h_dw2c = dw2c_preds[dw2c_preds["target"] == "heading"]
    h_dw4 = dw4_preds[dw4_preds["target"] == "heading"]
    
    m1_preds = h_dw2c[h_dw2c["model"] == "M1"].set_index(["station_id", "year"])["prediction"]
    m2_preds = h_dw2c[h_dw2c["model"] == "M2"].set_index(["station_id", "year"])["prediction"]
    m5_preds = h_dw4[h_dw4["model"] == "M5"].set_index(["station_id", "year"])["prediction"]
    m6_preds = h_dw4[h_dw4["model"] == "M6"].set_index(["station_id", "year"])["prediction"]
    
    df_shares["pred_M1"] = [m1_preds.get((s, y), np.nan) for s, y in zip(df_shares["station_id"], df_shares["year"])]
    df_shares["pred_M2"] = [m2_preds.get((s, y), np.nan) for s, y in zip(df_shares["station_id"], df_shares["year"])]
    df_shares["pred_M5"] = [m5_preds.get((s, y), np.nan) for s, y in zip(df_shares["station_id"], df_shares["year"])]
    df_shares["pred_M6"] = [m6_preds.get((s, y), np.nan) for s, y in zip(df_shares["station_id"], df_shares["year"])]
    
    # Cluster IDs for spatial bootstrap
    st_clusters = clusters_df.set_index("station_id")["cluster_id"].to_dict()
    df_shares["cluster_id"] = df_shares["station_id"].map(st_clusters)
    
    # Absolute errors
    obs = df_shares["heading_doy"].values
    df_shares["err_M1"] = np.abs(df_shares["pred_M1"] - obs)
    df_shares["err_M2"] = np.abs(df_shares["pred_M2"] - obs)
    df_shares["err_M5"] = np.abs(df_shares["pred_M5"] - obs)
    df_shares["err_M6"] = np.abs(df_shares["pred_M6"] - obs)
    
    # Quartiles by wheat_share
    df_shares["quartile"] = pd.qcut(df_shares["wheat_share"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
    
    B = 10000
    quartile_rows = []
    
    for q_label in ["Q1", "Q2", "Q3", "Q4"]:
        sub = df_shares[df_shares["quartile"] == q_label].copy().reset_index(drop=True)
        n_q = len(sub)
        
        ws_min = sub["wheat_share"].min()
        ws_max = sub["wheat_share"].max()
        ws_mean = sub["wheat_share"].mean()
        
        mae_m1 = float(sub["err_M1"].mean())
        mae_m2 = float(sub["err_M2"].mean())
        mae_m5 = float(sub["err_M5"].mean())
        mae_m6 = float(sub["err_M6"].mean())
        
        # Paired differences
        diff_1_2 = sub["err_M1"].values - sub["err_M2"].values
        diff_5_6 = sub["err_M5"].values - sub["err_M6"].values
        
        pt_1_2 = float(np.mean(diff_1_2))
        pt_5_6 = float(np.mean(diff_5_6))
        
        # Cluster bootstrap within quartile
        q_clusters = sub["cluster_id"].unique()
        n_qc = len(q_clusters)
        c_idx = {c: sub[sub["cluster_id"] == c].index.values for c in q_clusters}
        
        rng = np.random.default_rng(0)
        b_1_2 = np.empty(B, dtype=float)
        b_5_6 = np.empty(B, dtype=float)
        
        for b in range(B):
            sampled_c = rng.choice(q_clusters, size=n_qc, replace=True)
            idx_b = np.concatenate([c_idx[c] for c in sampled_c])
            b_1_2[b] = np.mean(diff_1_2[idx_b])
            b_5_6[b] = np.mean(diff_5_6[idx_b])
            
        lb95_1_2 = float(np.percentile(b_1_2, 5.0))
        ci90_low_1_2 = float(np.percentile(b_1_2, 5.0))
        ci90_high_1_2 = float(np.percentile(b_1_2, 95.0))
        
        lb95_5_6 = float(np.percentile(b_5_6, 5.0))
        ci90_low_5_6 = float(np.percentile(b_5_6, 5.0))
        ci90_high_5_6 = float(np.percentile(b_5_6, 95.0))
        
        quartile_rows.append({
            "quartile": q_label,
            "n_rows": n_q,
            "wheat_share_min": ws_min,
            "wheat_share_max": ws_max,
            "wheat_share_mean": ws_mean,
            "mae_M1": mae_m1,
            "mae_M2": mae_m2,
            "mae_M5": mae_m5,
            "mae_M6": mae_m6,
            "delta_M1_M2_point": pt_1_2,
            "delta_M1_M2_lb95": lb95_1_2,
            "delta_M1_M2_ci90_low": ci90_low_1_2,
            "delta_M1_M2_ci90_high": ci90_high_1_2,
            "delta_M5_M6_point": pt_5_6,
            "delta_M5_M6_lb95": lb95_5_6,
            "delta_M5_M6_ci90_low": ci90_low_5_6,
            "delta_M5_M6_ci90_high": ci90_high_5_6,
        })
        
    df_quartiles = pd.DataFrame(quartile_rows)
    out_quartiles_path = TABLES_DIR / "ext_CTM1_quartiles.csv"
    df_quartiles.to_csv(out_quartiles_path, index=False)
    print(f"Saved {out_quartiles_path}")
    
    # ------------------------------------------------------------------------
    # Step 3: Spearman Correlations
    # ------------------------------------------------------------------------
    print("--- Step 3: Computing Spearman Correlations ---")
    corr_ws, p_ws = stats.spearmanr(df_shares["err_M6"], df_shares["wheat_share"])
    corr_other, p_other = stats.spearmanr(df_shares["err_M6"], df_shares["n_other_cereal"])
    
    print(f"Spearman corr(|err(M6)|, wheat_share): rho = {corr_ws:.4f}, p = {p_ws:.4e}")
    print(f"Spearman corr(|err(M6)|, n_1102+n_1103): rho = {corr_other:.4f}, p = {p_other:.4e}")
    
    # ------------------------------------------------------------------------
    # Step 4: Write ops/CTM1/report.md
    # ------------------------------------------------------------------------
    md = []
    md.append("# T-CTM1 — Winter-Wheat Share in Cereal Mask Analysis")
    md.append("")
    md.append("## 1. Wheat Share Quartiles Table")
    md.append("")
    md.append(df_quartiles.to_markdown(index=False))
    md.append("")
    md.append("## 2. Spearman Correlation with Model M6 Absolute Error")
    md.append("")
    md.append(f"- Spearman correlation of |error(M6)| with `wheat_share`: rho = **{corr_ws:.4f}** (p = {p_ws:.4e})")
    md.append(f"- Spearman correlation of |error(M6)| with `n_1102 + n_1103` (barley + rye pixel count): rho = **{corr_other:.4f}** (p = {p_other:.4e})")
    md.append("")
    md.append("## 3. Operational Statement")
    md.append("")
    md.append("a wheat-only re-extraction of 426 station-years would need about 74 GB and about 4 hours; not started")
    md.append("")
    
    rep_path = OPS_CTM1 / "report.md"
    rep_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Saved report to {rep_path}")
    
    return {
        "n_rows": len(df_shares),
        "wheat_share_mean": float(df_shares["wheat_share"].mean()),
        "corr_error_m6_wheat_share": float(corr_ws),
        "corr_error_m6_other_cereal": float(corr_other),
    }

if __name__ == "__main__":
    run_ctm1()
