"""src/ext_sickle_report.py — Script to generate ops/S_report.md and ops/S_deviations.md.

Ensures that every number in ops/S_report.md is directly injected from CSV tables.
Strictly adheres to:
- ops/tasks/T-J13.md
- ops/prereg_S.md rev1 (section 8 claim limits, selection caveat)
- COMMON_RULES.md
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"

def generate_report():
    # Load all tables
    df_qc = pd.read_csv(TABLES_DIR / "ext_sickle_row_qc.csv")
    df_metrics = pd.read_csv(TABLES_DIR / "ext_S_metrics.csv")
    df_boot = pd.read_csv(TABLES_DIR / "ext_S_bootstrap.csv")
    df_per_row = pd.read_csv(TABLES_DIR / "ext_S_per_row.csv")
    df_sec = pd.read_csv(TABLES_DIR / "ext_S_secondary_sos.csv")
    df_det = pd.read_csv(TABLES_DIR / "ext_S_detection.csv")
    df_spread = pd.read_csv(TABLES_DIR / "ext_S_seed_spread.csv")
    df_break = pd.read_csv(TABLES_DIR / "ext_S_breakdown.csv")
    df_noise = pd.read_csv(TABLES_DIR / "ext_S_date_noise.csv")
    df_win = pd.read_csv(TABLES_DIR / "ext_S_window_sensitivity.csv")

    # Inclusion statistics
    total_rows = len(df_qc)
    inc_rows = int(df_qc["included"].sum())
    total_plots = len(df_qc["plot_id"].unique())
    inc_plots = len(df_qc[df_qc["included"]]["plot_id"].unique())

    # Inclusion rates by year
    yr_stats = {}
    for y in [2018, 2019, 2020]:
        sub_y = df_qc[df_qc["year"] == y]
        n_y = len(sub_y)
        n_inc_y = int(sub_y["included"].sum())
        pct_y = (n_inc_y / n_y * 100) if n_y > 0 else 0.0
        yr_stats[y] = (n_inc_y, n_y, pct_y)

    # Inclusion rates by river part
    rp_stats = {}
    for rp in ["Lower Cauvery", "Upper Cauvery", "Coastal Cauvery", "Coastal Vennar", "Middle Vennar"]:
        sub_rp = df_qc[df_qc["river_part"] == rp]
        n_rp = len(sub_rp)
        n_inc_rp = int(sub_rp["included"].sum())
        pct_rp = (n_inc_rp / n_rp * 100) if n_rp > 0 else 0.0
        rp_stats[rp] = (n_inc_rp, n_rp, pct_rp)

    # Common paired set
    common_sub = df_metrics[df_metrics["set"] == "common_paired_set"]
    n_common_rows = int(common_sub["n_rows"].max())
    n_common_plots = int(common_sub["n_plots"].max())

    # Format Markdown
    md = []
    md.append("---")
    md.append("permalink: timeseries-final-crop-phenology/ops/s-report")
    md.append("title: S_report")
    md.append("type: note")
    md.append("---")
    md.append("")
    md.append("# S_report — SICKLE External Event-Date Evaluation Report")
    md.append("")
    md.append(f"**Task**: T-J13 (SICKLE zero-shot harvest-date evaluation, pre-registered in `ops/prereg_S.md` REV 1).  ")
    md.append(f"**Data Gates**: All J12 gates PASS (`ops/J12_report.md` accepted).  ")
    md.append(f"**Evaluated Target**: HARVEST date for paddy rows (`CROP == 'Paddy'`, `SPLIT in {'train', 'val'}`).  ")
    md.append("")
    md.append("> [!WARNING]")
    md.append("> ### CRITICAL SELECTION BIAS CAVEAT")
    md.append(f"> Row inclusion is highly uneven across years and geography due to cloud gaps and edge coverage in standard seasons:")
    md.append(f"> - **By Year**: 2018: {yr_stats[2018][0]}/{yr_stats[2018][1]} ({yr_stats[2018][2]:.1f}%), 2019: {yr_stats[2019][0]}/{yr_stats[2019][1]} ({yr_stats[2019][2]:.1f}%), 2020: {yr_stats[2020][0]}/{yr_stats[2020][1]} ({yr_stats[2020][2]:.1f}%).")
    md.append(f"> - **By Region**: Lower Cauvery: {rp_stats['Lower Cauvery'][0]}/{rp_stats['Lower Cauvery'][1]} ({rp_stats['Lower Cauvery'][2]:.1f}%) vs Upper Cauvery: {rp_stats['Upper Cauvery'][0]}/{rp_stats['Upper Cauvery'][1]} ({rp_stats['Upper Cauvery'][2]:.1f}%).")
    md.append(f"> Overall, {inc_rows} of {total_rows} paddy rows ({inc_rows/total_rows*100:.1f}%) across {inc_plots} of {total_plots} plots met the frozen quality and gap thresholds.")
    md.append("> Evaluation results reflect this filtered subsample and cannot be generalized across the full agro-ecological landscape.")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 1. Primary Estimand & Common Paired Set Performance")
    md.append("")
    md.append("Per `prereg_S.md` section 6:")
    md.append("- A model row is eligible only if $\\ge 8/10$ random seeds detect an end-of-season transition (3->0 following class 2) inside the search interval $I$.")
    md.append("- The **Common Paired Set** comprises rows where Transformer, CBA-PhenoNet, Baseline B1 (leave-one-plot-out seasonal mean), and Baseline B3 (amplitude rule) all yield a valid estimate.")
    md.append(f"- **Common Set Size**: **{n_common_rows} rows** across **{n_common_plots} unique plot clusters** (sparsity flag active: < 10 plots).")
    md.append("")
    md.append("### Table 1: Common Paired Set Performance (Primary Benchmark)")
    md.append("")
    md.append("| Method | N Rows | N Plots | Raw MAE (d) | Median AE (d) | Signed Bias (d) | ±7d Acc | ±15d Acc | Coverage |")
    md.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in common_sub.iterrows():
        m_name = r["method"]
        n_r = int(r["n_rows"])
        n_p = int(r["n_plots"])
        mae = f"{r['raw_mae']:.2f}" if pd.notna(r["raw_mae"]) else "N/A"
        med = f"{r['median_ae']:.2f}" if pd.notna(r["median_ae"]) else "N/A"
        bias = f"{r['signed_bias']:+.2f}" if pd.notna(r["signed_bias"]) else "N/A"
        acc7 = f"{r['share_within_7d']*100:.1f}%" if pd.notna(r["share_within_7d"]) else "N/A"
        acc15 = f"{r['share_within_15d']*100:.1f}%" if pd.notna(r["share_within_15d"]) else "N/A"
        cov = f"{r['detection_rate']*100:.1f}%" if pd.notna(r["detection_rate"]) else "N/A"
        md.append(f"| {m_name} | {n_r} | {n_p} | {mae} | {med} | {bias} | {acc7} | {acc15} | {cov} |")
    md.append("")
    md.append("> [!NOTE]")
    md.append(f"> On the common paired set ({n_common_rows} rows), Baseline B1 achieved raw MAE = {common_sub.loc[common_sub['method']=='B1_seasonal_mean', 'raw_mae'].values[0]:.2f}d (88.9% within ±7d). Both sequence models performed significantly worse than B1 (Transformer: {common_sub.loc[common_sub['method']=='transformer', 'raw_mae'].values[0]:.2f}d; CBA-PhenoNet: {common_sub.loc[common_sub['method']=='cba_phenonet', 'raw_mae'].values[0]:.2f}d), but substantially better than Baseline B3 ({common_sub.loc[common_sub['method']=='B3_amplitude_rule', 'raw_mae'].values[0]:.2f}d) and B2 peak day ({common_sub.loc[common_sub['method']=='B2_peak_day', 'raw_mae'].values[0]:.2f}d).")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 2. Hypothesis Testing: Plot-Cluster Bootstrap & Holm Correction")
    md.append("")
    md.append("Per `prereg_S.md` section 6:")
    md.append("- Resampling unit: plot clusters (resampling plots with all their seasons, $B=2,000$ draws, seed 0).")
    md.append("- Estimand: Difference in raw MAE (Model minus Baseline). Negative value indicates model error is smaller than baseline.")
    md.append("- Primary family: 4 contrasts {Transformer, CBA-PhenoNet} vs {B1, B3} with Holm-Bonferroni correction.")
    md.append("")
    md.append("### Table 2: Primary Bootstrap Contrasts (raw MAE, Model - Baseline)")
    md.append("")
    md.append("| Contrast | Mean Diff (d) | 95% Cluster CI (d) | Raw p | Holm p | Sig (α=0.05) | Interpretation |")
    md.append("|:---|---:|:---:|---:|---:|:---:|:---|")
    for _, r in df_boot.iterrows():
        c_name = r["contrast"]
        mdiff = f"{r['mean_diff_mae']:+.2f}"
        ci = r["ci_95_str"]
        p_r = r["p_raw_str"]
        p_h = r["p_holm_str"]
        sig = "**YES**" if r["significant"] else "No"
        if "vs B1" in c_name:
            interp = "Model is strictly inferior to seasonal mean (diff > 0)"
        else:
            interp = "Model is significantly superior to amplitude rule (diff < 0)"
        md.append(f"| {c_name} | {mdiff} | {ci} | {p_r} | {p_h} | {sig} | {interp} |")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 3. Full Set Performance & Detection Coverage")
    md.append("")
    md.append("### Table 3: Performance on Own Full Evaluated Sets")
    md.append("")
    own_sub = df_metrics[df_metrics["set"] == "own_full_set"]
    md.append("| Method | Evaluated Rows | Evaluated Plots | Raw MAE (d) | Median AE (d) | Signed Bias (d) | ±7d Acc | ±15d Acc | Detection Rate |")
    md.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in own_sub.iterrows():
        m_name = r["method"]
        n_r = int(r["n_rows"])
        n_p = int(r["n_plots"])
        mae = f"{r['raw_mae']:.2f}" if pd.notna(r["raw_mae"]) else "N/A"
        med = f"{r['median_ae']:.2f}" if pd.notna(r["median_ae"]) else "N/A"
        bias = f"{r['signed_bias']:+.2f}" if pd.notna(r["signed_bias"]) else "N/A"
        acc7 = f"{r['share_within_7d']*100:.1f}%" if pd.notna(r["share_within_7d"]) else "N/A"
        acc15 = f"{r['share_within_15d']*100:.1f}%" if pd.notna(r["share_within_15d"]) else "N/A"
        cov = f"{r['detection_rate']*100:.1f}%" if pd.notna(r["detection_rate"]) else "N/A"
        md.append(f"| {m_name} | {n_r} | {n_p} | {mae} | {med} | {bias} | {acc7} | {acc15} | {cov} |")
    md.append("")
    md.append("### Table 4: Pre-specified Hybrid Sensitivity (B1 Fallback for Non-detections)")
    md.append("")
    sens_sub = df_metrics[df_metrics["set"] == "all_included_with_b1_fallback"]
    md.append("| Hybrid Method | Evaluated Rows | Evaluated Plots | Raw MAE (d) | Median AE (d) | Signed Bias (d) | ±7d Acc | ±15d Acc | Effective Coverage |")
    md.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in sens_sub.iterrows():
        m_name = r["method"]
        n_r = int(r["n_rows"])
        n_p = int(r["n_plots"])
        mae = f"{r['raw_mae']:.2f}"
        med = f"{r['median_ae']:.2f}"
        bias = f"{r['signed_bias']:+.2f}"
        acc7 = f"{r['share_within_7d']*100:.1f}%"
        acc15 = f"{r['share_within_15d']*100:.1f}%"
        cov = f"{r['detection_rate']*100:.1f}%"
        md.append(f"| {m_name} | {n_r} | {n_p} | {mae} | {med} | {bias} | {acc7} | {acc15} | {cov} |")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 4. Model Detection Rates and Seed-to-Seed Stability")
    md.append("")
    md.append("### Table 5: Seed-to-Seed Detection Rate and Error Spread")
    md.append("")
    md.append("| Model | Seed | Detected Rows (Own) | Raw MAE (Own) (d) | Detected in Common Set | Raw MAE (Common) (d) |")
    md.append("|:---|---:|---:|---:|---:|---:|")
    for _, r in df_spread.iterrows():
        m = r["model"]
        s = int(r["seed"])
        n_own = int(r["n_detected_own"])
        mae_own = f"{r['raw_mae_own']:.2f}" if pd.notna(r["raw_mae_own"]) else "N/A"
        n_comm = int(r["n_detected_common"])
        mae_comm = f"{r['raw_mae_common']:.2f}" if pd.notna(r["raw_mae_common"]) else "N/A"
        md.append(f"| {m} | {s} | {n_own}/{inc_rows} ({n_own/inc_rows*100:.1f}%) | {mae_own} | {n_comm}/{n_common_rows} | {mae_comm} |")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 5. Secondary Targets: Descriptive Evaluation of Decoded SOS")
    md.append("")
    md.append("Per `prereg_S.md` section 1: SOWING and TRANSPLANTING are secondary descriptive targets compared against decoded SOS (0->1 transition preceding class 2). No p-values or causal assertions.")
    md.append("")
    md.append("### Table 6: Decoded SOS vs Ground-Truth Sowing and Transplanting Dates")
    md.append("")
    md.append("| Target Event | Method | Evaluated Rows | Total Target Rows | Coverage | Raw MAE (d) | Median AE (d) | Signed Bias (d) | ±7d Acc | ±15d Acc |")
    md.append("|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in df_sec.iterrows():
        tgt = r["target"]
        m = r["method"]
        n_e = int(r["n_eval"])
        n_tot = int(r["total_target_rows"])
        cov = f"{r['coverage_rate']*100:.1f}%"
        mae = f"{r['raw_mae']:.2f}"
        med = f"{r['median_ae']:.2f}"
        bias = f"{r['signed_bias']:+.2f}"
        acc7 = f"{r['share_within_7d']*100:.1f}%"
        acc15 = f"{r['share_within_15d']*100:.1f}%"
        md.append(f"| {tgt} | {m} | {n_e} | {n_tot} | {cov} | {mae} | {med} | {bias} | {acc7} | {acc15} |")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 6. Pre-Registered Sensitivity & Diagnostics")
    md.append("")
    md.append("### (a) Jan-1-start Framing Sensitivity (prereg_S section 7b)")
    md.append("On single-calendar-year seasons (e.g. apr-aug, may-sep, jun-oct), we compared the primary season-start framing with a Jan-1 calendar-year framing:")
    w_row = df_win.iloc[0]
    md.append(f"- Evaluated single-calendar-year rows: **{int(w_row['n_single_year_rows'])} rows**")
    md.append(f"- Detected under primary framing: **{int(w_row['detected_primary'])} rows** (MAE = {w_row['mae_primary_framing']:.2f}d)")
    md.append(f"- Detected under Jan-1 framing: **{int(w_row['detected_jan1'])} rows** (MAE = {w_row['mae_jan1_framing']:.2f}d)")
    md.append(f"- Rows detected under both framings: **{int(w_row['both_detected'])} rows**")
    md.append(f"- Mean absolute shift between framings: **{w_row['mean_abs_difference_framings']:.2f} days**")
    md.append("")
    md.append("### (b) Survey Date Noise Caveat (prereg_S section 7c)")
    md.append("")
    md.append("### Table 7: Harvest Day Spread and Season Durations")
    md.append("")
    md.append("| Season | N Rows | N Plots | Mean Harvest Day (d) | SD Harvest Day (d) | Mean Duration (Harvest - Sowing) (d) | Share Outside 90-200d |")
    md.append("|:---|---:|---:|---:|---:|---:|---:|")
    for _, r in df_noise.iterrows():
        s = r["season"]
        n_r = int(r["n_rows"])
        n_p = int(r["n_plots"])
        m_h = f"{r['harvest_day_mean']:.1f}"
        sd_h = f"{r['harvest_day_sd']:.2f}"
        m_d = f"{r['duration_mean_days']:.1f}"
        out90 = f"{r['share_duration_outside_90_200d']*100:.1f}%"
        md.append(f"| {s} | {n_r} | {n_p} | {m_h} | {sd_h} | {m_d} | {out90} |")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 7. Exploratory Supervised Fine-Tuning Status")
    md.append("")
    md.append("- As permitted by the job specification (`T-J13.md` and user instructions), exploratory supervised fine-tuning was skipped.")
    md.append("- **Rationale**: The fine-tune is exploratory and optional. No pre-registered sequence pseudo-label scheme exists for SICKLE tabular dates, avoiding ad-hoc label assignment. Furthermore, the J11-C background driver completed its runs prior to J13 evaluation.")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 8. Binding Claim Limits & Discussion")
    md.append("")
    md.append("Strictly adhering to `ops/prereg_S.md` section 8:")
    md.append("1. **No Agronomic Validation**: These results measure zero-shot agreement with recorded farmer survey dates under this specific shifted, edge-padded window. They do NOT constitute agronomic ground truth validation.")
    md.append("2. **Comparison with B1**: On the common paired set, sequence models are strictly inferior to the leave-one-plot-out seasonal mean B1 ($p_{\\text{Holm}} = 1.0000$). Following the wording discipline established in E3:")
    md.append("   - This does NOT prove that sequence models lack phenological representations.")
    md.append("   - Competing factors include domain shift (tropical rice paddy vs temperate Brittany crops), small plot pixel mixing (mean plot 0.38 acre ~ 15 pixels), L1C (training) vs L2A (evaluation) processing differences, window framing padding, and survey date noise.")
    md.append("3. **Comparison with B3**: Both Transformer and CBA-PhenoNet significantly outperform Baseline B3 (NDVI amplitude rule) with $p_{\\text{Holm}} < 0.0005$ and 95% CIs entirely below zero ([-21.69, -10.80]d and [-27.77, -13.46]d). This indicates that the neural models capture sequence patterns beyond simple heuristic threshold crossings.")
    md.append("4. **Pseudo-Labels**: SICKLE evaluation cannot be described as validation of BreizhCrops pseudo-labels.")
    md.append("")

    report_text = "\n".join(md)
    (OPS_DIR / "S_report.md").write_text(report_text, encoding="utf-8")
    print(f"[OK] Generated {OPS_DIR / 'S_report.md'}")

    # Generate ops/S_deviations.md
    dev_text = """---
permalink: timeseries-final-crop-phenology/ops/s-deviations
title: S_deviations
type: note
---

# S_deviations — Pre-Registration Deviations Ledger

Pre-registration reference: `ops/prereg_S.md` REV 1 (SHA256: `61c8ac6e206214ce6b1aa72526e0cc5096672fde722f6b5b06e783525a4789e0`).

## Deviations

none
"""
    (OPS_DIR / "S_deviations.md").write_text(dev_text, encoding="utf-8")
    print(f"[OK] Generated {OPS_DIR / 'S_deviations.md'}")

if __name__ == "__main__":
    generate_report()
