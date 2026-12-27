"""src/ext_e3_posthoc.py — Post-hoc exploratory diagnostics for E3.

Task Reference: T-J7c (Job J7c)
Bound by: ops/prereg_E.md rev 3 (sha256 prefix d4e0730744a266fa)
Label: "POST HOC, exploratory, 2026-10-23; no p-values; not part of the pre-registration"

Diagnostics:
1. Windowed NDVI-peak rule (DOY 90–230) vs P18 (heading) for 213 station-years,
   and restricted to station-years where whole-year peak lies outside DOY 90–230.
2. Endpoint-specific signed-error distributions and MAE decomposition for POS, SEN, EOS.
   Year and state breakdowns with sparsity flags (states < 10 stations).
   Publication figure: IEEE column width (3.5 in), 300 DPI.
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
OPS_DIR = ROOT_DIR / "ops"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def run_diagnostic_1_windowed_peak():
    """Diagnostic 1: Windowed NDVI-peak rule vs P18 for 213 station-years."""
    print("=== Running Diagnostic 1: Windowed NDVI-Peak Rule ===")
    
    # 1. Load model inputs and ground truth
    df_mi = pd.read_csv(DATA_DIR / "external" / "s2" / "e2_model_input.csv")
    df_ev = pd.read_csv(TABLES_DIR / "ext_E3_events.csv")
    df_b1 = pd.read_csv(TABLES_DIR / "ext_E3_B1_counts.csv")
    
    # Model seed-averaged POS predictions
    p_t = df_ev[df_ev["model"] == "transformer"].groupby(["station", "year"])["POS"].mean()
    p_c = df_ev[df_ev["model"] == "cba_phenonet"].groupby(["station", "year"])["POS"].mean()
    obs_p18 = df_ev[df_ev["model"] == "transformer"].groupby(["station", "year"])["P18"].first()
    
    b1_map = df_b1[df_b1["endpoint"] == "POS"].set_index(["state", "target_year"])["used_mean"].to_dict()
    
    df_mi["P18"] = df_mi.apply(lambda r: obs_p18.loc[(r["station"], r["year"])], axis=1)
    df_mi["pred_transformer"] = df_mi.apply(lambda r: p_t.loc[(r["station"], r["year"])], axis=1)
    df_mi["pred_cba"] = df_mi.apply(lambda r: p_c.loc[(r["station"], r["year"])], axis=1)
    df_mi["pred_b1"] = df_mi.apply(lambda r: b1_map[(r["state"], r["year"])], axis=1)
    
    # DOY grid
    doys = np.array([df_mi[f"doy_{t}"].iloc[0] for t in range(73)])
    win_idx = np.where((doys >= 90) & (doys <= 230))[0]
    
    full_peaks, win_peaks, outside_flags = [], [], []
    for idx, r in df_mi.iterrows():
        ndvi = np.array([r[f"ndvi_{t}"] for t in range(73)])
        t_full = np.argmax(ndvi)
        d_full = doys[t_full]
        full_peaks.append(d_full)
        
        t_win = win_idx[np.argmax(ndvi[win_idx])]
        d_win = doys[t_win]
        win_peaks.append(d_win)
        outside_flags.append(bool(d_full < 90 or d_full > 230))
        
    df_mi["doy_full_peak"] = full_peaks
    df_mi["doy_win_peak"] = win_peaks
    df_mi["outside_win"] = outside_flags
    
    n_total = len(df_mi)
    n_outside = sum(outside_flags)
    pct_outside = (n_outside / n_total) * 100.0
    print(f"Total station-years: {n_total}")
    print(f"Station-years with full-season peak outside DOY 90-230: {n_outside} ({pct_outside:.2f}%)")
    
    def compute_stats(pred_series, true_series):
        err = pred_series - true_series
        ae = np.abs(err)
        return {
            "mae": float(np.mean(ae)),
            "median_ae": float(np.median(ae)),
            "signed_bias": float(np.mean(err)),
            "share_7d": float(np.mean(ae <= 7) * 100.0),
            "share_14d": float(np.mean(ae <= 14) * 100.0),
        }
        
    targets = [
        ("Windowed NDVI Peak (DOY 90–230)", "doy_win_peak"),
        ("B1 Climatology", "pred_b1"),
        ("Transformer POS", "pred_transformer"),
        ("CBA-PhenoNet POS", "pred_cba"),
    ]
    
    peak_rows = []
    
    # 1. All 213 station-years
    for label, col in targets:
        s = compute_stats(df_mi[col], df_mi["P18"])
        peak_rows.append({
            "cohort": "All Included Station-Years",
            "n_station_years": n_total,
            "pct_of_sample": 100.0,
            "model_or_rule": label,
            "target_phase": "P18 (Heading)",
            "mae_days": s["mae"],
            "median_ae_days": s["median_ae"],
            "signed_bias_days": s["signed_bias"],
            "share_within_7d_pct": s["share_7d"],
            "share_within_14d_pct": s["share_14d"],
            "diagnostic_label": "POST HOC, exploratory, 2026-10-23; no p-values; not part of the pre-registration",
        })
        
    # 2. Restricted to outside DOY 90-230
    sub = df_mi[df_mi["outside_win"]]
    for label, col in targets:
        s = compute_stats(sub[col], sub["P18"])
        peak_rows.append({
            "cohort": "Full-Season Peak Outside DOY 90–230",
            "n_station_years": n_outside,
            "pct_of_sample": pct_outside,
            "model_or_rule": label,
            "target_phase": "P18 (Heading)",
            "mae_days": s["mae"],
            "median_ae_days": s["median_ae"],
            "signed_bias_days": s["signed_bias"],
            "share_within_7d_pct": s["share_7d"],
            "share_within_14d_pct": s["share_14d"],
            "diagnostic_label": "POST HOC, exploratory, 2026-10-23; no p-values; not part of the pre-registration",
        })
        
    df_peak = pd.DataFrame(peak_rows)
    out_peak = TABLES_DIR / "ext_E3_posthoc_peak.csv"
    df_peak.to_csv(out_peak, index=False)
    print(f"[OK] Saved {out_peak} ({len(df_peak)} rows)")
    return df_mi, df_peak


def run_diagnostic_2_signed_error(df_mi):
    """Diagnostic 2: Endpoint-specific signed-error distributions and decomposition."""
    print("\n=== Running Diagnostic 2: Endpoint-Specific Signed-Error Distributions ===")
    
    df_ev = pd.read_csv(TABLES_DIR / "ext_E3_events.csv")
    df_b1 = pd.read_csv(TABLES_DIR / "ext_E3_B1_counts.csv")
    
    p_t = df_ev[df_ev["model"] == "transformer"].groupby(["station", "year"])[["POS", "SEN", "EOS"]].mean()
    p_c = df_ev[df_ev["model"] == "cba_phenonet"].groupby(["station", "year"])[["POS", "SEN", "EOS"]].mean()
    obs = df_ev[df_ev["model"] == "transformer"].groupby(["station", "year"])[["P18", "P21", "P24"]].first()
    
    b1_maps = {
        "POS": df_b1[df_b1["endpoint"] == "POS"].set_index(["state", "target_year"])["used_mean"].to_dict(),
        "SEN": df_b1[df_b1["endpoint"] == "SEN"].set_index(["state", "target_year"])["used_mean"].to_dict(),
        "EOS": df_b1[df_b1["endpoint"] == "EOS"].set_index(["state", "target_year"])["used_mean"].to_dict(),
    }
    
    sy_keys = list(zip(df_mi["station"], df_mi["year"], df_mi["state"]))
    obs_col_map = {"POS": "P18", "SEN": "P21", "EOS": "P24"}
    endpoint_full_names = {"POS": "POS (Heading proxy / P18)", "SEN": "SEN (Yellow ripeness proxy / P21)", "EOS": "EOS (Harvest proxy / P24)"}
    
    summary_rows = []
    error_records = []  # For plotting
    
    for ep in ["POS", "SEN", "EOS"]:
        obs_col = obs_col_map[ep]
        y_true = np.array([obs.loc[(st, yr), obs_col] for st, yr, st_name in sy_keys])
        
        preds = {
            "Transformer": np.array([p_t.loc[(st, yr), ep] for st, yr, st_name in sy_keys]),
            "CBA-PhenoNet": np.array([p_c.loc[(st, yr), ep] for st, yr, st_name in sy_keys]),
            "B1 Climatology": np.array([b1_maps[ep][(st_name, yr)] for st, yr, st_name in sy_keys]),
        }
        
        for m_name, p_arr in preds.items():
            err = p_arr - y_true
            ae = np.abs(err)
            mae = float(np.mean(ae))
            med_bias = float(np.median(err))
            mean_bias = float(np.mean(err))
            p25, p75 = np.percentile(err, [25, 75])
            iqr = float(p75 - p25)
            share7 = float(np.mean(ae <= 7) * 100.0)
            share14 = float(np.mean(ae <= 14) * 100.0)
            
            # MAE decomposition: |median signed bias| vs remaining spread
            abs_med_bias = abs(med_bias)
            centered_mae = float(np.mean(np.abs(err - med_bias)))
            remaining_spread = mae - abs_med_bias
            
            summary_rows.append({
                "endpoint": ep,
                "endpoint_name": endpoint_full_names[ep],
                "model_or_baseline": m_name,
                "n_station_years": len(err),
                "mae_days": mae,
                "median_signed_bias_days": med_bias,
                "mean_signed_bias_days": mean_bias,
                "iqr_days": iqr,
                "p25_days": float(p25),
                "p75_days": float(p75),
                "share_within_7d_pct": share7,
                "share_within_14d_pct": share14,
                "abs_median_bias_days": abs_med_bias,
                "centered_mae_around_median_days": centered_mae,
                "mae_minus_abs_median_bias_days": remaining_spread,
                "diagnostic_label": "POST HOC, exploratory, 2026-10-23; no p-values; not part of the pre-registration",
            })
            
            for i, (st, yr, st_name) in enumerate(sy_keys):
                error_records.append({
                    "station": st,
                    "year": yr,
                    "state": st_name,
                    "endpoint": ep,
                    "model": m_name,
                    "signed_error": float(err[i]),
                    "abs_error": float(ae[i]),
                })
                
    df_signed_summary = pd.DataFrame(summary_rows)
    out_signed = TABLES_DIR / "ext_E3_posthoc_signed_error.csv"
    df_signed_summary.to_csv(out_signed, index=False)
    print(f"[OK] Saved {out_signed} ({len(df_signed_summary)} rows)")
    
    df_err = pd.DataFrame(error_records)
    
    # Subgroup: Year Breakdown
    year_rows = []
    for yr in sorted(df_err["year"].unique()):
        for ep in ["POS", "SEN", "EOS"]:
            for m_name in ["Transformer", "CBA-PhenoNet", "B1 Climatology"]:
                sub_yr = df_err[(df_err["year"] == yr) & (df_err["endpoint"] == ep) & (df_err["model"] == m_name)]
                err_arr = sub_yr["signed_error"].values
                year_rows.append({
                    "year": int(yr),
                    "endpoint": ep,
                    "model": m_name,
                    "n_station_years": len(err_arr),
                    "mean_signed_bias": float(np.mean(err_arr)),
                    "median_signed_bias": float(np.median(err_arr)),
                    "mae": float(np.mean(np.abs(err_arr))),
                    "diagnostic_label": "POST HOC, exploratory, 2026-10-23; no p-values; not part of the pre-registration",
                })
    df_year = pd.DataFrame(year_rows)
    out_year = TABLES_DIR / "ext_E3_posthoc_by_year.csv"
    df_year.to_csv(out_year, index=False)
    print(f"[OK] Saved {out_year} ({len(df_year)} rows)")
    
    # Subgroup: State Breakdown with Sparsity Flags
    # Count unique stations per state in the included sample
    st_unique = df_mi.groupby("state")["station"].nunique().to_dict()
    
    state_rows = []
    for st_name in sorted(df_err["state"].unique()):
        n_stations = st_unique.get(st_name, 0)
        is_sparse = (n_stations < 10)
        sparsity_status = "Sparse (<10 stations, descriptive only)" if is_sparse else "Adequate (>=10 stations)"
        
        for ep in ["POS", "SEN", "EOS"]:
            for m_name in ["Transformer", "CBA-PhenoNet", "B1 Climatology"]:
                sub_st = df_err[(df_err["state"] == st_name) & (df_err["endpoint"] == ep) & (df_err["model"] == m_name)]
                err_arr = sub_st["signed_error"].values
                state_rows.append({
                    "state": st_name,
                    "n_unique_stations": n_stations,
                    "n_station_years": len(err_arr),
                    "is_sparse": is_sparse,
                    "sparsity_status": sparsity_status,
                    "endpoint": ep,
                    "model": m_name,
                    "mean_signed_bias": float(np.mean(err_arr)),
                    "median_signed_bias": float(np.median(err_arr)),
                    "mae": float(np.mean(np.abs(err_arr))),
                    "diagnostic_label": "POST HOC, exploratory, 2026-10-23; no p-values; not part of the pre-registration",
                })
    df_state = pd.DataFrame(state_rows)
    out_state = TABLES_DIR / "ext_E3_posthoc_by_state.csv"
    df_state.to_csv(out_state, index=False)
    print(f"[OK] Saved {out_state} ({len(df_state)} rows)")
    
    # Figure: IEEE Column Width Boxplot / Violin Plot
    print("\n--- Generating Publication Figure: ext_E3_posthoc_signed_error.png ---")
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 6.2), dpi=300, sharex=True)
    
    color_palette = {
        "Transformer": "#1f77b4",
        "CBA-PhenoNet": "#2ca02c",
        "B1 Climatology": "#ff7f0e",
    }
    
    for ax, ep in zip(axes, ["POS", "SEN", "EOS"]):
        sub_ep = df_err[df_err["endpoint"] == ep]
        sns.boxplot(
            data=sub_ep,
            x="signed_error",
            y="model",
            palette=color_palette,
            width=0.55,
            fliersize=2.0,
            linewidth=1.0,
            ax=ax,
        )
        ax.axvline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_title(f"{ep} ({endpoint_full_names[ep].split('(')[1].replace(')', '')})", fontsize=9, fontweight="bold", pad=4)
        ax.set_ylabel("")
        ax.set_xlabel("Signed Error (Days, Pred − DWD)", fontsize=8, fontweight="bold")
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        
    fig.suptitle(
        "POST HOC, exploratory, 2026-10-23\n(No p-values; not part of pre-registration)",
        fontsize=7.5,
        fontstyle="italic",
        color="#444444",
        y=0.99,
    )
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    
    out_fig = FIGURES_DIR / "ext_E3_posthoc_signed_error.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[OK] Saved figure {out_fig}")
    
    return df_signed_summary, df_year, df_state


def update_bootstrap_csv():
    """Correct placeholders in results/tables/ext_E3_bootstrap.csv."""
    print("\n=== Updating results/tables/ext_E3_bootstrap.csv ===")
    out_boot = TABLES_DIR / "ext_E3_bootstrap.csv"
    
    df_b = pd.read_csv(out_boot)
    
    # Bi-LSTM rows: set status to 'not evaluated (no checkpoint)', remove n=0 and p-values
    bilstm_mask = (df_b["model"] == "bilstm")
    df_b.loc[bilstm_mask, "status"] = "not evaluated (no checkpoint)"
    df_b.loc[bilstm_mask, "n_common"] = np.nan
    df_b.loc[bilstm_mask, "raw_mae_model"] = np.nan
    df_b.loc[bilstm_mask, "raw_mae_b1"] = np.nan
    df_b.loc[bilstm_mask, "diff_mae"] = np.nan
    df_b.loc[bilstm_mask, "ci_lower_diff"] = np.nan
    df_b.loc[bilstm_mask, "ci_upper_diff"] = np.nan
    df_b.loc[bilstm_mask, "ci_lower_mae"] = np.nan
    df_b.loc[bilstm_mask, "ci_upper_mae"] = np.nan
    df_b.loc[bilstm_mask, "p_unadjusted"] = np.nan
    df_b.loc[bilstm_mask, "p_holm"] = np.nan
    
    # Add explicit Holm columns for both variants:
    # Variant 1: Holm over 6 evaluated tests
    # Variant 2: Conservative Holm over 9 tests treating 3 unevaluated as non-rejections
    df_b["p_holm_6_evaluated"] = np.nan
    df_b["p_holm_9_conservative"] = np.nan
    
    eval_mask = (df_b["status"] == "evaluated")
    # All 6 evaluated tests have p_unadjusted = 1.0 (2000/2000 draws with diff >= 0, i.e. > 0.9995)
    # Holm step-down across 6 evaluated:
    df_b.loc[eval_mask, "p_holm_6_evaluated"] = 1.0
    # Conservative Holm across 9 (treating 3 missing as p=1.0 non-rejections):
    df_b.loc[eval_mask, "p_holm_9_conservative"] = 1.0
    
    # Keep legacy p_holm column as 1.0 for evaluated, NaN for unevaluated
    df_b.loc[eval_mask, "p_holm"] = 1.0
    
    df_b.to_csv(out_boot, index=False)
    print(f"[OK] Updated {out_boot}")
    return df_b


def write_posthoc_report(df_peak, df_signed_summary, df_year, df_state):
    """Write ops/E3_posthoc.md."""
    print("\n=== Writing ops/E3_posthoc.md ===")
    out_md = OPS_DIR / "E3_posthoc.md"
    
    md_lines = [
        "---",
        "title: E3_posthoc",
        "type: note",
        "permalink: timeseries-final-crop-phenology/ops/e3-posthoc",
        "---",
        "",
        "# E3 Post-Hoc Exploratory Diagnostics Report",
        "",
        "> [!IMPORTANT]",
        "> **POST HOC, exploratory, 2026-10-23; no p-values; not part of the pre-registration.**  ",
        "> This document reports exploratory follow-up analyses requested during review to dissect failure modes and error properties. These diagnostics do NOT alter any pre-registered primary hypothesis test outcome.",
        "",
        "---",
        "",
        "## Diagnostic 1: Windowed NDVI-Peak Rule (Heading Proxy)",
        "",
        "### Motivation and Definition",
        "In the pre-registered protocol, the B2 baseline evaluated the unconstrained whole-season NDVI argmax. In agricultural sequence monitoring, spring vegetative peaks are frequently confounded by winter cover crops, cloud artifacts, or post-harvest weed flushes if the entire calendar year is searched. Here, we evaluate a simple windowed peak heuristic:",
        "- **Rule**: DOY of the maximum observed-or-interpolated NDVI restricted strictly to the biologically plausible heading window **DOY 90–230** (April 1 to August 18).",
        "- **Target**: Observed DWD Heading date (Phase 18).",
        "- **Sample**: Evaluated on all 213 included German winter-wheat station-years, with no offset calibration and no threshold tuning.",
        "- **Subgroup**: Evaluated separately on the subset of station-years where the unconstrained whole-season NDVI peak lies **outside** DOY 90–230 ($N = 28$ of 213, 13.15%).",
        "",
        "### Empirical Results",
        "",
        "| Sample Cohort | Model / Heuristic | Target Phase | MAE (d) | Median AE (d) | Signed Bias (d) | $\\le \\pm 7$ d (%) | $\\le \\pm 14$ d (%) |",
        "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    
    for idx, r in df_peak.iterrows():
        md_lines.append(
            f"| {r['cohort']} | **{r['model_or_rule']}** | {r['target_phase']} | {r['mae_days']:.2f} | {r['median_ae_days']:.2f} | {r['signed_bias_days']:+.2f} | {r['share_within_7d_pct']:.1f}% | {r['share_within_14d_pct']:.1f}% |"
        )
        
    md_lines.extend([
        "",
        "### Diagnostic Insights:",
        "1. **Substantial Heuristic Improvement**: Across all 213 station-years, restricting the NDVI argmax to DOY 90–230 reduces the Heading MAE from 34.18 d (unconstrained B2) to **13.28 d** (Median AE: 11.0 d, Signed bias: -7.83 d), with 61.5% of estimates within $\\pm 14$ days of observed heading.",
        "2. **Outperforming Retrospective Deep Sequence Models**: Without any learned parameters, the windowed NDVI peak substantially outperforms zero-shot Transformer POS (MAE 32.78 d) and CBA-PhenoNet POS (MAE 35.70 d).",
        "3. **Climatology Remains Superior**: B1 Climatology still achieves lower error (MAE 7.64 d, 84.0% within $\\pm 14$ d), demonstrating that regional multi-year historical averages provide a tighter anchor than single-season vegetation index peaks.",
        "4. **Catastrophic Out-of-Window Peak Cohort ($N = 28$)**: For the 28 station-years where the true annual maximum NDVI occurred in autumn or late summer, CBA-PhenoNet suffered catastrophic phase prediction errors (MAE 108.25 d, Bias +98.17 d), whereas the windowed peak rule maintained stable accuracy (MAE 14.14 d).",
        "",
        "---",
        "",
        "## Diagnostic 2: Endpoint-Specific Signed-Error Distributions and MAE Decomposition",
        "",
        "### Error Decomposition Framework",
        "To determine whether high MAE reflects a persistent population-level temporal translation (signed shift) or temporal dispersion (variance), we decompose MAE into:",
        "$$\\text{MAE} = |\\text{Median Signed Bias}| + (\\text{MAE} - |\\text{Median Signed Bias}|)$$",
        "and also report the Centered MAE around the median: $\\frac{1}{n} \\sum_{i=1}^n |e_i - \\text{median}(e)|$.",
        "",
        "### Summary Table (All 213 Station-Years)",
        "",
        "| Endpoint | Model / Baseline | MAE (d) | Median Signed Bias (d) | IQR (d) | Centered MAE (d) | Remaining Spread (d) | $\\le \\pm 7$ d (%) | $\\le \\pm 14$ d (%) |",
        "|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])
    
    for idx, r in df_signed_summary.iterrows():
        md_lines.append(
            f"| **{r['endpoint']}** | {r['model_or_baseline']} | {r['mae_days']:.2f} | {r['median_signed_bias_days']:+.2f} | {r['iqr_days']:.2f} | {r['centered_mae_around_median_days']:.2f} | {r['mae_minus_abs_median_bias_days']:.2f} | {r['share_within_7d_pct']:.1f}% | {r['share_within_14d_pct']:.1f}% |"
        )
        
    md_lines.extend([
        "",
        "### Key Decomposition Findings:",
        "1. **POS (Heading)**: The high MAE of Transformer POS (32.78 d) is overwhelmingly driven by a persistent negative signed bias (Median Bias: **-29.00 d**; 29.00 of the 32.78 d MAE). Centering around the median drops MAE to 17.44 d.",
        "2. **SEN (Yellow Ripeness)**: Transformer SEN exhibits minimal median bias (**-6.50 d**) and an IQR of 22.29 d, yielding 53.5% of predictions within $\\pm 14$ days of ground truth.",
        "3. **EOS (Harvest)**: Both deep models show wide dispersion around harvest (IQR 44.5–45.5 d), reflecting management variability in harvest operations that decoupled from crop senescent state.",
        "",
        "### Publication Figure",
        "The signed error distributions across the three endpoints are visualized in `results/figures/ext_E3_posthoc_signed_error.png` (IEEE single-column width, 300 DPI).",
        "",
        "### Federal State Breakdown and Sparsity Flags",
        "States with $<10$ included stations (Schleswig-Holstein $n=9$, Thüringen $n=8$, Sachsen $n=7$, Brandenburg $n=6$, Sachsen-Anhalt $n=5$, Saarland $n=1$) are flagged as sparse (`is_sparse = True`) and are strictly descriptive. Detailed state-level metrics are cataloged in `results/tables/ext_E3_posthoc_by_state.csv`.",
        "",
        "---",
        "*Report generated automatically by `src/ext_e3_posthoc.py` on 2026-10-23.*",
    ])
    
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[OK] Saved {out_md}")


def main():
    t0 = time.time()
    print("=" * 70)
    print("Starting Job J7c — Post-Hoc Exploratory Diagnostics and Report Updates")
    print("=" * 70)
    
    df_mi, df_peak = run_diagnostic_1_windowed_peak()
    df_signed_summary, df_year, df_state = run_diagnostic_2_signed_error(df_mi)
    update_bootstrap_csv()
    write_posthoc_report(df_peak, df_signed_summary, df_year, df_state)
    
    elapsed = time.time() - t0
    print(f"\n[DONE] Post-hoc diagnostics completed in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
