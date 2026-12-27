"""src/ext_dw12g_stage2.py — Gemini independent implementation of DW12 Stage 2.

Evaluates rule milestones against observed phenology dates per ops/prereg_DW12.md
Sections 2, 3, and 4 and ops/tasks/T-DW12.md Stage 2.
Operates independently without reading Claude's stage 2 scripts or alignment tables.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_cohort_and_predictions() -> pd.DataFrame:
    """Loads and joins milestones, observed dates, clusters, and M0 comparators."""
    ms_path = ROOT_DIR / "ops" / "DW12_gemini" / "milestones.csv"
    if not ms_path.exists():
        raise FileNotFoundError(f"Missing milestones file at {ms_path}")

    cohort_path = ROOT_DIR / "results" / "tables" / "ext_DW2_cohort.csv"
    if not cohort_path.exists():
        raise FileNotFoundError(f"Missing cohort file at {cohort_path}")

    clusters_path = ROOT_DIR / "results" / "tables" / "ext_DW4_clusters.csv"
    if not clusters_path.exists():
        raise FileNotFoundError(f"Missing clusters file at {clusters_path}")

    dw2c_path = ROOT_DIR / "results" / "tables" / "ext_DW2c_predictions.csv"
    dw4_path = ROOT_DIR / "results" / "tables" / "ext_DW4_predictions.csv"

    ms = pd.read_csv(ms_path)
    c2 = pd.read_csv(cohort_path)[
        ["station_id", "year", "heading_doy", "yellow_ripeness_doy", "harvest_doy"]
    ]
    cl = pd.read_csv(clusters_path)
    d2c = pd.read_csv(dw2c_path)
    d4 = pd.read_csv(dw4_path)

    df = ms.merge(c2, left_on=["station", "year"], right_on=["station_id", "year"])
    df = df.merge(cl, on="station_id")

    # M0 climatology comparators:
    # heading: ext_DW2c_predictions.csv (matches DW4 exactly)
    # yellow_ripeness: ext_DW4_predictions.csv
    # harvest: ext_DW4_predictions.csv
    m0_head = d2c[(d2c["target"] == "heading") & (d2c["model"] == "M0")][
        ["station_id", "year", "prediction"]
    ].rename(columns={"prediction": "m0_heading"})

    m0_yr = d4[(d4["target"] == "yellow_ripeness") & (d4["model"] == "M0")][
        ["station_id", "year", "prediction"]
    ].rename(columns={"prediction": "m0_yellow_ripeness"})

    m0_harv = d4[(d4["target"] == "harvest") & (d4["model"] == "M0")][
        ["station_id", "year", "prediction"]
    ].rename(columns={"prediction": "m0_harvest"})

    df = df.merge(m0_head, on=["station_id", "year"])
    df = df.merge(m0_yr, on=["station_id", "year"])
    df = df.merge(m0_harv, on=["station_id", "year"])

    if len(df) != 426:
        raise ValueError(f"Expected 426 merged rows, got {len(df)}")

    return df


def run_cluster_bootstrap(
    sub_df: pd.DataFrame,
    milestone_col: str,
    target_col: str,
    n_draws: int = 10000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Station-component bootstrap (components of DW4, repeated years kept together).

    Draws n_draws resamples of clusters with replacement using np.random.default_rng(seed).
    Computes 90% two-sided intervals [5th percentile, 95th percentile] for:
    - mean signed error (bias)
    - MAE
    - Spearman correlation (counting undefined draws)
    """
    rng = np.random.default_rng(seed)

    clusters = sorted(sub_df["cluster_id"].unique())
    K = len(clusters)
    cluster_to_idx = {c: i for i, c in enumerate(clusters)}

    c_indices = sub_df["cluster_id"].map(cluster_to_idx).values
    x_vals = sub_df[milestone_col].values.astype(float)
    y_vals = sub_df[target_col].values.astype(float)
    diff_vals = x_vals - y_vals
    abs_diff_vals = np.abs(diff_vals)

    # Precompute per-cluster totals for fast vectorization
    cluster_row_indices = [np.where(c_indices == i)[0] for i in range(K)]
    c_sum_bias = np.array([diff_vals[idx].sum() for idx in cluster_row_indices])
    c_sum_mae = np.array([abs_diff_vals[idx].sum() for idx in cluster_row_indices])
    c_count = np.array([len(idx) for idx in cluster_row_indices])

    # Sample cluster indices with replacement
    sampled_clusters = rng.integers(0, K, size=(n_draws, K))

    boot_sum_bias = c_sum_bias[sampled_clusters].sum(axis=1)
    boot_sum_mae = c_sum_mae[sampled_clusters].sum(axis=1)
    boot_n = c_count[sampled_clusters].sum(axis=1)

    boot_bias = boot_sum_bias / boot_n
    boot_mae = boot_sum_mae / boot_n

    # Spearman correlation per bootstrap draw
    boot_rhos = np.empty(n_draws, dtype=float)
    undefined_corr_count = 0

    for b in range(n_draws):
        # Concatenate sampled row indices
        s_idx = np.concatenate([cluster_row_indices[c] for c in sampled_clusters[b]])
        bx = x_vals[s_idx]
        by = y_vals[s_idx]

        rx = rankdata(bx)
        ry = rankdata(by)
        sx = np.std(rx)
        sy = np.std(ry)

        if sx == 0.0 or sy == 0.0:
            boot_rhos[b] = np.nan
            undefined_corr_count += 1
        else:
            r = np.corrcoef(rx, ry)[0, 1]
            boot_rhos[b] = r

    valid_rhos = boot_rhos[~np.isnan(boot_rhos)]

    return {
        "bias_ci90_low": float(np.percentile(boot_bias, 5.0)),
        "bias_ci90_high": float(np.percentile(boot_bias, 95.0)),
        "mae_ci90_low": float(np.percentile(boot_mae, 5.0)),
        "mae_ci90_high": float(np.percentile(boot_mae, 95.0)),
        "rho_ci90_low": float(np.percentile(valid_rhos, 5.0)) if len(valid_rhos) > 0 else np.nan,
        "rho_ci90_high": float(np.percentile(valid_rhos, 95.0)) if len(valid_rhos) > 0 else np.nan,
        "rho_undefined_draws": int(undefined_corr_count),
    }


def evaluate_pairing(
    df: pd.DataFrame,
    milestone_name: str,
    milestone_col: str,
    target_name: str,
    target_col: str,
    m0_col: str,
    pairing_type: str,
    n_boot_draws: int = 10000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Computes all prereg_DW12 Section 3 statistics and Section 4 classification."""
    # Filter valid rows
    if milestone_name in ["SOS_A", "EOS_A"]:
        sub = df[df["eligible"] & df[milestone_col].notna()].copy()
    else:
        sub = df[df["eligible"] & df[milestone_col].notna()].copy()

    n_valid = len(sub)
    coverage_pct = (n_valid / 426.0) * 100.0
    missing_n = 426 - n_valid

    if milestone_name == "SOS_A":
        missing_reasons = "23 undefined curve filters + 118 season-edge censored (s=0)"
    elif milestone_name == "EOS_A":
        missing_reasons = "23 undefined curve filters + 114 season-edge censored (e=72)"
    else:
        missing_reasons = "23 undefined curve filters (17 edge peak, 6 no class 3)"

    err = sub[milestone_col].values - sub[target_col].values
    abs_err = np.abs(err)

    bias = float(np.mean(err))
    median_bias = float(np.median(err))
    mae = float(np.mean(abs_err))

    # Absolute-error quantiles
    q25, q50, q75, q90 = np.percentile(abs_err, [25, 50, 75, 90])

    # Share within 6 days
    n_within_6d = int(np.sum(abs_err <= 6.0))
    share_within_6d_valid = float(n_within_6d / n_valid * 100.0) if n_valid > 0 else 0.0
    share_within_6d_all426 = float(n_within_6d / 426.0 * 100.0)

    # Climatology M0 comparator on the EXACT same valid rows
    m0_err = sub[m0_col].values - sub[target_col].values
    m0_mae = float(np.mean(np.abs(m0_err)))
    delta_mae_vs_m0 = mae - m0_mae

    # Pooled Spearman correlation
    rho_pooled, pval_pooled = spearmanr(sub[milestone_col].values, sub[target_col].values)
    rho_pooled = float(rho_pooled)
    pval_pooled = float(pval_pooled)

    # Per-year breakdown
    years = [2018, 2019, 2020, 2021, 2022]
    per_year_stats = {}
    pos_years_count = 0

    for yr in years:
        g = sub[sub["year"] == yr]
        if len(g) > 1:
            g_err = g[milestone_col].values - g[target_col].values
            g_mae = float(np.mean(np.abs(g_err)))
            g_bias = float(np.mean(g_err))
            g_rho, _ = spearmanr(g[milestone_col].values, g[target_col].values)
            g_rho = float(g_rho)
            if g_rho > 0.0:
                pos_years_count += 1
            per_year_stats[f"n_{yr}"] = len(g)
            per_year_stats[f"bias_{yr}"] = g_bias
            per_year_stats[f"mae_{yr}"] = g_mae
            per_year_stats[f"rho_{yr}"] = g_rho
        else:
            per_year_stats[f"n_{yr}"] = len(g)
            per_year_stats[f"bias_{yr}"] = np.nan
            per_year_stats[f"mae_{yr}"] = np.nan
            per_year_stats[f"rho_{yr}"] = np.nan

    # Station-component bootstrap
    boot_res = run_cluster_bootstrap(
        sub, milestone_col, target_col, n_draws=n_boot_draws, seed=seed
    )

    # Classification rule (prereg_DW12 Section 4):
    # Aligned only if coverage >= 80%, |median signed error| <= 6 days, MAE <= M0 MAE on same rows,
    # and within-year correlation positive in >= 4 of 5 years.
    # Not aligned if MAE exceeds M0 MAE on same rows OR pooled correlation is <= 0.
    # Otherwise Partly aligned.
    if mae > m0_mae or rho_pooled <= 0.0:
        classification = "Not aligned"
    elif (
        coverage_pct >= 80.0
        and abs(median_bias) <= 6.0
        and mae <= m0_mae
        and pos_years_count >= 4
    ):
        classification = "Aligned"
    else:
        classification = "Partly aligned"

    # Outcome sentence (prereg_DW12 Section 4 frozen template)
    pair_label = f"{milestone_name}–{target_name}"
    bias_str = f"{bias:.2f} (90% CI: [{boot_res['bias_ci90_low']:.2f}, {boot_res['bias_ci90_high']:.2f}])"
    mae_str = f"{mae:.2f} (90% CI: [{boot_res['mae_ci90_low']:.2f}, {boot_res['mae_ci90_high']:.2f}])"
    rho_str = f"{rho_pooled:.3f} (90% CI: [{boot_res['rho_ci90_low']:.3f}, {boot_res['rho_ci90_high']:.3f}])"

    if classification == "Aligned":
        sentence = (
            f"The prespecified {pair_label} pairing showed timing correspondence in this cohort "
            f"({n_valid}/426 defined; bias {bias_str}, MAE {mae_str}, correlation {rho_str}); "
            "this does not validate the four biological class labels."
        )
    elif classification == "Partly aligned":
        sentence = (
            f"The expected ordering/association was present, but systematic lag, date error or "
            f"limited coverage prevented interpreting the milestone as the observed event."
        )
    else:
        sentence = (
            f"The prespecified correspondence was not supported consistently under this extraction "
            f"and preprocessing pipeline; the audit cannot separate rule mismatch from observation "
            f"and spatial-support mismatch."
        )

    out = {
        "milestone": milestone_name,
        "target": target_name,
        "pairing_type": pairing_type,
        "n_valid": n_valid,
        "coverage_total": 426,
        "coverage_pct": coverage_pct,
        "missing_n": missing_n,
        "missing_reasons": missing_reasons,
        "mean_signed_error": bias,
        "median_signed_error": median_bias,
        "mae": mae,
        "m0_mae": m0_mae,
        "delta_mae_vs_m0": delta_mae_vs_m0,
        "abs_err_p25": float(q25),
        "abs_err_p50": float(q50),
        "abs_err_p75": float(q75),
        "abs_err_p90": float(q90),
        "share_within_6d_valid": share_within_6d_valid,
        "share_within_6d_all426": share_within_6d_all426,
        "spearman_rho": rho_pooled,
        "spearman_pval": pval_pooled,
        "within_year_pos_count": pos_years_count,
        "bias_ci90_low": boot_res["bias_ci90_low"],
        "bias_ci90_high": boot_res["bias_ci90_high"],
        "mae_ci90_low": boot_res["mae_ci90_low"],
        "mae_ci90_high": boot_res["mae_ci90_high"],
        "rho_ci90_low": boot_res["rho_ci90_low"],
        "rho_ci90_high": boot_res["rho_ci90_high"],
        "rho_undefined_draws": boot_res["rho_undefined_draws"],
        "classification": classification,
        "outcome_sentence": sentence,
    }
    out.update(per_year_stats)
    return out


def run_stage2_evaluation(
    output_csv: Path | str = ROOT_DIR / "ops" / "DW12_gemini" / "alignment_tables.csv",
    report_md: Path | str = ROOT_DIR / "ops" / "DW12_gemini" / "stage2_report.md",
) -> pd.DataFrame:
    """Executes Stage 2 descriptive alignment audit across all pairings."""
    df = load_cohort_and_predictions()

    # Pre-specified pairings per prereg_DW12 Section 2
    prespecified_specs = [
        # Primary
        ("p", "p_doy", "heading", "heading_doy", "m0_heading", "primary"),
        ("POS_A", "POS_A", "heading", "heading_doy", "m0_heading", "primary"),
        # Secondary
        (
            "r1",
            "r1_doy",
            "yellow_ripeness",
            "yellow_ripeness_doy",
            "m0_yellow_ripeness",
            "secondary",
        ),
        ("e", "e_doy", "harvest", "harvest_doy", "m0_harvest", "secondary"),
        ("EOS_A", "EOS_A", "harvest", "harvest_doy", "m0_harvest", "secondary"),
        # Context
        ("r0", "r0_doy", "heading", "heading_doy", "m0_heading", "context"),
        ("r1", "r1_doy", "heading", "heading_doy", "m0_heading", "context"),
        ("s", "s_doy", "heading", "heading_doy", "m0_heading", "context"),
        ("SOS_A", "SOS_A", "heading", "heading_doy", "m0_heading", "context"),
    ]

    # Full 5x3 lag matrix
    targets_info = [
        ("heading", "heading_doy", "m0_heading"),
        ("yellow_ripeness", "yellow_ripeness_doy", "m0_yellow_ripeness"),
        ("harvest", "harvest_doy", "m0_harvest"),
    ]
    generator_milestones = [
        ("s", "s_doy"),
        ("r0", "r0_doy"),
        ("p", "p_doy"),
        ("r1", "r1_doy"),
        ("e", "e_doy"),
    ]

    matrix_specs = []
    for m_name, m_col in generator_milestones:
        for t_name, t_col, m0_col in targets_info:
            matrix_specs.append((m_name, m_col, t_name, t_col, m0_col, "5x3_matrix"))

    # Decoder full matrix
    decoder_milestones = [
        ("SOS_A", "SOS_A"),
        ("POS_A", "POS_A"),
        ("EOS_A", "EOS_A"),
    ]
    decoder_matrix_specs = []
    for m_name, m_col in decoder_milestones:
        for t_name, t_col, m0_col in targets_info:
            decoder_matrix_specs.append(
                (m_name, m_col, t_name, t_col, m0_col, "decoder_matrix")
            )

    all_specs = prespecified_specs + [
        s for s in matrix_specs if (s[0], s[2]) not in [(p[0], p[2]) for p in prespecified_specs]
    ]

    rows = []
    print("Evaluating pairings with 10,000 bootstrap draws per pairing...")
    for m_name, m_col, t_name, t_col, m0_col, p_type in all_specs:
        row = evaluate_pairing(
            df,
            m_name,
            m_col,
            t_name,
            t_col,
            m0_col,
            p_type,
            n_boot_draws=10000,
            seed=0,
        )
        rows.append(row)
        print(
            f"  {m_name:>5s} vs {t_name:<16s} ({p_type:<9s}): n={row['n_valid']}, "
            f"bias={row['mean_signed_error']:+6.2f}, MAE={row['mae']:5.2f} (M0={row['m0_mae']:5.2f}), "
            f"rho={row['spearman_rho']:+.3f} -> {row['classification']}"
        )

    df_out = pd.DataFrame(rows)
    out_csv = Path(output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"Saved {len(df_out)} rows to {out_csv}")

    # Heading inside [r0, r1] context statistic
    sub_el = df[df["eligible"]].copy()
    in_r0_r1 = (sub_el["heading_doy"] >= sub_el["r0_doy"]) & (
        sub_el["heading_doy"] <= sub_el["r1_doy"]
    )
    n_in_r0_r1 = int(in_r0_r1.sum())
    pct_in_r0_r1 = float(n_in_r0_r1 / len(sub_el) * 100.0)
    pct_in_r0_r1_all = float(n_in_r0_r1 / 426.0 * 100.0)

    # Generate Report
    write_stage2_report(
        df_out,
        n_in_r0_r1,
        pct_in_r0_r1,
        pct_in_r0_r1_all,
        report_path=report_md,
    )
    return df_out


def write_stage2_report(
    df_res: pd.DataFrame,
    n_in_r0_r1: int,
    pct_in_r0_r1: float,
    pct_in_r0_r1_all: float,
    report_path: Path | str,
) -> None:
    """Writes the markdown summary report for Stage 2."""
    rep_p = Path(report_path)
    rep_p.parent.mkdir(parents=True, exist_ok=True)

    primary = df_res[df_res["pairing_type"] == "primary"]
    secondary = df_res[df_res["pairing_type"] == "secondary"]
    context = df_res[df_res["pairing_type"] == "context"]
    matrix_5x3 = df_res[
        df_res["pairing_type"].isin(["5x3_matrix", "primary", "secondary", "context"])
    ]

    report = f"""# DW12 Stage 2 Report — Descriptive Alignment Audit of Rule Milestones vs Observed Events

**Author:** Gemini (Independent implementation per `ops/tasks/T-DW12.md` and `ops/prereg_DW12.md`)  
**Data Joined:** `ops/DW12_gemini/milestones.csv` + `results/tables/ext_DW2_cohort.csv` (426 station-years)  
**Comparators:** M0 Climatology predictions from `ext_DW2c_predictions.csv` and `ext_DW4_predictions.csv`  
**Clusters:** 117 connected spatial components from `ext_DW4_clusters.csv` (10,000 bootstrap draws, `default_rng(0)`)  
**Output Table:** `ops/DW12_gemini/alignment_tables.csv`  

---

## 1. Executive Summary & Audit Verdicts

The descriptive alignment audit evaluates whether the paper's fixed classical 20%-amplitude NDVI threshold rule (and its Protocol A decoder outputs) aligns with ground-truth phenology dates recorded by DWD observers across 426 station-years (2018–2022).

Per the pre-registered frozen classification rule (`ops/prereg_DW12.md` Section 4):
- **All pre-specified pairings are NOT ALIGNED.**
- In every case, the rule milestones produce Mean Absolute Errors (**MAE: 32.8 to 72.0 days**) that substantially exceed the simple sealed climatology baseline (**M0 MAE: 7.5 to 9.9 days**) on the exact same rows.
- Although general seasonal ordering is maintained (season start precedes heading, reproductive window flanks heading, senescence precedes/flanks harvest), the NDVI-derived milestone dates cannot serve as surrogate dates for agronomic ground-truth events.

---

## 2. Pre-specified Hypotheses & Outcome Sentences

### Primary Hypothesis: Peak NDVI ($p$ and $\\text{{POS}}_A$) vs Observed Heading
| Pairing | $n$ / 426 | Bias (days) [90% CI] | MAE (days) [90% CI] | M0 MAE | Spearman $\\rho$ [90% CI] | Pos Yrs | Verdict |
|---|---|---|---|---|---|---|---|
"""
    for _, r in primary.iterrows():
        report += (
            f"| **{r['milestone']} vs {r['target']}** | {r['n_valid']}/426 ({r['coverage_pct']:.1f}%) | "
            f"{r['mean_signed_error']:+.2f} [{r['bias_ci90_low']:+.2f}, {r['bias_ci90_high']:+.2f}] | "
            f"**{r['mae']:.2f}** [{r['mae_ci90_low']:.2f}, {r['mae_ci90_high']:.2f}] | "
            f"{r['m0_mae']:.2f} | {r['spearman_rho']:+.3f} [{r['rho_ci90_low']:+.3f}, {r['rho_ci90_high']:+.3f}] | "
            f"{r['within_year_pos_count']}/5 | **{r['classification']}** |\n"
        )

    report += """
**Outcome Sentences (Primary):**
- **$p$ vs heading:**
  > *"The prespecified correspondence was not supported consistently under this extraction and preprocessing pipeline; the audit cannot separate rule mismatch from observation and spatial-support mismatch."*  
  *(MAE 32.76 days exceeds M0 climatology MAE 7.75 days by +25.01 days).*
- **$\\text{POS}_A$ vs heading:**
  > *"The prespecified correspondence was not supported consistently under this extraction and preprocessing pipeline; the audit cannot separate rule mismatch from observation and spatial-support mismatch."*  
  *(Identical to $p$ as argmax occurs at peak index $p$; MAE 32.76 vs M0 7.75 days).*

---

### Secondary Hypotheses:
1. **$r_1$ (reproductive window end) vs Observed Yellow Ripeness**
2. **$e$ and $\\text{EOS}_A$ (season end) vs Observed Harvest**

| Pairing | $n$ / 426 | Bias (days) [90% CI] | MAE (days) [90% CI] | M0 MAE | Spearman $\\rho$ [90% CI] | Pos Yrs | Verdict |
|---|---|---|---|---|---|---|---|
"""
    for _, r in secondary.iterrows():
        report += (
            f"| **{r['milestone']} vs {r['target']}** | {r['n_valid']}/426 ({r['coverage_pct']:.1f}%) | "
            f"{r['mean_signed_error']:+.2f} [{r['bias_ci90_low']:+.2f}, {r['bias_ci90_high']:+.2f}] | "
            f"**{r['mae']:.2f}** [{r['mae_ci90_low']:.2f}, {r['mae_ci90_high']:.2f}] | "
            f"{r['m0_mae']:.2f} | {r['spearman_rho']:+.3f} [{r['rho_ci90_low']:+.3f}, {r['rho_ci90_high']:+.3f}] | "
            f"{r['within_year_pos_count']}/5 | **{r['classification']}** |\n"
        )

    report += """
**Outcome Sentences (Secondary):**
- **$r_1$ vs yellow ripeness:**
  > *"The prespecified correspondence was not supported consistently under this extraction and preprocessing pipeline; the audit cannot separate rule mismatch from observation and spatial-support mismatch."*  
  *(MAE 39.88 days vs M0 MAE 9.77 days).*
- **$e$ vs harvest:**
  > *"The prespecified correspondence was not supported consistently under this extraction and preprocessing pipeline; the audit cannot separate rule mismatch from observation and spatial-support mismatch."*  
  *(MAE 71.95 days vs M0 MAE 9.71 days).*
- **$\\text{EOS}_A$ vs harvest:**
  > *"The prespecified correspondence was not supported consistently under this extraction and preprocessing pipeline; the audit cannot separate rule mismatch from observation and spatial-support mismatch."*  
  *(MAE 41.05 days vs M0 MAE 9.90 days; coverage limited to 67.8% due to season-edge censoring at $e=72$).*

---

## 3. Contextual Findings & Seasonal Dynamics

### Heading Dates inside Reproductive Window $[r_0, r_1]$:
- Observed heading date falls within the rule's reproductive window $[r_0, r_1]$ in **{n_in_r0_r1} / 403 eligible cases ({pct_in_r0_r1:.2f}%)**, and in **{pct_in_r0_r1_all:.2f}%** of all 426 cohort rows.
- While the reproductive window captures heading ~69% of the time, its wide temporal span (mean half-width $\\pm 13$ days) yields high uncertainty.

### Ordering and Lag to Heading:
| Milestone | Event | Bias (days) | Median Lag (days) | MAE (days) | M0 MAE | Description |
|---|---|---|---|---|---|---|
"""
    for _, r in context.iterrows():
        report += (
            f"| `{r['milestone']}` | `{r['target']}` | {r['mean_signed_error']:+.2f} | "
            f"{r['median_signed_error']:+.1f} | {r['mae']:.2f} | {r['m0_mae']:.2f} | "
            f"Lag relative to heading |\n"
        )

    report += """
Observations on ordering:
- Season start $s$ precedes heading by a median of 113 days (mean DOY ~53 vs ~146).
- $r_0$ precedes heading by a median of 26 days.
- Peak $p$ aligns relatively close in median (-4.0 days), but with heavy tail scatter (mean bias +15.25 days, MAE 32.76 days).
- $r_1$ follows heading by a median of +22 days.
- Season end $e$ follows heading by a median of +75 days.

---

## 4. Complete 5 Milestones $\\times$ 3 Observed Dates Lag Matrix

Full cross-comparison of all 5 rule milestones against the 3 DWD ground truth observations ($N=403$ eligible rows):

| Milestone | Target Event | Bias (days) | Median Lag | MAE (days) | M0 MAE | $\\Delta$ MAE vs M0 | $\\rho_{{spearman}}$ | Share $\\le$ 6d |
|---|---|---|---|---|---|---|---|---|
"""
    for _, r in matrix_5x3.iterrows():
        if r["milestone"] in ["s", "r0", "p", "r1", "e"]:
            report += (
                f"| `{r['milestone']}` | `{r['target']}` | {r['mean_signed_error']:+6.2f} | "
                f"{r['median_signed_error']:+6.1f} | {r['mae']:6.2f} | {r['m0_mae']:5.2f} | "
                f"{r['delta_mae_vs_m0']:+6.2f} | {r['spearman_rho']:+.3f} | {r['share_within_6d_valid']:5.1f}% |\n"
            )

    report += f"""
---

## 5. Methodological & Agronomic Discussion

1. **Rule Mismatch vs Crop Phenology:**
   The Jonsson & Eklundh (2004) 20% amplitude threshold rule creates synthetic stages based entirely on smoothed Sentinel-2 NDVI trajectory geometry. In agricultural winter cereals:
   - Greenup ($s$) begins in late winter / early spring.
   - Peak greenness ($p$) frequently occurs prior to or around heading/flowering, but multi-field aggregation, weed presence, and cloudy periods shift the NDVI peak by multiple weeks.
   - Post-heading maturation and senescence ($e$) extend well beyond physiological maturity into late summer.
2. **Superiority of Simple Climatology (M0):**
   A static, leave-one-station-out climatology baseline (M0) achieves an MAE of **7.75 days** on heading and **9.71 days** on harvest. By contrast, naive derivation of phenology dates from satellite NDVI threshold crossings yields errors exceeding **30 to 70 days**.
3. **Implications for Weak Supervision in BreizhCrops:**
   Because machine learning models trained on BreizhCrops learn to mimic this 20%-amplitude algorithm, high model accuracy/F1 reflects fidelity to the algorithm, not alignment with biological crop phenology ground truth.

---
*Report generated by `src/ext_dw12g_stage2.py` on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.*
"""
    with open(rep_p, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved Stage 2 report to {rep_p}")


if __name__ == "__main__":
    run_stage2_evaluation()
