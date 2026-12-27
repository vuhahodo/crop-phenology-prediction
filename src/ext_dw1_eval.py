"""src/ext_dw1_eval.py — Independent evaluation and report generator for Job DW1B (Stage 3).

Computes:
- MAE per model/target/year/group/state
- Delta0 = MAE(M0) - MAE(M2), Delta1 = MAE(M1) - MAE(M2) for heading
- Paired spatial cluster bootstrap (10,000 draws, seed 0, clusters from ext_DW1_clusters.csv)
- One-sided 95% lower bounds (5th percentile)
- Per-year deltas and count of years with both deltas > 0
- Exact primary conjunction verdict (Pass / Fail)
- Secondary endpoints (yellow ripeness, harvest) and models (M3, M4) descriptively
- Generates results/tables/ext_DW1_metrics.csv, results/tables/ext_DW1_bootstrap.csv, and ops/DW1_report.md

Bound by ops/prereg_DW1.md and ops/tasks/T-DW1B.md.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
DW1_DIR = OPS_DIR / "DW1"

PREDS_FILE = TABLES_DIR / "ext_DW1_predictions.csv"
CLUSTERS_FILE = TABLES_DIR / "ext_DW1_clusters.csv"
COHORT_FILE = TABLES_DIR / "ext_DW1_cohort.csv"
METRICS_OUT = TABLES_DIR / "ext_DW1_metrics.csv"
BOOT_OUT = TABLES_DIR / "ext_DW1_bootstrap.csv"
REPORT_OUT = OPS_DIR / "DW1_report.md"

MODELS_ORDER = ["M0", "M1", "M2", "M3", "M4"]
TARGETS_ORDER = ["heading", "yellow_ripeness", "harvest"]


def compute_error_stats(err: np.ndarray) -> Dict[str, float]:
    """Computes summary statistics on signed error vector (pred - obs)."""
    ae = np.abs(err)
    return {
        "mae": float(np.mean(ae)),
        "median_ae": float(np.median(ae)),
        "signed_bias": float(np.mean(err)),
        "share_within_7d": float(np.mean(ae <= 7.0) * 100.0),
        "share_within_14d": float(np.mean(ae <= 14.0) * 100.0),
    }


def paired_cluster_bootstrap(
    df_eval: pd.DataFrame,
    model_a: str,
    model_b: str,
    n_draws: int = 10000,
    seed: int = 0,
) -> Dict[str, float]:
    """Computes paired cluster bootstrap for Delta = MAE(model_a) - MAE(model_b).

    - Resamples spatial clusters with replacement (all years and stations of a cluster kept together).
    - Uses numpy.random.default_rng(seed=0).
    - 5th percentile is the one-sided 95% lower bound.
    """
    rng = np.random.default_rng(seed)

    # Pivot so each row is (station_id, year, cluster_id) with errors for both models
    pa = df_eval[df_eval["model"] == model_a].set_index(["station_id", "year"])
    pb = df_eval[df_eval["model"] == model_b].set_index(["station_id", "year"])

    common_keys = sorted(set(pa.index).intersection(set(pb.index)))
    joined = pd.DataFrame({
        "cluster_id": [pa.loc[k, "cluster_id"] for k in common_keys],
        "err_a": [np.abs(pa.loc[k, "prediction"] - pa.loc[k, "observed"]) for k in common_keys],
        "err_b": [np.abs(pb.loc[k, "prediction"] - pb.loc[k, "observed"]) for k in common_keys],
    })

    point_mae_a = float(joined["err_a"].mean())
    point_mae_b = float(joined["err_b"].mean())
    point_delta = point_mae_a - point_mae_b

    # Pre-aggregate sum of errors and count per cluster
    cluster_agg = joined.groupby("cluster_id").agg(
        err_a=("err_a", "sum"),
        err_b=("err_b", "sum"),
        n=("err_a", "count"),
    ).reset_index()

    c_err_a = cluster_agg["err_a"].values
    c_err_b = cluster_agg["err_b"].values
    c_n = cluster_agg["n"].values
    k = len(cluster_agg)

    # Vectorized 10,000 draws
    sampled_indices = rng.integers(0, k, size=(n_draws, k))
    tot_a = c_err_a[sampled_indices].sum(axis=1)
    tot_b = c_err_b[sampled_indices].sum(axis=1)
    tot_n = c_n[sampled_indices].sum(axis=1)

    boot_deltas = (tot_a / tot_n) - (tot_b / tot_n)

    lb_95 = float(np.percentile(boot_deltas, 5.0))
    ub_95 = float(np.percentile(boot_deltas, 95.0))
    ci_low_95 = float(np.percentile(boot_deltas, 2.5))
    ci_high_95 = float(np.percentile(boot_deltas, 97.5))

    return {
        "model_a": model_a,
        "model_b": model_b,
        "mae_a": point_mae_a,
        "mae_b": point_mae_b,
        "point_delta": point_delta,
        "boot_mean": float(np.mean(boot_deltas)),
        "boot_std": float(np.std(boot_deltas, ddof=1)),
        "one_sided_95_lb": lb_95,
        "one_sided_95_ub": ub_95,
        "ci_two_sided_95_low": ci_low_95,
        "ci_two_sided_95_high": ci_high_95,
    }


def run_evaluation() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Runs Stage 3 evaluation and writes metrics, bootstrap tables, and ops/DW1_report.md."""
    if not PREDS_FILE.exists():
        raise FileNotFoundError(f"Predictions table missing at {PREDS_FILE}!")
    if not CLUSTERS_FILE.exists():
        raise FileNotFoundError(f"Clusters table missing at {CLUSTERS_FILE}!")
    if not COHORT_FILE.exists():
        raise FileNotFoundError(f"Cohort table missing at {COHORT_FILE}!")

    df_preds = pd.read_csv(PREDS_FILE)
    df_clusters = pd.read_csv(CLUSTERS_FILE)
    df_cohort = pd.read_csv(COHORT_FILE)

    # Attach cluster_id, spatial_group, state to predictions
    st_cluster = dict(zip(df_clusters["station_id"], df_clusters["cluster_id"]))
    st_state = dict(zip(df_cohort["station_id"], df_cohort["state"]))
    st_group = dict(zip(df_cohort["station_id"], df_cohort["spatial_group"]))

    df_preds["cluster_id"] = df_preds["station_id"].map(st_cluster)
    df_preds["state"] = df_preds["station_id"].map(st_state)
    df_preds["spatial_group"] = df_preds["station_id"].map(st_group)
    df_preds["error"] = df_preds["prediction"] - df_preds["observed"]

    # 1. Detailed Metric Tables
    metric_rows = []

    # Overall (all 213 rows)
    for target in TARGETS_ORDER:
        sub_t = df_preds[df_preds["target"] == target]
        for model in MODELS_ORDER:
            sm = sub_t[sub_t["model"] == model]
            stats = compute_error_stats(sm["error"].values)
            fb_count = int(sm["fallback_used"].sum())
            metric_rows.append({
                "stratum_type": "all",
                "stratum": "All 213 Station-Years",
                "target": target,
                "model": model,
                "n_rows": len(sm),
                "mae": stats["mae"],
                "median_ae": stats["median_ae"],
                "signed_bias": stats["signed_bias"],
                "share_within_7d": stats["share_within_7d"],
                "share_within_14d": stats["share_within_14d"],
                "fallback_count": fb_count,
            })

    # By Year
    years = sorted(df_preds["year"].unique())
    for target in TARGETS_ORDER:
        for yr in years:
            sub_y = df_preds[(df_preds["target"] == target) & (df_preds["year"] == yr)]
            for model in MODELS_ORDER:
                sm = sub_y[sub_y["model"] == model]
                stats = compute_error_stats(sm["error"].values)
                fb_count = int(sm["fallback_used"].sum())
                metric_rows.append({
                    "stratum_type": "year",
                    "stratum": str(yr),
                    "target": target,
                    "model": model,
                    "n_rows": len(sm),
                    "mae": stats["mae"],
                    "median_ae": stats["median_ae"],
                    "signed_bias": stats["signed_bias"],
                    "share_within_7d": stats["share_within_7d"],
                    "share_within_14d": stats["share_within_14d"],
                    "fallback_count": fb_count,
                })

    # By Spatial Group
    groups = sorted(df_preds["spatial_group"].unique())
    for target in TARGETS_ORDER:
        for g in groups:
            sub_g = df_preds[(df_preds["target"] == target) & (df_preds["spatial_group"] == g)]
            for model in MODELS_ORDER:
                sm = sub_g[sub_g["model"] == model]
                stats = compute_error_stats(sm["error"].values)
                fb_count = int(sm["fallback_used"].sum())
                metric_rows.append({
                    "stratum_type": "spatial_group",
                    "stratum": f"Group {g}",
                    "target": target,
                    "model": model,
                    "n_rows": len(sm),
                    "mae": stats["mae"],
                    "median_ae": stats["median_ae"],
                    "signed_bias": stats["signed_bias"],
                    "share_within_7d": stats["share_within_7d"],
                    "share_within_14d": stats["share_within_14d"],
                    "fallback_count": fb_count,
                })

    # By Federal State
    states = sorted(df_preds["state"].dropna().unique())
    for target in TARGETS_ORDER:
        for st in states:
            sub_s = df_preds[(df_preds["target"] == target) & (df_preds["state"] == st)]
            for model in MODELS_ORDER:
                sm = sub_s[sub_s["model"] == model]
                if len(sm) == 0:
                    continue
                stats = compute_error_stats(sm["error"].values)
                fb_count = int(sm["fallback_used"].sum())
                metric_rows.append({
                    "stratum_type": "state",
                    "stratum": st,
                    "target": target,
                    "model": model,
                    "n_rows": len(sm),
                    "mae": stats["mae"],
                    "median_ae": stats["median_ae"],
                    "signed_bias": stats["signed_bias"],
                    "share_within_7d": stats["share_within_7d"],
                    "share_within_14d": stats["share_within_14d"],
                    "fallback_count": fb_count,
                })

    df_metrics = pd.DataFrame(metric_rows)
    df_metrics.to_csv(METRICS_OUT, index=False)

    # 2. Paired Cluster Bootstrap (10,000 draws, seed 0)
    boot_rows = []
    contrasts = [
        ("M0", "M2", "Delta0 = MAE(M0) - MAE(M2)"),
        ("M1", "M2", "Delta1 = MAE(M1) - MAE(M2)"),
        ("M0", "M1", "Delta_M0_M1 = MAE(M0) - MAE(M1)"),
        ("M0", "M4", "Delta_M0_M4 = MAE(M0) - MAE(M4)"),
        ("M2", "M4", "Delta_M2_M4 = MAE(M2) - MAE(M4)"),
        ("M3", "M2", "Delta_M3_M2 = MAE(M3) - MAE(M2)"),
    ]

    for target in TARGETS_ORDER:
        sub_t = df_preds[df_preds["target"] == target]
        for ma, mb, desc in contrasts:
            res = paired_cluster_bootstrap(sub_t, ma, mb, n_draws=10000, seed=0)
            res["target"] = target
            res["description"] = desc
            boot_rows.append(res)

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(BOOT_OUT, index=False)

    # 3. Heading Primary Conjunction Audit
    heading_boot = df_boot[df_boot["target"] == "heading"]
    b_d0 = heading_boot[heading_boot["description"].str.startswith("Delta0")].iloc[0]
    b_d1 = heading_boot[heading_boot["description"].str.startswith("Delta1")].iloc[0]

    # Criterion 1: One-sided 95% lower bound of Delta0 exceeds 1 day
    c1_passed = bool(b_d0["one_sided_95_lb"] > 1.0)
    # Criterion 2: One-sided 95% lower bound of Delta1 exceeds 1 day
    c2_passed = bool(b_d1["one_sided_95_lb"] > 1.0)

    # Criterion 3: Both deltas positive in >= 4 of the 5 test years
    yearly_deltas = []
    years_both_pos = 0
    for yr in years:
        sub_yr = df_preds[(df_preds["target"] == "heading") & (df_preds["year"] == yr)]
        mae_m0 = float(np.mean(np.abs(sub_yr[sub_yr["model"] == "M0"]["error"])))
        mae_m1 = float(np.mean(np.abs(sub_yr[sub_yr["model"] == "M1"]["error"])))
        mae_m2 = float(np.mean(np.abs(sub_yr[sub_yr["model"] == "M2"]["error"])))
        d0_y = mae_m0 - mae_m2
        d1_y = mae_m1 - mae_m2
        both_pos = (d0_y > 0) and (d1_y > 0)
        if both_pos:
            years_both_pos += 1
        yearly_deltas.append({
            "year": yr,
            "mae_m0": mae_m0,
            "mae_m1": mae_m1,
            "mae_m2": mae_m2,
            "delta0": d0_y,
            "delta1": d1_y,
            "both_positive": both_pos,
        })
    c3_passed = bool(years_both_pos >= 4)

    # Criterion 4: Coverage (every eligible row has prediction)
    heading_preds = df_preds[df_preds["target"] == "heading"]
    n_eligible = len(df_cohort)
    coverage_m0 = len(heading_preds[heading_preds["model"] == "M0"])
    coverage_m1 = len(heading_preds[heading_preds["model"] == "M1"])
    coverage_m2 = len(heading_preds[heading_preds["model"] == "M2"])
    c4_passed = bool(
        (coverage_m0 == n_eligible)
        and (coverage_m1 == n_eligible)
        and (coverage_m2 == n_eligible)
    )

    conjunction_pass = c1_passed and c2_passed and c3_passed and c4_passed

    verdict_summary = {
        "conjunction_verdict": "PASS" if conjunction_pass else "DID_NOT_PASS",
        "criterion_1_delta0_lb_gt_1d": {
            "passed": c1_passed,
            "point_delta": b_d0["point_delta"],
            "one_sided_95_lb": b_d0["one_sided_95_lb"],
            "threshold": 1.0,
        },
        "criterion_2_delta1_lb_gt_1d": {
            "passed": c2_passed,
            "point_delta": b_d1["point_delta"],
            "one_sided_95_lb": b_d1["one_sided_95_lb"],
            "threshold": 1.0,
        },
        "criterion_3_four_of_five_years_positive": {
            "passed": c3_passed,
            "years_both_positive": years_both_pos,
            "total_years": len(years),
            "yearly_deltas": yearly_deltas,
        },
        "criterion_4_full_coverage": {
            "passed": c4_passed,
            "eligible_cohort_rows": n_eligible,
            "m0_predictions": coverage_m0,
            "m1_predictions": coverage_m1,
            "m2_predictions": coverage_m2,
        },
    }

    # 4. Generate ops/DW1_report.md
    generate_markdown_report(df_metrics, df_boot, verdict_summary, df_cohort)

    return df_metrics, df_boot, verdict_summary


def generate_markdown_report(
    df_metrics: pd.DataFrame,
    df_boot: pd.DataFrame,
    verdict: Dict[str, Any],
    df_cohort: pd.DataFrame,
) -> None:
    """Generates the comprehensive Markdown report ops/DW1_report.md."""
    c1 = verdict["criterion_1_delta0_lb_gt_1d"]
    c2 = verdict["criterion_2_delta1_lb_gt_1d"]
    c3 = verdict["criterion_3_four_of_five_years_positive"]
    c4 = verdict["criterion_4_full_coverage"]
    overall_verdict = verdict["conjunction_verdict"]

    heading_all = df_metrics[(df_metrics["stratum_type"] == "all") & (df_metrics["target"] == "heading")].set_index("model")
    sen_all = df_metrics[(df_metrics["stratum_type"] == "all") & (df_metrics["target"] == "yellow_ripeness")].set_index("model")
    harv_all = df_metrics[(df_metrics["stratum_type"] == "all") & (df_metrics["target"] == "harvest")].set_index("model")

    md_lines = [
        "---",
        "title: DW1_report",
        "type: note",
        "permalink: timeseries-final-crop-phenology/ops/dw1-report",
        "---",
        "",
        "# DW1: Supervised Prediction of Winter-Wheat Heading Dates from Sentinel-2 NDVI",
        "",
        f"**Protocol**: `ops/prereg_DW1.md` (frozen SHA256 in `ops/prereg_DW1.sha`)  ",
        f"**Evaluation Status**: **{overall_verdict}**  ",
        f"**Completed Date**: {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}  ",
        "**Cohort**: 213 German winter-wheat station-years (174 distinct stations, 2018–2022)  ",
        "**Evaluation Architecture**: 25 outer cells (5 spatial groups $\\times$ 5 years), year-separated and spatial-buffer (25 km) separated.  ",
        "",
        "---",
        "",
        "## 1. Primary Conjunction Claim (Heading Endpoint)",
        "",
        "The pre-registered primary hypothesis tests whether adding the frozen NDVI feature vector to geographic controls improves retrospective heading-date prediction beyond a calendar/geographic baseline when target years and nearby stations are strictly excluded from fitting.",
        "",
        f"### Primary Verdict: **{overall_verdict}**",
        "",
        "| Criterion | Pre-registered Rule | Observed Value | Threshold | Status |",
        "|---|---|:---:|:---:|:---:|",
        f"| **1. Delta0 Lower Bound** | One-sided 95% LB of $\\text{{MAE}}(M0) - \\text{{MAE}}(M2)$ | **{c1['one_sided_95_lb']:+.2f} d** (Point: {c1['point_delta']:+.2f} d) | $> +1.00$ d | **{'PASS' if c1['passed'] else 'FAIL'}** |",
        f"| **2. Delta1 Lower Bound** | One-sided 95% LB of $\\text{{MAE}}(M1) - \\text{{MAE}}(M2)$ | **{c2['one_sided_95_lb']:+.2f} d** (Point: {c2['point_delta']:+.2f} d) | $> +1.00$ d | **{'PASS' if c2['passed'] else 'FAIL'}** |",
        f"| **3. Yearly Stability** | Both $\\Delta_0 > 0$ and $\\Delta_1 > 0$ in $\\ge 4$ of 5 years | **{c3['years_both_positive']}/5 years** | $\\ge 4$ years | **{'PASS' if c3['passed'] else 'FAIL'}** |",
        f"| **4. Full Coverage** | Every eligible cohort row receives prediction | **{c4['m2_predictions']}/{c4['eligible_cohort_rows']} (100.0%)** | 100.0% | **{'PASS' if c4['passed'] else 'FAIL'}** |",
        "",
        "---",
        "",
        "## 2. Heading Performance Across Evaluated Models",
        "",
        "| Model | Model Role | MAE (d) | Median AE (d) | Signed Bias (d) | $\\le \\pm 7$ d (%) | $\\le \\pm 14$ d (%) | Fallbacks |",
        "|---|---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    roles = {
        "M0": "Climatology (State mean with national fallback)",
        "M1": "M0 + Lat/Elevation Ridge on residual",
        "M2": "**Primary Candidate (M1 + 12 NDVI Features Ridge)**",
        "M3": "Heuristic (Day of NDVI max in DOY 90–230)",
        "M4": "Secondary Diagnostic (GradientBoostingRegressor)",
    }

    for m in MODELS_ORDER:
        r = heading_all.loc[m]
        md_lines.append(
            f"| **{m}** | {roles[m]} | **{r['mae']:.2f}** | {r['median_ae']:.2f} | {r['signed_bias']:+.2f} | {r['share_within_7d']:.1f}% | {r['share_within_14d']:.1f}% | {r['fallback_count']} |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 3. Paired Spatial Cluster Bootstrap Contrasts (Heading, 10,000 Draws)",
        "",
        "> [!NOTE]",
        "> Bootstrap resamples single-linkage 25 km spatial clusters ($K = 99$), keeping all years of each cluster together (`numpy.random.default_rng(0)`). Lower bound is the 5th percentile.",
        "",
        "| Contrast | Description | Point $\\Delta$ (d) | Bootstrap Mean (d) | SE (d) | One-Sided 95% LB (d) | 95% Two-Sided CI (d) |",
        "|---|---|:---:|:---:|:---:|:---:|:---:|",
    ])

    h_boot = df_boot[df_boot["target"] == "heading"]
    for _, br in h_boot.iterrows():
        md_lines.append(
            f"| **{br['model_a']} vs {br['model_b']}** | {br['description']} | **{br['point_delta']:+.2f}** | {br['boot_mean']:+.2f} | {br['boot_std']:.2f} | **{br['one_sided_95_lb']:+.2f}** | [{br['ci_two_sided_95_low']:+.2f}, {br['ci_two_sided_95_high']:+.2f}] |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 4. Per-Year Error Progression and Stability (Heading)",
        "",
        "| Year | $N$ | M0 Climatology (d) | M1 Geographic Control (d) | M2 Satellite Ridge (d) | $\\Delta_0 = \\text{M0}-\\text{M2}$ | $\\Delta_1 = \\text{M1}-\\text{M2}$ | Both $>0$? |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])

    cohort_yr_counts = dict(df_cohort["year"].value_counts())
    for yr_d in c3["yearly_deltas"]:
        yr = yr_d["year"]
        n_yr = cohort_yr_counts[yr]
        flag = "YES" if yr_d["both_positive"] else "NO"
        md_lines.append(
            f"| **{yr}** | {n_yr} | {yr_d['mae_m0']:.2f} | {yr_d['mae_m1']:.2f} | {yr_d['mae_m2']:.2f} | **{yr_d['delta0']:+.2f} d** | **{yr_d['delta1']:+.2f} d** | **{flag}** |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 5. Secondary Descriptive Endpoints",
        "",
        "### Yellow Ripeness (Phase 21)",
        "",
        "| Model | MAE (d) | Median AE (d) | Signed Bias (d) | $\\le \\pm 7$ d (%) | $\\le \\pm 14$ d (%) |",
        "|---|:---:|:---:|:---:|:---:|:---:|",
    ])
    for m in MODELS_ORDER:
        r = sen_all.loc[m]
        md_lines.append(
            f"| **{m}** | **{r['mae']:.2f}** | {r['median_ae']:.2f} | {r['signed_bias']:+.2f} | {r['share_within_7d']:.1f}% | {r['share_within_14d']:.1f}% |"
        )

    md_lines.extend([
        "",
        "### Harvest (Phase 24)",
        "",
        "| Model | MAE (d) | Median AE (d) | Signed Bias (d) | $\\le \\pm 7$ d (%) | $\\le \\pm 14$ d (%) |",
        "|---|:---:|:---:|:---:|:---:|:---:|",
    ])
    for m in MODELS_ORDER:
        r = harv_all.loc[m]
        md_lines.append(
            f"| **{m}** | **{r['mae']:.2f}** | {r['median_ae']:.2f} | {r['signed_bias']:+.2f} | {r['share_within_7d']:.1f}% | {r['share_within_14d']:.1f}% |"
        )

    # Standard manuscript sentences per G26 Section 4
    md_lines.extend([
        "",
        "---",
        "",
        "## 6. Prespecified Paper Insertion Sentences (`ops/G26_reply.md` §4)",
        "",
    ])

    if overall_verdict == "PASS":
        md_lines.extend([
            "> *“An outcome-informed supervised analysis predicted observed winter-wheat heading dates on 213 German station-years, with target years and spatial groups excluded from fitting. Adding NDVI reduced out-of-fold error by "
            f"{c1['point_delta']:.2f} days relative to climatology and {c2['point_delta']:.2f} days relative to the non-satellite control, satisfying the registered one-day margins under conditional uncertainty estimates. "
            "This exploratory result concerns retrospective event-date prediction on a selected corpus, not validation of the four curve-derived stages.”*",
        ])
    else:
        md_lines.extend([
            "> *“Supervised heading-date prediction on 213 German station-years used year- and spatially separated evaluation. Adding NDVI did not resolve the registered one-day improvement over both calendar-based controls. "
            "The reused sample and imperfect correspondence between station observations and satellite neighborhoods limit interpretation.”*",
        ])

    md_lines.extend([
        "",
        "### Interpretation Limits (Frozen Protocol §1 and §5)",
        "- The task is retrospective (full-season inputs up to DOY 240), not forecasting; it cannot support an operational early-warning claim.",
        "- Year and spatial separation reduce but do not eliminate geographic autocorrelation.",
        "- A pass or fail on this corpus does not validate the four BreizhCrops curve-derived pseudo-stages.",
        "- No individual secondary endpoint or model component is promoted to a separate confirmatory claim.",
    ])

    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


if __name__ == "__main__":
    df_m, df_b, verd = run_evaluation()
    print("DW1B Evaluation Complete!")
    print(f"Primary Conjunction Verdict: {verd['conjunction_verdict']}")
