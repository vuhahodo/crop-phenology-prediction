"""src/ext_dw2_eval.py — Evaluation and Hypothesis Testing for Job DW2 (Stage 1).

Bound by ops/prereg_DW2.md and ops/tasks/T-DW2B.md.
No network access; no software installs; new files only.

Hard rules (Outcome Blindness):
- Refuses to compute any MAE, error, correlation, delta or score on DW2 cohort unless ops/DW2/GO.flag exists.
- Supports running on DW1 cohort (--cohort dw1) for the DW2B parity test.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
DW2_DIR = OPS_DIR / "DW2"
GO_FLAG = DW2_DIR / "GO.flag"

TARGETS_ORDER = ["heading", "yellow_ripeness", "harvest"]
TARGET_COLS = {
    "heading": "heading_doy",
    "yellow_ripeness": "yellow_ripeness_doy",
    "harvest": "harvest_doy",
}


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
    - One-sided 95% lower bound: 5th percentile.
    - Two-sided 90% confidence interval: [5th percentile, 95th percentile] per prereg section 4.
    """
    rng = np.random.default_rng(seed)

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

    cluster_agg = joined.groupby("cluster_id").agg(
        err_a=("err_a", "sum"),
        err_b=("err_b", "sum"),
        n=("err_a", "count"),
    ).reset_index()

    c_err_a = cluster_agg["err_a"].values
    c_err_b = cluster_agg["err_b"].values
    c_n = cluster_agg["n"].values
    k = len(cluster_agg)

    sampled_indices = rng.integers(0, k, size=(n_draws, k))
    tot_a = c_err_a[sampled_indices].sum(axis=1)
    tot_b = c_err_b[sampled_indices].sum(axis=1)
    tot_n = c_n[sampled_indices].sum(axis=1)

    boot_deltas = (tot_a / tot_n) - (tot_b / tot_n)

    lb_95 = float(np.percentile(boot_deltas, 5.0))
    ub_95 = float(np.percentile(boot_deltas, 95.0))
    ci_90_low = float(np.percentile(boot_deltas, 5.0))
    ci_90_high = float(np.percentile(boot_deltas, 95.0))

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
        "ci_two_sided_90_low": ci_90_low,
        "ci_two_sided_90_high": ci_90_high,
    }


def evaluate_predictions(cohort_name: str = "dw2") -> Dict[str, Any]:
    """Joins sealed predictions with outer targets and evaluates primary and secondary hypotheses."""
    if cohort_name == "dw2" and not GO_FLAG.exists():
        msg = f"Outcome blindness gate: {GO_FLAG} does NOT exist. Refusing to evaluate on DW2 cohort."
        print(f"[GATE BLOCKED] {msg}")
        return {"status": "BLOCKED", "reason": msg}

    prefix = "ext_DW1_" if cohort_name == "dw1" else "ext_DW2_"
    preds_file = TABLES_DIR / f"{prefix}predictions.csv"
    cohort_file = TABLES_DIR / f"{prefix}cohort.csv"
    clusters_file = TABLES_DIR / f"{prefix}clusters.csv"

    if not preds_file.exists():
        raise FileNotFoundError(f"Predictions file missing: {preds_file}")

    df_preds = pd.read_csv(preds_file)
    df_cohort = pd.read_csv(cohort_file)
    df_clusters = pd.read_csv(clusters_file)

    st_cluster_map = dict(zip(df_clusters["station_id"], df_clusters["cluster_id"]))
    df_preds["cluster_id"] = df_preds["station_id"].map(st_cluster_map)

    # Attach observed target values strictly post-sealing
    target_obs_maps = {}
    for t_name, col in TARGET_COLS.items():
        obs_map = {(int(r["station_id"]), int(r["year"])): float(r[col]) for _, r in df_cohort.iterrows()}
        target_obs_maps[t_name] = obs_map

    obs_vals = []
    for _, r in df_preds.iterrows():
        key = (int(r["station_id"]), int(r["year"]))
        obs_vals.append(target_obs_maps[r["target"]].get(key, np.nan))
    df_preds["observed"] = obs_vals

    metrics_rows = []
    boot_rows = []

    for t_name in TARGETS_ORDER:
        sub_t = df_preds[df_preds["target"] == t_name]
        models = ["M0", "M1", "M2", "M3", "M4"] if t_name == "heading" else ["M0", "M1", "M2", "M4"]

        # 1. Global Metrics
        for m in models:
            sub_m = sub_t[sub_t["model"] == m]
            if len(sub_m) == 0:
                continue
            err = sub_m["prediction"].values - sub_m["observed"].values
            stats = compute_error_stats(err)
            metrics_rows.append({
                "target": t_name,
                "model": m,
                "stratum": "global",
                "stratum_value": "all",
                "n": len(sub_m),
                **stats,
            })

            # By year
            for yr, grp in sub_m.groupby("year"):
                err_yr = grp["prediction"].values - grp["observed"].values
                stats_yr = compute_error_stats(err_yr)
                metrics_rows.append({
                    "target": t_name,
                    "model": m,
                    "stratum": "year",
                    "stratum_value": str(yr),
                    "n": len(grp),
                    **stats_yr,
                })

        # 2. Bootstrap Deltas
        contrasts = [("M0", "M2"), ("M1", "M2"), ("M4", "M2")]
        for ma, mb in contrasts:
            boot_res = paired_cluster_bootstrap(sub_t, ma, mb, n_draws=10000, seed=0)
            boot_rows.append({
                "target": t_name,
                "stratum": "global",
                "stratum_value": "all",
                **boot_res,
            })

    df_metrics = pd.DataFrame(metrics_rows)
    df_boot = pd.DataFrame(boot_rows)

    out_metrics_csv = TABLES_DIR / f"{prefix}metrics.csv"
    out_boot_csv = TABLES_DIR / f"{prefix}bootstrap.csv"

    df_metrics.to_csv(out_metrics_csv, index=False)
    df_boot.to_csv(out_boot_csv, index=False)

    print(f"Saved {out_metrics_csv}")
    print(f"Saved {out_boot_csv}")

    # Primary Conjunction Check (Heading)
    heading_boot = df_boot[df_boot["target"] == "heading"]
    b_d0 = heading_boot[(heading_boot["model_a"] == "M0") & (heading_boot["model_b"] == "M2")].iloc[0]
    b_d1 = heading_boot[(heading_boot["model_a"] == "M1") & (heading_boot["model_b"] == "M2")].iloc[0]

    cond1 = b_d0["one_sided_95_lb"] > 1.0
    cond2 = b_d1["one_sided_95_lb"] > 1.0

    # Per-year signs
    heading_m = df_metrics[(df_metrics["target"] == "heading") & (df_metrics["stratum"] == "year")]
    years = sorted(heading_m["stratum_value"].unique())
    d0_pos_years = 0
    d1_pos_years = 0
    for y in years:
        m0_mae = heading_m[(heading_m["stratum_value"] == y) & (heading_m["model"] == "M0")]["mae"].iloc[0]
        m1_mae = heading_m[(heading_m["stratum_value"] == y) & (heading_m["model"] == "M1")]["mae"].iloc[0]
        m2_mae = heading_m[(heading_m["stratum_value"] == y) & (heading_m["model"] == "M2")]["mae"].iloc[0]
        if (m0_mae - m2_mae) > 0:
            d0_pos_years += 1
        if (m1_mae - m2_mae) > 0:
            d1_pos_years += 1

    cond3 = (d0_pos_years >= 4) and (d1_pos_years >= 4)
    cond4 = len(df_preds[df_preds["target"] == "heading"]) == len(df_cohort) * 5

    verdict_pass = cond1 and cond2 and cond3 and cond4

    summary = {
        "cohort": cohort_name,
        "delta0_point": b_d0["point_delta"],
        "delta0_95_lb": b_d0["one_sided_95_lb"],
        "delta0_90_ci": [b_d0["ci_two_sided_90_low"], b_d0["ci_two_sided_90_high"]],
        "delta1_point": b_d1["point_delta"],
        "delta1_95_lb": b_d1["one_sided_95_lb"],
        "delta1_90_ci": [b_d1["ci_two_sided_90_low"], b_d1["ci_two_sided_90_high"]],
        "d0_pos_years": d0_pos_years,
        "d1_pos_years": d1_pos_years,
        "all_rows_predicted": cond4,
        "verdict": "PASS" if verdict_pass else "DID_NOT_PASS",
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="DW2 Evaluator")
    parser.add_argument("--cohort", choices=["dw1", "dw2"], default="dw2", help="Cohort to evaluate on")
    args = parser.parse_args()
    summary = evaluate_predictions(cohort_name=args.cohort)
    print("Evaluation Summary:", summary)


if __name__ == "__main__":
    main()
