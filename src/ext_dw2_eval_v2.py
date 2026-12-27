"""src/ext_dw2_eval_v2.py — Evaluation and Hypothesis Testing v2 for Job DW2 (Stage 1).

Bound by ops/prereg_DW2.md and ops/tasks/T-DW2C.md.
Changes relative to DW2B:
1. Outcome blindness gate: refuses to compute any score, MAE, delta, bootstrap on DW2 without ops/DW2/GO.flag.
2. Evaluator completeness: verifies exact expected key set (station, year, model) for every target; detects duplicates, NaNs, missing keys, and keeps fallback rows in the denominator.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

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
MODELS = ["M0", "M1", "M2", "M3", "M4"]


def validate_prediction_completeness(
    preds_df: pd.DataFrame,
    cohort_df: pd.DataFrame,
    target: str,
    models: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Validates the exact expected key set (station, year, model) for a target.

    Fails loudly on:
    - Any duplicate keys
    - Any missing expected keys
    - Any extra unexpected keys
    - Any NaN or infinite predictions
    """
    if models is None:
        models = ["M0", "M1", "M2", "M3", "M4"] if target == "heading" else ["M0", "M1", "M2", "M4"]

    sub_preds = preds_df[preds_df["target"] == target].copy()
    if sub_preds.empty:
        raise ValueError(f"No predictions found for target '{target}'!")

    # Check for duplicate keys
    key_tuples = list(zip(sub_preds["station_id"].astype(int), sub_preds["year"].astype(int), sub_preds["model"].astype(str)))
    if len(key_tuples) != len(set(key_tuples)):
        n_dups = len(key_tuples) - len(set(key_tuples))
        raise ValueError(f"Completeness violation: Detected {n_dups} duplicate (station_id, year, model) keys for target '{target}'!")

    # Build expected key set
    expected_keys: Set[Tuple[int, int, str]] = set()
    for _, r in cohort_df.iterrows():
        st = int(r["station_id"])
        yr = int(r["year"])
        for m in models:
            expected_keys.add((st, yr, m))

    actual_keys = set(key_tuples)

    missing_keys = expected_keys - actual_keys
    if missing_keys:
        raise ValueError(f"Completeness violation: Missing {len(missing_keys)} expected prediction keys for target '{target}'! Example: {list(missing_keys)[:3]}")

    extra_keys = actual_keys - expected_keys
    if extra_keys:
        raise ValueError(f"Completeness violation: Found {len(extra_keys)} unexpected prediction keys for target '{target}'! Example: {list(extra_keys)[:3]}")

    # Check non-finite predictions
    pred_vals = sub_preds["prediction"].values
    if np.isnan(pred_vals).any() or np.isinf(pred_vals).any():
        n_nan = int(np.isnan(pred_vals).sum())
        n_inf = int(np.isinf(pred_vals).sum())
        raise ValueError(f"Completeness violation: Found non-finite predictions for target '{target}' ({n_nan} NaNs, {n_inf} Infs)!")

    # Fallback accounting
    fallback_counts = {}
    fallback_col = "fallback" if "fallback" in sub_preds.columns else ("fallback_used" if "fallback_used" in sub_preds.columns else None)
    if fallback_col:
        for m in models:
            m_sub = sub_preds[sub_preds["model"] == m]
            fallback_counts[m] = int(m_sub[fallback_col].fillna(False).sum())
    else:
        fallback_counts = {m: 0 for m in models}

    total_expected = len(expected_keys)
    return {
        "status": "valid",
        "target": target,
        "n_expected_rows": total_expected,
        "n_actual_rows": len(sub_preds),
        "models_verified": models,
        "fallback_counts": fallback_counts,
        "denominators_complete": len(sub_preds) == total_expected,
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
    ci90_lo = float(np.percentile(boot_deltas, 5.0))
    ci90_hi = float(np.percentile(boot_deltas, 95.0))

    return {
        "point_delta": point_delta,
        "mae_a": point_mae_a,
        "mae_b": point_mae_b,
        "one_sided_95_lb": lb_95,
        "two_sided_90_lo": ci90_lo,
        "two_sided_90_hi": ci90_hi,
    }


def evaluate_cohort(cohort_name: str = "dw2") -> Dict[str, Any]:
    """Gated evaluation routine. Refuses to compute scores on DW2 without GO.flag."""
    if cohort_name == "dw2":
        if not GO_FLAG.exists():
            raise RuntimeError(
                f"OUTCOME BLINDNESS ENFORCED: {GO_FLAG} does not exist.\n"
                "Evaluator refuses to compute any MAE, score, or interval on the DW2 cohort."
            )

    cohort_prefix = cohort_name.upper()
    preds_file = TABLES_DIR / f"ext_{cohort_prefix}_predictions.csv"
    cohort_file = TABLES_DIR / f"ext_{cohort_prefix}_cohort.csv"
    groups_file = TABLES_DIR / f"ext_{cohort_prefix}_station_groups.csv"

    preds_df = pd.read_csv(preds_file)
    cohort_df = pd.read_csv(cohort_file)
    groups_df = pd.read_csv(groups_file)

    # 1. Validate completeness for all targets
    completeness_reports = {}
    for t_name in TARGETS_ORDER:
        completeness_reports[t_name] = validate_prediction_completeness(preds_df, cohort_df, t_name)

    # 2. Evaluate metrics per target
    # Merge observed targets and cluster_id
    eval_results = {"completeness": completeness_reports, "targets": {}}

    for t_name in TARGETS_ORDER:
        t_col = TARGET_COLS[t_name]
        t_preds = preds_df[preds_df["target"] == t_name].copy()
        t_merged = t_preds.merge(
            cohort_df[["station_id", "year", t_col]].rename(columns={t_col: "observed"}),
            on=["station_id", "year"],
            how="left",
        ).merge(
            groups_df[["station_id", "cluster_id"]].drop_duplicates("station_id"),
            on="station_id",
            how="left",
        )

        model_stats = {}
        for m in MODELS:
            m_df = t_merged[t_merged["model"] == m]
            err = (m_df["prediction"] - m_df["observed"]).values.astype(float)
            model_stats[m] = compute_error_stats(err)

        # Primary comparison Delta = MAE(M1) - MAE(M2)
        delta_m1_m2 = paired_cluster_bootstrap(t_merged, "M1", "M2")

        eval_results["targets"][t_name] = {
            "model_stats": model_stats,
            "delta_m1_m2": delta_m1_m2,
        }

    return eval_results


def main():
    parser = argparse.ArgumentParser(description="Evaluator v2 for DW2 / DW1")
    parser.add_argument("--cohort", type=str, default="dw2", choices=["dw1", "dw2"])
    args = parser.parse_args()

    results = evaluate_cohort(args.cohort)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
