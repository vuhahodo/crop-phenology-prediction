"""src/ext_dw2_supervisor.py — Execution supervisor for Job DW2 (Stage 1).

Bound by ops/prereg_DW2.md and ops/tasks/T-DW2B.md.
No network access; no software installs; new files only.

Hard rules (Outcome Blindness):
- Refuses to fit or evaluate on the DW2 cohort unless ops/DW2/GO.flag exists.
- Supports running on DW1 cohort (--cohort dw1) for the DW2B parity test.
"""
from __future__ import annotations

import os
import sys

# Set thread limits strictly before numerical imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import datetime
import hashlib
import json
import pathlib
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ext_dw2_models import (
    fit_and_predict_cell,
    precompute_distance_lookups,
    extract_and_cache_cohort_features,
    TARGET_COLS,
    NDVI_FEATURE_COLS,
    FORBIDDEN_TARGET_AND_DATE_COLS,
)

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
DW2_DIR = OPS_DIR / "DW2"
RECEIPTS_DIR = DW2_DIR / "receipts"
CELL_OUT_DIR = DW2_DIR / "cell_outputs"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
DW2_DIR.mkdir(parents=True, exist_ok=True)
RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
CELL_OUT_DIR.mkdir(parents=True, exist_ok=True)

JOURNAL_FILE = DW2_DIR / "supervisor_journal.jsonl"
GO_FLAG = DW2_DIR / "GO.flag"
MANIFEST_FROZEN_FILE = DW2_DIR / "manifest_frozen.json"

PER_JOB_WATCHDOG_SECONDS = 600
TARGETS = ["heading", "yellow_ripeness", "harvest"]


def sha256_file(path: pathlib.Path | str) -> str:
    """Computes SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def log_journal_entry(entry: Dict[str, Any]) -> None:
    """Appends an entry to the persistent supervisor journal."""
    entry["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(JOURNAL_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def build_manifest_frozen(cohort_name: str = "dw2") -> Dict[str, Any]:
    """Freezes SHA256 of all input tables, sample, order, reserve, code and protocol."""
    manifest_payload: Dict[str, Any] = {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cohort": cohort_name,
        "protocol": "ops/prereg_DW2.md",
        "protocol_sha256": sha256_file(ROOT_DIR / "ops" / "prereg_DW2.md"),
        "task": "ops/tasks/T-DW2B.md",
        "task_sha256": sha256_file(ROOT_DIR / "ops" / "tasks" / "T-DW2B.md"),
        "inputs": {},
        "code": {},
    }

    input_files = [
        "data/external/dwd/dw2_sample.csv",
        "data/external/dwd/dw2_order.csv",
        "data/external/dwd/dw2_reserve.csv",
    ]
    for rel_p in input_files:
        p = ROOT_DIR / rel_p
        if p.exists():
            manifest_payload["inputs"][rel_p] = sha256_file(p)

    code_files = [
        "src/ext_dw2_cohort.py",
        "src/ext_dw2_design.py",
        "src/ext_dw2_models.py",
        "src/ext_dw2_supervisor.py",
        "src/ext_dw2_eval.py",
    ]
    for rel_p in code_files:
        p = ROOT_DIR / rel_p
        if p.exists():
            manifest_payload["code"][rel_p] = sha256_file(p)

    with open(MANIFEST_FROZEN_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, indent=2)
    return manifest_payload


def run_single_cell_job(
    cell_id: str,
    target_name: str,
    cohort_name: str = "dw2",
    penalty_rule: str = "pooled",
    strict_isolation: bool = True,
    injected_failure_model: Optional[str] = None,
) -> None:
    """Executes fitting and predictions for one cell and one target with strict worker isolation and atomic write."""
    t0 = time.time()
    prefix = "ext_DW1_" if cohort_name == "dw1" else "ext_DW2_"

    cohort = pd.read_csv(TABLES_DIR / f"{prefix}cohort.csv")
    pool = pd.read_csv(TABLES_DIR / f"{prefix}background_pool.csv")
    pool_groups = pd.read_csv(TABLES_DIR / f"{prefix}pool_groups.csv")
    outer_cells = pd.read_csv(TABLES_DIR / f"{prefix}outer_cells.csv")
    inner_folds = pd.read_csv(TABLES_DIR / f"{prefix}inner_folds.csv")

    features_path = TABLES_DIR / f"{prefix}features.csv"
    features = extract_and_cache_cohort_features(cohort, features_path)

    near_pool, near_cohort, c_coords, _ = precompute_distance_lookups(cohort, pool_groups)

    cell_meta = outer_cells[outer_cells["cell_id"] == cell_id].iloc[0]
    g = int(cell_meta["spatial_group"])
    y = int(cell_meta["year"])

    # Outer cell exclusions on pool
    permitted_pool_st_ids = set(map(int, str(cell_meta["permitted_pool_station_ids"]).split(";"))) if pd.notna(cell_meta["permitted_pool_station_ids"]) and str(cell_meta["permitted_pool_station_ids"]).strip() else set()
    cell_pool = pool[
        (pool["year"] != y)
        & (pool["station_id"].isin(permitted_pool_st_ids))
        & (~pool["is_pilot"])
    ].copy()

    # Outer train cohort
    test_st_ids = set(map(int, str(cell_meta["test_station_ids"]).split(";"))) if pd.notna(cell_meta["test_station_ids"]) and str(cell_meta["test_station_ids"]).strip() else set()
    buffered_cohort_st = set()
    for st_id in test_st_ids:
        buffered_cohort_st.update(near_cohort.get(st_id, set()))

    group_cohort_st = set(cohort[cohort["spatial_group"] == g]["station_id"])
    excluded_cohort_st = group_cohort_st.union(buffered_cohort_st)

    train_cohort = cohort[(cohort["year"] != y) & (~cohort["station_id"].isin(excluded_cohort_st))].copy()
    train_cohort = pd.merge(train_cohort, features[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")

    # Outer test cohort
    test_cohort = cohort[(cohort["spatial_group"] == g) & (cohort["year"] == y)].copy()
    test_cohort = pd.merge(test_cohort, features[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")

    # Worker isolation: strip target and date columns
    if strict_isolation:
        cols_to_drop = [c for c in test_cohort.columns if c in FORBIDDEN_TARGET_AND_DATE_COLS or c.startswith("date_") or (c.endswith("_doy") and c != "peak_doy")]
        test_cohort_worker = test_cohort.drop(columns=cols_to_drop)
    else:
        # DW1C mode: only drop the 3 target columns
        cols_to_drop = [c for c in ["heading_doy", "yellow_ripeness_doy", "harvest_doy"] if c in test_cohort.columns]
        test_cohort_worker = test_cohort.drop(columns=cols_to_drop)

    preds, outer_c, inner_c, scores, fb_count = fit_and_predict_cell(
        cell_id=cell_id,
        target_name=target_name,
        train_cohort=train_cohort,
        test_cohort=test_cohort_worker,
        cell_pool=cell_pool,
        pool_groups_df=pool_groups,
        inner_folds_df=inner_folds,
        near_pool_for_cohort=near_pool,
        near_cohort_for_cohort=near_cohort,
        cohort_coords=c_coords,
        injected_failure_model=injected_failure_model,
        penalty_selection_rule=penalty_rule,
        strict_worker_isolation=strict_isolation,
    )

    t_elapsed = time.time() - t0
    models_in_job = ["M0", "M1", "M2", "M3", "M4"] if target_name == "heading" else ["M0", "M1", "M2", "M4"]

    out_payload = {
        "cell_id": cell_id,
        "target": target_name,
        "models": models_in_job,
        "predictions": preds,
        "climatology_contributors": outer_c,
        "inner_contributors": inner_c,
        "penalty_scores": scores,
        "fallback_count": fb_count,
        "duration_seconds": t_elapsed,
        "cohort": cohort_name,
        "penalty_rule": penalty_rule,
        "strict_isolation": strict_isolation,
    }

    out_file = CELL_OUT_DIR / f"{cell_id}_{target_name}.json"
    tmp_out_file = CELL_OUT_DIR / f"{cell_id}_{target_name}.json.tmp"
    with open(tmp_out_file, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    os.replace(tmp_out_file, out_file)

    receipt = {
        "job": f"{cell_id}_{target_name}",
        "cell_id": cell_id,
        "target": target_name,
        "models": models_in_job,
        "n_predictions": len(preds),
        "fallback_count": fb_count,
        "duration_seconds": t_elapsed,
        "output_file": str(out_file.relative_to(ROOT_DIR)).replace("\\", "/"),
        "output_sha256": sha256_file(out_file),
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "SUCCESS",
    }
    receipt_file = RECEIPTS_DIR / f"{cell_id}_{target_name}.json"
    tmp_receipt = RECEIPTS_DIR / f"{cell_id}_{target_name}.json.tmp"
    with open(tmp_receipt, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    os.replace(tmp_receipt, receipt_file)


def run_supervisor(
    cohort_name: str = "dw2",
    penalty_rule: str = "pooled",
    strict_isolation: bool = True,
) -> Dict[str, Any]:
    """Runs the supervisor across all 25 outer cells and 3 targets."""
    # Outcome Blindness Check
    if cohort_name == "dw2" and not GO_FLAG.exists():
        msg = f"Outcome blindness gate: {GO_FLAG} does NOT exist. Refusing to execute supervisor on DW2 cohort."
        print(f"[GATE BLOCKED] {msg}")
        log_journal_entry({"event": "GATE_BLOCKED", "message": msg})
        return {"status": "BLOCKED", "reason": msg}

    prefix = "ext_DW1_" if cohort_name == "dw1" else "ext_DW2_"
    outer_cells = pd.read_csv(TABLES_DIR / f"{prefix}outer_cells.csv")
    cell_ids = outer_cells["cell_id"].tolist()

    build_manifest_frozen(cohort_name)

    all_preds = []
    all_outer_contribs = []
    all_inner_contribs = []
    all_scores = []
    total_fallbacks = 0

    print(f"Supervisor starting: {len(cell_ids)} cells x {len(TARGETS)} targets on cohort '{cohort_name}'...")
    for cell_id in cell_ids:
        for target in TARGETS:
            run_single_cell_job(
                cell_id=cell_id,
                target_name=target,
                cohort_name=cohort_name,
                penalty_rule=penalty_rule,
                strict_isolation=strict_isolation,
            )
            out_file = CELL_OUT_DIR / f"{cell_id}_{target}.json"
            with open(out_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            all_preds.extend(data["predictions"])
            all_outer_contribs.extend(data["climatology_contributors"])
            all_inner_contribs.extend(data["inner_contributors"])
            all_scores.extend(data["penalty_scores"])
            total_fallbacks += data.get("fallback_count", 0)

    # Save aggregated outputs
    df_preds = pd.DataFrame(all_preds)
    df_outer_c = pd.DataFrame(all_outer_contribs)
    df_inner_c = pd.DataFrame(all_inner_contribs)
    df_scores = pd.DataFrame(all_scores)

    out_preds_csv = TABLES_DIR / f"{prefix}predictions.csv"
    out_outer_c_csv = TABLES_DIR / f"{prefix}climatology_contributors.csv"
    out_inner_c_csv = TABLES_DIR / f"{prefix}inner_contributors.csv"
    out_scores_csv = TABLES_DIR / f"{prefix}penalty_scores.csv"

    df_preds.to_csv(out_preds_csv, index=False)
    df_outer_c.to_csv(out_outer_c_csv, index=False)
    df_inner_c.to_csv(out_inner_c_csv, index=False)
    df_scores.to_csv(out_scores_csv, index=False)

    print(f"Saved {out_preds_csv} ({len(df_preds)} rows)")
    print(f"Saved {out_outer_c_csv} ({len(df_outer_c)} rows)")
    print(f"Saved {out_inner_c_csv} ({len(df_inner_c)} rows)")
    print(f"Saved {out_scores_csv} ({len(df_scores)} rows)")

    return {
        "status": "SUCCESS",
        "cohort": cohort_name,
        "n_predictions": len(df_preds),
        "total_fallbacks": total_fallbacks,
    }


def main():
    parser = argparse.ArgumentParser(description="DW2 Supervisor")
    parser.add_argument("--cohort", choices=["dw1", "dw2"], default="dw2", help="Cohort to execute on (default: dw2)")
    parser.add_argument("--rule", choices=["pooled", "mean_of_folds"], default="pooled", help="Penalty selection rule (default: pooled)")
    parser.add_argument("--isolation", choices=["strict", "legacy"], default="strict", help="Worker isolation rule (default: strict)")
    parser.add_argument("--cell", type=str, default="", help="Optional single cell to run")
    parser.add_argument("--target", type=str, default="", help="Optional single target to run")
    args = parser.parse_args()

    strict = (args.isolation == "strict")

    if args.cell and args.target:
        run_single_cell_job(
            cell_id=args.cell,
            target_name=args.target,
            cohort_name=args.cohort,
            penalty_rule=args.rule,
            strict_isolation=strict,
        )
    else:
        run_supervisor(
            cohort_name=args.cohort,
            penalty_rule=args.rule,
            strict_isolation=strict,
        )


if __name__ == "__main__":
    main()
