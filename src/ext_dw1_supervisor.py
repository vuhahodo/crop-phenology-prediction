"""src/ext_dw1_supervisor.py — Execution supervisor for Job DW1B (Stage 2).

Features:
- Thread limits set before numerical library imports (OMP/OPENBLAS/MKL=1)
- Package deadline enforcement (150 minutes wall-clock cap)
- Per-cell job watchdog (10 minutes = 600s timeout per cell-target job)
- Persistent journal (ops/DW1/supervisor_journal.jsonl)
- Atomic writes: temporary file -> replace -> atomic receipt
- Resumability with exact manifest-hash, model-set, and output-hash verification
- Failures recorded, never replaced
- Aggregates results/tables/ext_DW1_predictions.csv and results/tables/ext_DW1_climatology_contributors.csv

Bound by ops/prereg_DW1.md and ops/tasks/T-DW1B.md.
"""
from __future__ import annotations

import os
import sys

# 1. Set thread limits strictly before numerical imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import concurrent.futures
import datetime
import hashlib
import json
import pathlib
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ext_dw1_models import fit_and_predict_cell, TARGET_COLS

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
DW1_DIR = OPS_DIR / "DW1"
RECEIPTS_DIR = DW1_DIR / "receipts"
CELL_OUT_DIR = DW1_DIR / "cell_outputs"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
DW1_DIR.mkdir(parents=True, exist_ok=True)
RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
CELL_OUT_DIR.mkdir(parents=True, exist_ok=True)

JOURNAL_FILE = DW1_DIR / "supervisor_journal.jsonl"
FROZEN_MANIFEST_FILE = DW1_DIR / "manifest_frozen.json"
RESULTS_MANIFEST_FILE = DW1_DIR / "manifest_results.json"

PER_JOB_WATCHDOG_SECONDS = 600  # 10 minutes
PACKAGE_DEADLINE_MINUTES = 150  # 150 minutes cap
MODELS_SET = ["M0", "M1", "M2", "M3", "M4"]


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


def run_single_job_worker(
    cell_id: str,
    target_name: str,
    frozen_manifest_sha: str,
) -> Dict[str, Any]:
    """Executes fitting and prediction for a single (cell_id, target_name) job."""
    t0 = time.time()

    # Load frozen inputs
    cohort = pd.read_csv(TABLES_DIR / "ext_DW1_cohort.csv")
    features = pd.read_csv(TABLES_DIR / "ext_DW1_features.csv")
    pool = pd.read_csv(TABLES_DIR / "ext_DW1_background_pool.csv")
    pool_groups = pd.read_csv(TABLES_DIR / "ext_DW1_pool_groups.csv")
    outer_cells_v2 = pd.read_csv(TABLES_DIR / "ext_DW1_outer_cells_v2.csv")
    inner_folds = pd.read_csv(TABLES_DIR / "ext_DW1_inner_folds.csv")

    preds, contribs = fit_and_predict_cell(
        cell_id=cell_id,
        target_name=target_name,
        cohort_df=cohort,
        features_df=features,
        pool_df=pool,
        pool_groups_df=pool_groups,
        outer_cells_v2_df=outer_cells_v2,
        inner_folds_df=inner_folds,
    )

    t_elapsed = time.time() - t0

    # Atomic write of predictions and contributors
    out_payload = {
        "cell_id": cell_id,
        "target": target_name,
        "models": MODELS_SET,
        "predictions": preds,
        "contributors": contribs,
        "duration_seconds": t_elapsed,
        "frozen_manifest_sha256": frozen_manifest_sha,
    }

    out_file = CELL_OUT_DIR / f"{cell_id}_{target_name}.json"
    tmp_out_file = CELL_OUT_DIR / f"{cell_id}_{target_name}.json.tmp"

    with open(tmp_out_file, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    os.replace(tmp_out_file, out_file)

    out_sha = sha256_file(out_file)

    # Atomic receipt
    receipt = {
        "job": f"{cell_id}_{target_name}",
        "cell_id": cell_id,
        "target": target_name,
        "models": MODELS_SET,
        "n_predictions": len(preds),
        "duration_seconds": t_elapsed,
        "output_file": str(out_file.relative_to(ROOT_DIR)).replace("\\", "/"),
        "output_sha256": out_sha,
        "frozen_manifest_sha256": frozen_manifest_sha,
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "SUCCESS",
    }
    receipt_file = RECEIPTS_DIR / f"{cell_id}_{target_name}.json"
    tmp_receipt = RECEIPTS_DIR / f"{cell_id}_{target_name}.json.tmp"

    with open(tmp_receipt, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    os.replace(tmp_receipt, receipt_file)

    return receipt


def is_job_completed_and_valid(
    cell_id: str,
    target_name: str,
    frozen_manifest_sha: str,
) -> bool:
    """Verifies whether an existing job can be resumed based on exact match of

    cell, target, model set, manifest hash, and output file hash.
    """
    receipt_file = RECEIPTS_DIR / f"{cell_id}_{target_name}.json"
    out_file = CELL_OUT_DIR / f"{cell_id}_{target_name}.json"

    if not receipt_file.exists() or not out_file.exists():
        return False

    try:
        with open(receipt_file, "r", encoding="utf-8") as f:
            rdata = json.load(f)

        if rdata.get("status") != "SUCCESS":
            return False
        if rdata.get("cell_id") != cell_id:
            return False
        if rdata.get("target") != target_name:
            return False
        if rdata.get("models") != MODELS_SET:
            return False
        if rdata.get("frozen_manifest_sha256") != frozen_manifest_sha:
            return False

        # Verify output file hash matches receipt
        actual_sha = sha256_file(out_file)
        if actual_sha != rdata.get("output_sha256"):
            return False

        return True
    except Exception:
        return False


def run_supervisor() -> Dict[str, Any]:
    """Main supervisor execution routine managing all 25 cells x 3 targets."""
    start_time = time.time()
    package_deadline_seconds = PACKAGE_DEADLINE_MINUTES * 60

    print("================================================================================")
    print("Starting DW1B Supervisor (Stage 2: Model Training & Outer Evaluation)")
    print(f"Package Deadline: {PACKAGE_DEADLINE_MINUTES} minutes ({package_deadline_seconds}s)")
    print(f"Per-Cell Watchdog: {PER_JOB_WATCHDOG_SECONDS} seconds")
    print("================================================================================")

    if not FROZEN_MANIFEST_FILE.exists():
        raise FileNotFoundError(f"Frozen input manifest missing at {FROZEN_MANIFEST_FILE}! Run freeze first.")

    manifest_sha = sha256_file(FROZEN_MANIFEST_FILE)
    print(f"Verified Frozen Manifest SHA256: {manifest_sha}")

    cells_v2 = pd.read_csv(TABLES_DIR / "ext_DW1_outer_cells_v2.csv")
    cell_ids = sorted(cells_v2["cell_id"].unique())
    targets = ["heading", "yellow_ripeness", "harvest"]

    total_jobs = len(cell_ids) * len(targets)
    completed_jobs = 0
    resumed_jobs = 0
    failed_jobs = 0

    log_journal_entry({
        "event": "SUPERVISOR_START",
        "frozen_manifest_sha256": manifest_sha,
        "total_jobs": total_jobs,
        "cells_count": len(cell_ids),
        "targets": targets,
    })

    job_receipts = []

    for cell_id in cell_ids:
        for target_name in targets:
            job_key = f"{cell_id}_{target_name}"

            # Check deadline
            elapsed = time.time() - start_time
            if elapsed >= package_deadline_seconds:
                log_journal_entry({
                    "event": "PACKAGE_DEADLINE_EXCEEDED",
                    "job": job_key,
                    "elapsed_seconds": elapsed,
                })
                raise TimeoutError(f"Package deadline of {PACKAGE_DEADLINE_MINUTES} minutes exceeded at {job_key}!")

            # Check resume
            if is_job_completed_and_valid(cell_id, target_name, manifest_sha):
                with open(RECEIPTS_DIR / f"{job_key}.json", "r", encoding="utf-8") as f:
                    rec = json.load(f)
                job_receipts.append(rec)
                resumed_jobs += 1
                completed_jobs += 1
                print(f"[{completed_jobs}/{total_jobs}] Resumed {job_key} (valid receipt & output sha match)")
                continue

            print(f"[{completed_jobs + 1}/{total_jobs}] Running {job_key}...")
            log_journal_entry({
                "event": "JOB_START",
                "cell_id": cell_id,
                "target": target_name,
            })

            # Run with watchdog (10 minutes)
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        run_single_job_worker,
                        cell_id=cell_id,
                        target_name=target_name,
                        frozen_manifest_sha=manifest_sha,
                    )
                    rec = future.result(timeout=PER_JOB_WATCHDOG_SECONDS)

                job_receipts.append(rec)
                completed_jobs += 1
                log_journal_entry({
                    "event": "JOB_SUCCESS",
                    "cell_id": cell_id,
                    "target": target_name,
                    "duration_seconds": rec["duration_seconds"],
                    "output_sha256": rec["output_sha256"],
                })
                print(f"  -> SUCCESS in {rec['duration_seconds']:.2f}s")
            except concurrent.futures.TimeoutError:
                failed_jobs += 1
                log_journal_entry({
                    "event": "JOB_TIMEOUT",
                    "cell_id": cell_id,
                    "target": target_name,
                    "timeout_seconds": PER_JOB_WATCHDOG_SECONDS,
                })
                print(f"  -> TIMEOUT: Exceeded {PER_JOB_WATCHDOG_SECONDS}s watchdog! Failed and recorded.")
                raise TimeoutError(f"Job {job_key} timed out after {PER_JOB_WATCHDOG_SECONDS}s!")
            except Exception as exc:
                failed_jobs += 1
                log_journal_entry({
                    "event": "JOB_ERROR",
                    "cell_id": cell_id,
                    "target": target_name,
                    "error": str(exc),
                })
                print(f"  -> ERROR in {job_key}: {exc}")
                raise exc

    total_time = time.time() - start_time
    print(f"\nAll {total_jobs} jobs processed ({completed_jobs} completed, {resumed_jobs} resumed, {failed_jobs} failed) in {total_time:.2f}s")

    # Aggregate Predictions and Contributors Table Atomically
    print("\n--- Aggregating Master Predictions and Contributors Tables ---")
    all_preds_rows = []
    all_contrib_rows = []

    for cell_id in cell_ids:
        for target_name in targets:
            out_file = CELL_OUT_DIR / f"{cell_id}_{target_name}.json"
            with open(out_file, "r", encoding="utf-8") as f:
                cdata = json.load(f)
            all_preds_rows.extend(cdata["predictions"])
            all_contrib_rows.extend(cdata["contributors"])

    df_preds = pd.DataFrame(all_preds_rows)
    f_preds = TABLES_DIR / "ext_DW1_predictions.csv"
    f_preds_tmp = TABLES_DIR / "ext_DW1_predictions.csv.tmp"
    df_preds.to_csv(f_preds_tmp, index=False)
    os.replace(f_preds_tmp, f_preds)
    preds_sha = sha256_file(f_preds)
    print(f"Saved {f_preds} ({len(df_preds)} rows, SHA256: {preds_sha})")

    df_contribs = pd.DataFrame(all_contrib_rows)
    f_contribs = TABLES_DIR / "ext_DW1_climatology_contributors.csv"
    f_contribs_tmp = TABLES_DIR / "ext_DW1_climatology_contributors.csv.tmp"
    df_contribs.to_csv(f_contribs_tmp, index=False)
    os.replace(f_contribs_tmp, f_contribs)
    contribs_sha = sha256_file(f_contribs)
    print(f"Saved {f_contribs} ({len(df_contribs)} rows, SHA256: {contribs_sha})")

    # Generate results manifest
    results_manifest = {
        "manifest_type": "study_results",
        "study": "DW1",
        "frozen_manifest_sha256": manifest_sha,
        "total_jobs": total_jobs,
        "completed_jobs": completed_jobs,
        "resumed_jobs": resumed_jobs,
        "failed_jobs": failed_jobs,
        "total_supervisor_seconds": total_time,
        "artifacts": {
            "results/tables/ext_DW1_predictions.csv": {
                "sha256": preds_sha,
                "rows": len(df_preds),
            },
            "results/tables/ext_DW1_climatology_contributors.csv": {
                "sha256": contribs_sha,
                "rows": len(df_contribs),
            },
        },
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "ALL_CELLS_SEALED",
    }
    with open(RESULTS_MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(results_manifest, f, indent=2)

    log_journal_entry({
        "event": "SUPERVISOR_SEALED",
        "total_supervisor_seconds": total_time,
        "predictions_sha256": preds_sha,
        "contributors_sha256": contribs_sha,
    })

    return results_manifest


if __name__ == "__main__":
    res = run_supervisor()
    print("Supervisor execution complete:", res["status"])
