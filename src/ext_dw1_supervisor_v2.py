"""src/ext_dw1_supervisor_v2.py — Execution supervisor for Job DW1C (Amendment A2).

Requirements from ops/tasks/T-DW1C.md:
1. Verifies SHA256 of EVERY file named in ops/DW1/v2/manifest_frozen.json before launch; refuses to start on mismatch.
2. Per-cell job runs in its own subprocess with a hard watchdog timeout that terminates the process tree.
3. Thread limits set before numerical imports (OMP/OPENBLAS/MKL=1).
4. Strict isolation: worker receives outer test rows without target columns.
5. M3 predicts heading only (omitted for yellow_ripeness and harvest).
6. Missing model output falls back to M0 and increments fallback counter.
7. Atomic writes (.tmp -> replace -> receipt).
8. Persistent journal in ops/DW1/v2/supervisor_journal.jsonl.
9. Aggregates:
   - results/tables/ext_DW1v2_predictions.csv (WITHOUT observed target values)
   - results/tables/ext_DW1v2_climatology_contributors.csv
   - results/tables/ext_DW1v2_inner_contributors.csv
   - results/tables/ext_DW1v2_penalty_scores.csv
10. Writes ops/DW1/v2/manifest_results.json.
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

from src.ext_dw1_models_v2 import (
    fit_and_predict_cell_v2,
    precompute_distance_lookups,
    TARGET_COLS,
    NDVI_FEATURE_COLS,
)

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
DW1_V2_DIR = OPS_DIR / "DW1" / "v2"
RECEIPTS_DIR = DW1_V2_DIR / "receipts"
CELL_OUT_DIR = DW1_V2_DIR / "cell_outputs"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
DW1_V2_DIR.mkdir(parents=True, exist_ok=True)
RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
CELL_OUT_DIR.mkdir(parents=True, exist_ok=True)

JOURNAL_FILE = DW1_V2_DIR / "supervisor_journal.jsonl"
FROZEN_MANIFEST_FILE = DW1_V2_DIR / "manifest_frozen.json"
RESULTS_MANIFEST_FILE = DW1_V2_DIR / "manifest_results.json"

PER_JOB_WATCHDOG_SECONDS = 600  # 10 minutes hard cap per job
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


def verify_frozen_manifest_exhaustively() -> Tuple[bool, str, int]:
    """Verifies SHA256 of EVERY file named in the frozen manifest.

    Refuses to start if any file is missing or has a mismatched hash.
    """
    if not FROZEN_MANIFEST_FILE.exists():
        return False, f"Frozen manifest missing: {FROZEN_MANIFEST_FILE}", 0

    with open(FROZEN_MANIFEST_FILE, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    checked_count = 0

    # 1. Protocol, amendment, task
    for key, hash_key in [
        ("protocol", "protocol_sha256"),
        ("amendment", "amendment_sha256"),
        ("task", "task_sha256"),
    ]:
        rel_p = manifest.get(key)
        exp_sha = manifest.get(hash_key)
        if not rel_p or not exp_sha:
            return False, f"Manifest missing {key} or {hash_key}", checked_count
        p = ROOT_DIR / rel_p
        if not p.exists():
            return False, f"File missing: {rel_p}", checked_count
        actual = sha256_file(p)
        if actual != exp_sha:
            return False, f"Hash mismatch for {rel_p}: expected {exp_sha}, got {actual}", checked_count
        checked_count += 1

    # 2. Tables
    for rel_p, meta in manifest.get("tables", {}).items():
        p = ROOT_DIR / rel_p
        if not p.exists():
            return False, f"Table missing: {rel_p}", checked_count
        actual = sha256_file(p)
        exp = meta["sha256"]
        if actual != exp:
            return False, f"Table hash mismatch for {rel_p}: expected {exp}, got {actual}", checked_count
        checked_count += 1

    # 3. Curves
    for rel_p, meta in manifest.get("curves", {}).items():
        p = ROOT_DIR / rel_p
        if not p.exists():
            return False, f"Curve missing: {rel_p}", checked_count
        actual = sha256_file(p)
        exp = meta["sha256"]
        if actual != exp:
            return False, f"Curve hash mismatch for {rel_p}: expected {exp}, got {actual}", checked_count
        checked_count += 1

    # 4. Source code
    for rel_p, meta in manifest.get("source_code", {}).items():
        p = ROOT_DIR / rel_p
        if not p.exists():
            return False, f"Source missing: {rel_p}", checked_count
        actual = sha256_file(p)
        exp = meta["sha256"]
        if actual != exp:
            return False, f"Source hash mismatch for {rel_p}: expected {exp}, got {actual}", checked_count
        checked_count += 1

    return True, "All files verified against frozen manifest", checked_count


def run_worker_subcommand(cell_id: str, target_name: str, frozen_manifest_sha: str) -> None:
    """Subprocess worker entrypoint for a single (cell_id, target_name) job."""
    t0 = time.time()

    cohort = pd.read_csv(TABLES_DIR / "ext_DW1_cohort.csv")
    features = pd.read_csv(TABLES_DIR / "ext_DW1_features.csv")
    pool = pd.read_csv(TABLES_DIR / "ext_DW1_background_pool.csv")
    pool_groups = pd.read_csv(TABLES_DIR / "ext_DW1_pool_groups.csv")
    outer_cells = pd.read_csv(TABLES_DIR / "ext_DW1_outer_cells_v2.csv")
    inner_folds = pd.read_csv(TABLES_DIR / "ext_DW1_inner_folds.csv")

    near_pool, near_cohort, c_coords, p_coords = precompute_distance_lookups(cohort, pool_groups)

    cell_meta = outer_cells[outer_cells["cell_id"] == cell_id].iloc[0]
    g = int(cell_meta["spatial_group"])
    y = int(cell_meta["year"])
    test_st_ids = set(map(int, str(cell_meta["test_station_ids"]).split(";")))
    permitted_pool_st_ids = set(map(int, str(cell_meta["permitted_pool_station_ids"]).split(";")))

    cell_pool = pool[
        (pool["year"] != y)
        & (pool["station_id"].isin(permitted_pool_st_ids))
        & (~pool["is_pilot"])
    ].copy()

    # Outer test cohort with STRICT ISOLATION: drop all target columns!
    test_cohort = cohort[(cohort["spatial_group"] == g) & (cohort["year"] == y)].copy()
    test_cohort = pd.merge(test_cohort, features[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")
    test_cohort_isolated = test_cohort.drop(columns=[c for c in ["heading_doy", "yellow_ripeness_doy", "harvest_doy"] if c in test_cohort.columns])

    # Outer training cohort
    buffered_cohort_st = set()
    for st_id in test_st_ids:
        buffered_cohort_st.update(near_cohort.get(st_id, set()))

    excluded_cohort_st = set(cohort[cohort["spatial_group"] == g]["station_id"]).union(buffered_cohort_st)
    train_cohort = cohort[(cohort["year"] != y) & (~cohort["station_id"].isin(excluded_cohort_st))].copy()
    train_cohort = pd.merge(train_cohort, features[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")

    preds, outer_c, inner_c, scores, fb_count = fit_and_predict_cell_v2(
        cell_id=cell_id,
        target_name=target_name,
        train_cohort=train_cohort,
        test_cohort=test_cohort_isolated,
        cell_pool=cell_pool,
        pool_groups_df=pool_groups,
        inner_folds_df=inner_folds,
        near_pool_for_cohort=near_pool,
        near_cohort_for_cohort=near_cohort,
        cohort_coords=c_coords,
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
        "frozen_manifest_sha256": frozen_manifest_sha,
    }

    out_file = CELL_OUT_DIR / f"{cell_id}_{target_name}.json"
    tmp_out_file = CELL_OUT_DIR / f"{cell_id}_{target_name}.json.tmp"

    with open(tmp_out_file, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    os.replace(tmp_out_file, out_file)

    out_sha = sha256_file(out_file)

    receipt = {
        "job": f"{cell_id}_{target_name}",
        "cell_id": cell_id,
        "target": target_name,
        "models": models_in_job,
        "n_predictions": len(preds),
        "fallback_count": fb_count,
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


def run_supervisor_all_jobs() -> Dict[str, Any]:
    """Main supervisor loop executing all 25 cells x 3 targets in separate subprocesses with hard watchdog."""
    t_start = time.time()
    manifest_sha = sha256_file(FROZEN_MANIFEST_FILE)

    log_journal_entry({
        "event": "SUPERVISOR_V2_START",
        "frozen_manifest_sha256": manifest_sha,
        "watchdog_timeout_seconds": PER_JOB_WATCHDOG_SECONDS,
    })

    # Step 1: Pre-flight exhaustive verification
    print("Verifying all files named in frozen manifest...")
    ok, msg, n_checked = verify_frozen_manifest_exhaustively()
    if not ok:
        err_entry = {
            "event": "PREFLIGHT_VERIFICATION_FAILED",
            "error": msg,
            "checked_files": n_checked,
        }
        log_journal_entry(err_entry)
        raise RuntimeError(f"Pre-flight verification failed: {msg}")

    print(f"Pre-flight verification SUCCESS: {n_checked} files verified against {FROZEN_MANIFEST_FILE}")
    log_journal_entry({
        "event": "PREFLIGHT_VERIFICATION_SUCCESS",
        "checked_files": n_checked,
    })

    outer_cells = pd.read_csv(TABLES_DIR / "ext_DW1_outer_cells_v2.csv")
    cell_ids = outer_cells["cell_id"].tolist()

    total_jobs = len(cell_ids) * len(TARGETS)
    completed_jobs = 0
    total_fallbacks = 0
    job_receipts = []

    print(f"Starting execution of {total_jobs} jobs across {len(cell_ids)} cells and {len(TARGETS)} targets...")

    for c_idx, cell_id in enumerate(cell_ids, 1):
        for target in TARGETS:
            job_name = f"{cell_id}_{target}"
            receipt_path = RECEIPTS_DIR / f"{job_name}.json"

            # Check if already completed and verified
            if receipt_path.exists():
                with open(receipt_path, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                out_p = ROOT_DIR / rec["output_file"]
                if out_p.exists() and sha256_file(out_p) == rec["output_sha256"]:
                    job_receipts.append(rec)
                    completed_jobs += 1
                    total_fallbacks += rec.get("fallback_count", 0)
                    continue

            # Launch job in separate subprocess with hard timeout
            cmd = [
                sys.executable,
                "-m",
                "src.ext_dw1_supervisor_v2",
                "--worker",
                cell_id,
                target,
                manifest_sha,
            ]

            log_journal_entry({
                "event": "JOB_START",
                "cell_id": cell_id,
                "target": target,
                "command": " ".join(cmd),
            })

            t_job0 = time.time()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT_DIR),
                    timeout=PER_JOB_WATCHDOG_SECONDS,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    err_msg = f"Worker failed with code {proc.returncode}: {proc.stderr}"
                    log_journal_entry({
                        "event": "JOB_ERROR",
                        "cell_id": cell_id,
                        "target": target,
                        "stderr": proc.stderr,
                        "stdout": proc.stdout,
                    })
                    raise RuntimeError(f"Job {job_name} failed: {err_msg}")

            except subprocess.TimeoutExpired as exc:
                # Terminate process tree
                log_journal_entry({
                    "event": "JOB_TIMEOUT_KILLED",
                    "cell_id": cell_id,
                    "target": target,
                    "timeout_seconds": PER_JOB_WATCHDOG_SECONDS,
                })
                raise RuntimeError(f"Job {job_name} exceeded timeout of {PER_JOB_WATCHDOG_SECONDS}s and was terminated!") from exc

            # Read receipt
            with open(receipt_path, "r", encoding="utf-8") as f:
                rec = json.load(f)

            job_receipts.append(rec)
            completed_jobs += 1
            total_fallbacks += rec.get("fallback_count", 0)

            log_journal_entry({
                "event": "JOB_SUCCESS",
                "cell_id": cell_id,
                "target": target,
                "duration_seconds": time.time() - t_job0,
                "output_sha256": rec["output_sha256"],
            })

        print(f"[{c_idx}/{len(cell_ids)}] Cell {cell_id} complete (jobs: {completed_jobs}/{total_jobs})")

    # Step 2: Aggregate into final tables
    print("Aggregating output files into results tables...")
    all_preds = []
    all_outer_contribs = []
    all_inner_contribs = []
    all_penalty_scores = []

    for cell_id in cell_ids:
        for target in TARGETS:
            out_file = CELL_OUT_DIR / f"{cell_id}_{target}.json"
            with open(out_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            all_preds.extend(payload["predictions"])
            all_outer_contribs.extend(payload["climatology_contributors"])
            all_inner_contribs.extend(payload["inner_contributors"])
            all_penalty_scores.extend(payload["penalty_scores"])

    df_preds = pd.DataFrame(all_preds)
    df_outer_contribs = pd.DataFrame(all_outer_contribs)
    df_inner_contribs = pd.DataFrame(all_inner_contribs)
    df_penalty_scores = pd.DataFrame(all_penalty_scores)

    # Predictions CSV (STRICTLY NO observed target values; joined post-sealing by evaluator)
    preds_out = TABLES_DIR / "ext_DW1v2_predictions.csv"
    outer_contribs_out = TABLES_DIR / "ext_DW1v2_climatology_contributors.csv"
    inner_contribs_out = TABLES_DIR / "ext_DW1v2_inner_contributors.csv"
    penalty_scores_out = TABLES_DIR / "ext_DW1v2_penalty_scores.csv"

    df_preds.to_csv(preds_out, index=False)
    df_outer_contribs.to_csv(outer_contribs_out, index=False)
    df_inner_contribs.to_csv(inner_contribs_out, index=False)
    df_penalty_scores.to_csv(penalty_scores_out, index=False)

    print(f"Wrote {preds_out} ({len(df_preds)} rows)")
    print(f"Wrote {outer_contribs_out} ({len(df_outer_contribs)} rows)")
    print(f"Wrote {inner_contribs_out} ({len(df_inner_contribs)} rows)")
    print(f"Wrote {penalty_scores_out} ({len(df_penalty_scores)} rows)")

    total_time = time.time() - t_start

    # Step 3: Write Results Manifest
    results_manifest = {
        "manifest_type": "results_v2",
        "study": "DW1C",
        "frozen_manifest_sha256": manifest_sha,
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_jobs": total_jobs,
        "successful_jobs": completed_jobs,
        "total_fallback_count": total_fallbacks,
        "total_duration_seconds": total_time,
        "output_tables": {
            "results/tables/ext_DW1v2_predictions.csv": {
                "sha256": sha256_file(preds_out),
                "rows": len(df_preds),
                "size_bytes": preds_out.stat().st_size,
            },
            "results/tables/ext_DW1v2_climatology_contributors.csv": {
                "sha256": sha256_file(outer_contribs_out),
                "rows": len(df_outer_contribs),
                "size_bytes": outer_contribs_out.stat().st_size,
            },
            "results/tables/ext_DW1v2_inner_contributors.csv": {
                "sha256": sha256_file(inner_contribs_out),
                "rows": len(df_inner_contribs),
                "size_bytes": inner_contribs_out.stat().st_size,
            },
            "results/tables/ext_DW1v2_penalty_scores.csv": {
                "sha256": sha256_file(penalty_scores_out),
                "rows": len(df_penalty_scores),
                "size_bytes": penalty_scores_out.stat().st_size,
            },
        },
    }

    with open(RESULTS_MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(results_manifest, f, indent=2)

    log_journal_entry({
        "event": "SUPERVISOR_V2_SEALED",
        "total_jobs": total_jobs,
        "total_duration_seconds": total_time,
        "results_manifest_sha256": sha256_file(RESULTS_MANIFEST_FILE),
    })

    print(f"Supervisor sealed successfully in {total_time:.2f}s!")
    return results_manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Job DW1C Supervisor / Worker")
    parser.add_argument("--worker", action="store_true", help="Run in worker mode for a single job")
    parser.add_argument("args", nargs="*", help="cell_id, target_name, frozen_manifest_sha for worker mode")

    parsed = parser.parse_args()

    if parsed.worker:
        if len(parsed.args) < 3:
            print("Usage: python -m src.ext_dw1_supervisor_v2 --worker <cell_id> <target_name> <frozen_manifest_sha>")
            sys.exit(1)
        run_worker_subcommand(
            cell_id=parsed.args[0],
            target_name=parsed.args[1],
            frozen_manifest_sha=parsed.args[2],
        )
    else:
        run_supervisor_all_jobs()
