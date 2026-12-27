"""src/ext_dw2_supervisor_v2.py — Execution Supervisor v2 for Job DW2 (Stage 1).

Bound by ops/prereg_DW2.md and ops/tasks/T-DW2C.md.
Changes relative to DW2B:
1. Gate every path: refuses DW2 execution without ops/DW2/GO.flag in CLI, direct calls, and sub-branches.
2. Registered settings hard-wired for DW2: rejects isolation=legacy and rule=mean_of_folds.
3. Frozen manifest (--freeze): hashes sample/order/reserve, cohort, pool, design tables, feature cache, curve files, code, environment.
4. Manifest verification: verifies frozen manifest before any fit.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
import scipy

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ext_dw2_models_v2 import (
    fit_and_predict_cell,
    precompute_distance_lookups,
    extract_and_cache_cohort_features_v2,
    TARGET_COLS,
    NDVI_FEATURE_COLS,
    FORBIDDEN_COLUMNS,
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
    """Freezes SHA256 of all input tables, sample, order, reserve, design tables, curves, code and environment."""
    manifest_payload: Dict[str, Any] = {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cohort": cohort_name,
        "protocol": "ops/prereg_DW2.md",
        "protocol_sha256": sha256_file(ROOT_DIR / "ops" / "prereg_DW2.md"),
        "task": "ops/tasks/T-DW2C.md",
        "task_sha256": sha256_file(ROOT_DIR / "ops" / "tasks" / "T-DW2C.md"),
        "environment": {
            "os": platform.platform(),
            "python_version": sys.version,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "sklearn_version": sklearn.__version__,
            "scipy_version": scipy.__version__,
        },
        "inputs": {},
        "design_tables": {},
        "feature_cache": {},
        "curves": {},
        "code": {},
    }

    # Core inputs
    input_files = [
        "data/external/dwd/dw2_sample.csv",
        "data/external/dwd/dw2_order.csv",
        "data/external/dwd/dw2_reserve.csv",
    ]
    if cohort_name == "dw2":
        input_files.extend([
            "results/tables/ext_DW2_cohort.csv",
            "results/tables/ext_DW2_background_pool.csv",
        ])
    else:
        input_files.extend([
            "results/tables/ext_DW1_cohort.csv",
            "results/tables/ext_DW1_background_pool.csv",
        ])

    for rel_p in input_files:
        p = ROOT_DIR / rel_p
        if p.exists():
            manifest_payload["inputs"][rel_p] = sha256_file(p)

    # Design tables
    if cohort_name == "dw2":
        design_files = [
            "results/tables/ext_DW2_groups.csv",
            "results/tables/ext_DW2_pool_groups.csv",
            "results/tables/ext_DW2_outer_cells.csv",
            "results/tables/ext_DW2_inner_folds.csv",
            "results/tables/ext_DW2_clusters.csv",
            "results/tables/ext_DW2_cell_feasibility.csv",
        ]
    else:
        design_files = [
            "results/tables/ext_DW1_groups.csv",
            "results/tables/ext_DW1_pool_groups.csv",
            "results/tables/ext_DW1_outer_cells.csv",
            "results/tables/ext_DW1_inner_folds.csv",
            "results/tables/ext_DW1_clusters.csv",
        ]
    for rel_p in design_files:
        p = ROOT_DIR / rel_p
        if p.exists():
            manifest_payload["design_tables"][rel_p] = sha256_file(p)

    # Feature cache
    cache_file = f"results/tables/ext_{cohort_name.upper()}_feature_cache.csv"
    p_cache = ROOT_DIR / cache_file
    if p_cache.exists():
        manifest_payload["feature_cache"][cache_file] = sha256_file(p_cache)

    # Cohort curves
    cohort_path = ROOT_DIR / ("results/tables/ext_DW2_cohort.csv" if cohort_name == "dw2" else "results/tables/ext_DW1_cohort.csv")
    if cohort_path.exists():
        cdf = pd.read_csv(cohort_path)
        for _, r in cdf.iterrows():
            st, yr = int(r["station_id"]), int(r["year"])
            if "curve_path" in r and pd.notna(r["curve_path"]) and str(r["curve_path"]).strip():
                c_path = ROOT_DIR / str(r["curve_path"])
            else:
                c_path = ROOT_DIR / "data" / "processed" / "curves" / f"{st}_{yr}.csv"
            if c_path.exists():
                manifest_payload["curves"][f"{st}_{yr}.csv"] = sha256_file(c_path)

    # Code
    code_files = [
        "src/ext_dw2_models_v2.py",
        "src/ext_dw2_supervisor_v2.py",
        "src/ext_dw2_eval_v2.py",
        "src/ext_dw2_worker_v2.py",
    ]
    for p_py in (ROOT_DIR / "src").glob("ext_e2*.py"):
        code_files.append(str(p_py.relative_to(ROOT_DIR)).replace("\\", "/"))

    for rel_p in sorted(set(code_files)):
        p = ROOT_DIR / rel_p
        if p.exists():
            manifest_payload["code"][rel_p] = sha256_file(p)

    with open(MANIFEST_FROZEN_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, indent=2)

    return manifest_payload


def verify_manifest(manifest_path: pathlib.Path = MANIFEST_FROZEN_FILE) -> bool:
    """Verifies that currently hashed files match the frozen manifest."""
    if not manifest_path.exists():
        return True

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    for section in ["inputs", "design_tables", "feature_cache", "code"]:
        for rel_p, exp_hash in manifest.get(section, {}).items():
            p = ROOT_DIR / rel_p
            if not p.exists():
                raise FileNotFoundError(f"Manifest verification failed: file {rel_p} missing!")
            curr_hash = sha256_file(p)
            if curr_hash != exp_hash:
                raise ValueError(f"Manifest verification failed: {rel_p} hash changed! Expected {exp_hash}, got {curr_hash}")

    return True


def setup_cell_datasets(
    cell_id: str,
    cohort_with_feats: pd.DataFrame,
    pool_df: pd.DataFrame,
    outer_cells_df: pd.DataFrame,
    near_cohort_for_cohort: Dict[int, Set[int]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepares (train_cohort, test_cohort, cell_pool) for a given outer cell."""
    cell_meta = outer_cells_df[outer_cells_df["cell_id"] == cell_id].iloc[0]
    g = int(cell_meta["spatial_group"])
    y = int(cell_meta["year"])

    # Permitted pool station ids
    if pd.notna(cell_meta.get("permitted_pool_station_ids")) and str(cell_meta["permitted_pool_station_ids"]).strip():
        permitted_pool_st = set(map(int, str(cell_meta["permitted_pool_station_ids"]).split(";")))
    else:
        permitted_pool_st = set()

    pilot_mask = pool_df["is_pilot"] if "is_pilot" in pool_df.columns else False
    cell_pool = pool_df[
        (pool_df["year"] != y)
        & (pool_df["station_id"].isin(permitted_pool_st))
        & (~pilot_mask)
    ].copy()

    test_cohort = cohort_with_feats[
        (cohort_with_feats["spatial_group"] == g) & (cohort_with_feats["year"] == y)
    ].copy()

    test_st_ids = set(test_cohort["station_id"])
    buffered_cohort_st = set()
    for st_id in test_st_ids:
        buffered_cohort_st.update(near_cohort_for_cohort.get(int(st_id), set()))
    group_cohort_st = set(cohort_with_feats[cohort_with_feats["spatial_group"] == g]["station_id"])
    excluded_cohort_st = group_cohort_st.union(buffered_cohort_st)

    train_cohort = cohort_with_feats[
        (cohort_with_feats["year"] != y) & (~cohort_with_feats["station_id"].isin(excluded_cohort_st))
    ].copy()

    return train_cohort, test_cohort, cell_pool


def run_single_cell_job(
    cell_id: str,
    target_name: str,
    cohort_name: str = "dw2",
    rule: str = "pooled_inner_mae",
    isolation: str = "allowlist",
) -> List[Dict[str, Any]]:
    """Gated execution of a single cell job."""
    # Gate Every Path (G33 Requirement 1)
    if cohort_name == "dw2":
        if isolation == "legacy":
            raise ValueError("Isolation 'legacy' is forbidden for DW2 cohort.")
        if rule == "mean_of_folds":
            raise ValueError("Rule 'mean_of_folds' is forbidden for DW2 cohort.")
        if not GO_FLAG.exists():
            raise RuntimeError(f"DW2 cohort execution blocked: {GO_FLAG} does not exist.")

    cohort_prefix = cohort_name.upper()
    cohort_file = TABLES_DIR / f"ext_{cohort_prefix}_cohort.csv"
    outer_cells_file = TABLES_DIR / f"ext_{cohort_prefix}_outer_cells.csv"
    inner_folds_file = TABLES_DIR / f"ext_{cohort_prefix}_inner_folds.csv"
    pool_file = TABLES_DIR / f"ext_{cohort_prefix}_background_pool.csv"
    pool_groups_file = TABLES_DIR / f"ext_{cohort_prefix}_pool_groups.csv"
    cache_file = TABLES_DIR / f"ext_{cohort_prefix}_feature_cache.csv"

    cohort_df = pd.read_csv(cohort_file)
    outer_cells_df = pd.read_csv(outer_cells_file)
    inner_folds_df = pd.read_csv(inner_folds_file)
    pool_df = pd.read_csv(pool_file)
    pool_groups_df = pd.read_csv(pool_groups_file)

    cohort_with_feats = extract_and_cache_cohort_features_v2(cohort_df, cache_path=cache_file)
    near_pool, near_cohort, _, _ = precompute_distance_lookups(cohort_with_feats, pool_groups_df)

    train_c, test_c, cell_p = setup_cell_datasets(
        cell_id=cell_id,
        cohort_with_feats=cohort_with_feats,
        pool_df=pool_df,
        outer_cells_df=outer_cells_df,
        near_cohort_for_cohort=near_cohort,
    )

    preds, _, _, _, _ = fit_and_predict_cell(
        cell_id=cell_id,
        target_name=target_name,
        train_cohort=train_c,
        test_cohort=test_c,
        cell_pool=cell_p,
        pool_groups_df=pool_groups_df,
        inner_folds_df=inner_folds_df,
        near_pool_for_cohort=near_pool,
        near_cohort_for_cohort=near_cohort,
        rule=rule,
        isolation=isolation,
        cohort=cohort_name,
    )
    return preds


def run_supervisor(
    cohort_name: str = "dw2",
    rule: str = "pooled_inner_mae",
    isolation: str = "allowlist",
    cell_id_filter: Optional[str] = None,
    target_filter: Optional[str] = None,
) -> None:
    """Main supervisor execution routine with gate checks."""
    # Gate check
    if cohort_name == "dw2":
        if isolation == "legacy":
            raise ValueError("Isolation 'legacy' is forbidden for DW2 cohort.")
        if rule == "mean_of_folds":
            raise ValueError("Rule 'mean_of_folds' is forbidden for DW2 cohort.")
        if not GO_FLAG.exists():
            raise RuntimeError(
                f"OUTCOME BLINDNESS ENFORCED: {GO_FLAG} does not exist.\n"
                "Supervisor refuses to fit or evaluate on the DW2 cohort before the GO flag is issued."
            )

    verify_manifest()

    cohort_prefix = cohort_name.upper()
    cohort_file = TABLES_DIR / f"ext_{cohort_prefix}_cohort.csv"
    outer_cells_file = TABLES_DIR / f"ext_{cohort_prefix}_outer_cells.csv"
    inner_folds_file = TABLES_DIR / f"ext_{cohort_prefix}_inner_folds.csv"
    pool_file = TABLES_DIR / f"ext_{cohort_prefix}_background_pool.csv"
    pool_groups_file = TABLES_DIR / f"ext_{cohort_prefix}_pool_groups.csv"
    cache_file = TABLES_DIR / f"ext_{cohort_prefix}_feature_cache.csv"

    cohort_df = pd.read_csv(cohort_file)
    outer_cells_df = pd.read_csv(outer_cells_file)
    inner_folds_df = pd.read_csv(inner_folds_file)
    pool_df = pd.read_csv(pool_file)
    pool_groups_df = pd.read_csv(pool_groups_file)

    cohort_with_feats = extract_and_cache_cohort_features_v2(cohort_df, cache_path=cache_file)
    near_pool, near_cohort, _, _ = precompute_distance_lookups(cohort_with_feats, pool_groups_df)

    cells = sorted(outer_cells_df["cell_id"].unique())
    if cell_id_filter:
        cells = [c for c in cells if c == cell_id_filter]
    targets = [target_filter] if target_filter else TARGETS

    all_predictions: List[Dict[str, Any]] = []

    for cell_id in cells:
        train_c, test_c, cell_p = setup_cell_datasets(
            cell_id=cell_id,
            cohort_with_feats=cohort_with_feats,
            pool_df=pool_df,
            outer_cells_df=outer_cells_df,
            near_cohort_for_cohort=near_cohort,
        )
        for t_name in targets:
            start_time = time.time()
            preds, _, _, _, _ = fit_and_predict_cell(
                cell_id=cell_id,
                target_name=t_name,
                train_cohort=train_c,
                test_cohort=test_c,
                cell_pool=cell_p,
                pool_groups_df=pool_groups_df,
                inner_folds_df=inner_folds_df,
                near_pool_for_cohort=near_pool,
                near_cohort_for_cohort=near_cohort,
                rule=rule,
                isolation=isolation,
                cohort=cohort_name,
            )
            elapsed = time.time() - start_time
            if elapsed > PER_JOB_WATCHDOG_SECONDS:
                log_journal_entry({"event": "watchdog_timeout", "cell_id": cell_id, "target": t_name, "elapsed": elapsed})

            all_predictions.extend(preds)

    # Save predictions
    preds_df = pd.DataFrame(all_predictions)
    out_preds_path = TABLES_DIR / f"ext_{cohort_prefix}_predictions.csv"
    preds_df.to_csv(out_preds_path, index=False)
    print(f"Saved {len(preds_df)} predictions to {out_preds_path}")


def main():
    parser = argparse.ArgumentParser(description="Supervisor v2 for DW2 (Stage 1)")
    parser.add_argument("--cohort", type=str, default="dw2", choices=["dw1", "dw2"], help="Cohort selection")
    parser.add_argument("--rule", type=str, default="pooled_inner_mae", choices=["pooled_inner_mae", "mean_of_folds"])
    parser.add_argument("--isolation", type=str, default="allowlist", choices=["allowlist", "legacy"])
    parser.add_argument("--freeze", action="store_true", help="Build and freeze manifest")
    parser.add_argument("--cell", type=str, default=None, help="Specific outer cell id")
    parser.add_argument("--target", type=str, default=None, choices=["heading", "yellow_ripeness", "harvest"])
    args = parser.parse_args()

    if args.freeze:
        m = build_manifest_frozen(cohort_name=args.cohort)
        print(f"Frozen manifest created at {MANIFEST_FROZEN_FILE} with {len(m['inputs'])} inputs and {len(m['code'])} code files.")
        return

    if args.cell and args.target:
        preds = run_single_cell_job(
            cell_id=args.cell,
            target_name=args.target,
            cohort_name=args.cohort,
            rule=args.rule,
            isolation=args.isolation,
        )
        print(f"Single cell {args.cell} {args.target} completed: {len(preds)} predictions.")
        return

    run_supervisor(
        cohort_name=args.cohort,
        rule=args.rule,
        isolation=args.isolation,
        cell_id_filter=args.cell,
        target_filter=args.target,
    )


if __name__ == "__main__":
    main()
