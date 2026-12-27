"""src/ext_xv1_supervisor.py — Supervisor for XV1 cross-run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT_DIR / "results" / "tables"
MANIFEST_FROZEN_C = ROOT_DIR / "ops" / "DW2" / "manifest_frozen_c.json"
GO_FLAG = ROOT_DIR / "ops" / "DW2" / "GO.flag"

from src.ext_xv1_models import (
    fit_and_predict_cell,
    precompute_distance_lookups,
    extract_and_cache_cohort_features_v2,
    TARGET_COLS,
    RIDGE_PENALTIES,
)


def sha256_file(path: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def verify_gate() -> bool:
    if not GO_FLAG.exists():
        raise RuntimeError(f"Gate check failed: {GO_FLAG} missing.")
    if not MANIFEST_FROZEN_C.exists():
        raise RuntimeError(f"Gate check failed: {MANIFEST_FROZEN_C} missing.")

    flag_content = GO_FLAG.read_text(encoding="utf-8").strip()
    manifest_sha = "sha256:" + sha256_file(MANIFEST_FROZEN_C)
    if flag_content != manifest_sha:
        raise RuntimeError(f"Gate check failed: GO.flag ({flag_content}) does not match manifest ({manifest_sha})")

    manifest = json.loads(MANIFEST_FROZEN_C.read_text(encoding="utf-8"))
    for rel_p, exp_hash in manifest.get("files", {}).items():
        p = ROOT_DIR / rel_p
        if not p.exists():
            raise FileNotFoundError(f"Manifest verification failed: {rel_p} missing!")
        curr_hash = sha256_file(p)
        if curr_hash != exp_hash:
            raise ValueError(f"Manifest verification failed: {rel_p} hash changed!")

    return True


def setup_cell_datasets(
    cell_id: str,
    cohort_with_feats: pd.DataFrame,
    pool_df: pd.DataFrame,
    outer_cells_df: pd.DataFrame,
    near_cohort_for_cohort: Dict[int, Set[int]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cell_meta = outer_cells_df[outer_cells_df["cell_id"] == cell_id].iloc[0]
    g = int(cell_meta["spatial_group"])
    y = int(cell_meta["year"])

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


def run_xv1(
    out_dir: pathlib.Path | str = ROOT_DIR / "ops" / "XV1",
    cohort_name: str = "dw2",
    targets: Optional[List[str]] = None,
) -> pd.DataFrame:
    verify_gate()

    out_p = pathlib.Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    if targets is None:
        targets = ["heading", "yellow_ripeness", "harvest"]

    cohort_file = TABLES_DIR / "ext_DW2_cohort.csv"
    outer_cells_file = TABLES_DIR / "ext_DW2_outer_cells.csv"
    inner_folds_file = TABLES_DIR / "ext_DW2_inner_folds.csv"
    pool_file = TABLES_DIR / "ext_DW2_background_pool.csv"
    pool_groups_file = TABLES_DIR / "ext_DW2_pool_groups.csv"
    cache_file = TABLES_DIR / "ext_DW2_feature_cache.csv"

    cohort_df = pd.read_csv(cohort_file)
    outer_cells_df = pd.read_csv(outer_cells_file)
    inner_folds_df = pd.read_csv(inner_folds_file)
    pool_df = pd.read_csv(pool_file)
    pool_groups_df = pd.read_csv(pool_groups_file)

    cohort_with_feats = extract_and_cache_cohort_features_v2(cohort_df, cache_path=cache_file)
    near_pool, near_cohort, _, _ = precompute_distance_lookups(cohort_with_feats, pool_groups_df)

    cells = sorted(outer_cells_df["cell_id"].unique())
    all_predictions = []

    for cell_id in cells:
        train_c, test_c, cell_p = setup_cell_datasets(
            cell_id=cell_id,
            cohort_with_feats=cohort_with_feats,
            pool_df=pool_df,
            outer_cells_df=outer_cells_df,
            near_cohort_for_cohort=near_cohort,
        )
        for t_name in targets:
            preds = fit_and_predict_cell(
                cell_id=cell_id,
                target_name=t_name,
                train_cohort=train_c,
                test_cohort=test_c,
                cell_pool=cell_p,
                pool_groups_df=pool_groups_df,
                inner_folds_df=inner_folds_df,
                near_pool_for_cohort=near_pool,
                near_cohort_for_cohort=near_cohort,
                rule="pooled_inner_mae",
                cohort=cohort_name,
            )
            all_predictions.extend(preds)

    preds_df = pd.DataFrame(all_predictions)
    out_csv = out_p / "ext_XV1_predictions.csv"
    preds_df.to_csv(out_csv, index=False)
    print(f"Saved {len(preds_df)} predictions to {out_csv}")
    return preds_df


def main():
    parser = argparse.ArgumentParser(description="Supervisor for XV1")
    parser.add_argument("--out", type=str, default="ops/XV1", help="Output directory")
    parser.add_argument("--target", type=str, default=None, choices=["heading", "yellow_ripeness", "harvest"])
    args = parser.parse_args()

    targets = [args.target] if args.target else None
    run_xv1(out_dir=args.out, targets=targets)


if __name__ == "__main__":
    main()
