"""Partition and fold builder for Job CV1 (prereg_CV1 v2).

Constructs:
1. 2,655-row outer fold table (ext_CV1_outer_folds.csv)
2. 13,275-row role table (ext_CV1_roles.csv)
3. Packed NPZ datasets for folds 0..4 (train 1,805, val 319, test 531) in canonical season_id order
4. Frozen manifest (ops/CV1/manifest_frozen.json) and worker manifests (ops/CV1/worker_manifest_f{k}.json)
"""
from __future__ import annotations

import collections
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset import SeasonRecord, cyclical_doy
from src.train import load_records

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTERNAL_CV1_DIR = ROOT_DIR / "data" / "external" / "cv1"
TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_CV1_DIR = ROOT_DIR / "ops" / "CV1"


def compute_file_sha256(filepath: str | Path) -> str:
    """Compute standard SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_all_records() -> tuple[list[SeasonRecord], dict[str, str]]:
    """Load records from the 3 original splits and verify union against cache.

    Returns:
    - records: list of 2,655 SeasonRecord objects sorted by season_id
    - original_split_by_id: dict mapping season_id -> 'train' | 'val' | 'test'
    """
    original_split_by_id: dict[str, str] = {}
    split_records: list[SeasonRecord] = []

    for split in ["train", "val", "test"]:
        recs = load_records(split)
        for r in recs:
            original_split_by_id[r.season_id] = split
            split_records.append(r)

    assert len(split_records) == 2655, f"Expected 2,655 records, got {len(split_records)}"

    # Verify against data/frh01_cache.pkl
    cache_path = ROOT_DIR / "data" / "frh01_cache.pkl"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cache: {cache_path}")
    with open(cache_path, "rb") as f:
        cached_records: list[SeasonRecord] = pickle.load(f)

    assert len(cached_records) == 2655, f"Cache length mismatch: {len(cached_records)} != 2655"
    cached_ids = {r.season_id for r in cached_records}
    split_ids = set(original_split_by_id.keys())
    assert split_ids == cached_ids, "Set of season_ids from splits does not match cache!"

    # Canonicalize by season_id (sorted unique)
    unique_records = {r.season_id: r for r in split_records}
    assert len(unique_records) == 2655, "Duplicate season_ids found!"

    # Audit uniqueness of parcel keys
    parcel_keys = [sid.rsplit("_", 1)[0] for sid in unique_records]
    assert len(set(parcel_keys)) == 2655, "Duplicate parcel keys found!"

    # Audit duplicate float32 NDVI curve hashes
    curves = [
        hashlib.sha256(np.asarray(r.ndvi_smoothed, dtype=np.float32).tobytes()).hexdigest()
        for r in unique_records.values()
    ]
    assert len(set(curves)) == 2655, "Duplicate NDVI float32 curves found!"

    canonical_records = [unique_records[sid] for sid in sorted(unique_records.keys())]
    return canonical_records, original_split_by_id


def build_outer_folds(records: list[SeasonRecord]) -> dict[str, int]:
    """Assign consecutive records round-robin to folds 0-4 carrying offset across crop boundaries.

    Returns dict mapping season_id -> outer_fold in {0..4}.
    Each fold has exactly 531 seasons, and each crop's fold counts are within one.
    """
    crop_by_id = {r.season_id: r.season_id.rsplit("_", 1)[-1] for r in records}
    sorted_crops = sorted(list(set(crop_by_id.values())))

    rng_outer = np.random.default_rng(20261024)
    permuted_by_crop: dict[str, list[str]] = {}

    for c in sorted_crops:
        ids_in_crop = sorted([sid for sid, cr in crop_by_id.items() if cr == c])
        perm = rng_outer.permutation(ids_in_crop).tolist()
        permuted_by_crop[c] = perm

    outer_fold: dict[str, int] = {}
    fold_idx = 0
    for c in sorted_crops:
        for sid in permuted_by_crop[c]:
            outer_fold[sid] = fold_idx
            fold_idx = (fold_idx + 1) % 5

    # Verification: 5 folds of 531 seasons
    fold_counts = collections.Counter(outer_fold.values())
    for f in range(5):
        assert fold_counts[f] == 531, f"Fold {f} has {fold_counts[f]} seasons != 531!"

    # Verification: each crop's fold counts within one
    for c in sorted_crops:
        c_folds = [outer_fold[sid] for sid in permuted_by_crop[c]]
        c_counts = collections.Counter(c_folds)
        vals = list(c_counts.values())
        assert max(vals) - min(vals) <= 1, f"Crop {c} fold counts differ by >1: {c_counts}"

    return outer_fold


def allocate_validation_by_largest_remainder(
    non_test_ids: list[str],
    crop_by_id: dict[str, str],
    total_val_size: int = 319,
) -> dict[str, int]:
    """Allocate total_val_size to crops by largest remainder, ties by sorted crop name."""
    total_non_test = len(non_test_ids)
    assert total_non_test == 2124

    c_counts = collections.Counter([crop_by_id[sid] for sid in non_test_ids])
    sorted_crops = sorted(c_counts.keys())

    quotas = {c: total_val_size * c_counts[c] / total_non_test for c in sorted_crops}
    integers = {c: int(np.floor(quotas[c])) for c in sorted_crops}
    remainders = {c: quotas[c] - integers[c] for c in sorted_crops}

    slots_to_give = total_val_size - sum(integers.values())
    # Sort descending remainder, resolve ties by sorted crop name
    sorted_by_rem = sorted(sorted_crops, key=lambda c: (-remainders[c], c))

    allocated = integers.copy()
    for i in range(slots_to_give):
        allocated[sorted_by_rem[i]] += 1

    assert sum(allocated.values()) == total_val_size
    return allocated


def assign_roles_for_all_folds(
    records: list[SeasonRecord],
    outer_fold: dict[str, int],
) -> dict[tuple[int, str], str]:
    """Assign roles ('train', 'val', 'outer_test') for each (outer_fold, season_id).

    Returns dict mapping (outer_fold, season_id) -> role.
    """
    crop_by_id = {r.season_id: r.season_id.rsplit("_", 1)[-1] for r in records}
    sorted_crops = sorted(list(set(crop_by_id.values())))
    roles: dict[tuple[int, str], str] = {}

    for k in range(5):
        # 1. Outer test: exactly the 531 seasons assigned to fold k
        test_ids = [r.season_id for r in records if outer_fold[r.season_id] == k]
        assert len(test_ids) == 531
        for sid in test_ids:
            roles[(k, sid)] = "outer_test"

        # 2. Non-test: exactly the 2,124 remaining seasons
        non_test_ids = [r.season_id for r in records if outer_fold[r.season_id] != k]
        assert len(non_test_ids) == 2124

        # 3. Largest remainder quota allocation for 319 validation seasons
        val_quotas = allocate_validation_by_largest_remainder(non_test_ids, crop_by_id, total_val_size=319)

        # 4. Selection within crop using default_rng(20261024 + k) from canonical IDs
        rng_val = np.random.default_rng(20261024 + k)
        val_ids_set = set()

        for c in sorted_crops:
            canonical_crop_ids = sorted([sid for sid in non_test_ids if crop_by_id[sid] == c])
            quota = val_quotas[c]
            chosen = rng_val.choice(canonical_crop_ids, size=quota, replace=False).tolist()
            for sid in chosen:
                val_ids_set.add(sid)
                roles[(k, sid)] = "val"

        assert len(val_ids_set) == 319

        # 5. Training: the remaining 1,805 seasons
        train_count = 0
        for sid in non_test_ids:
            if sid not in val_ids_set:
                roles[(k, sid)] = "train"
                train_count += 1
        assert train_count == 1805

        # Check disjointness and completeness for fold k
        k_roles = {sid: roles[(k, sid)] for sid in outer_fold}
        assert len(k_roles) == 2655
        c_k = collections.Counter(k_roles.values())
        assert c_k["train"] == 1805 and c_k["val"] == 319 and c_k["outer_test"] == 531

    assert len(roles) == 5 * 2655 == 13275
    return roles


def save_packed_npz(
    filepath: Path,
    records: list[SeasonRecord],
) -> str:
    """Save records into a standard packed NPZ file and return its SHA256."""
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Convert records into standard array shapes (N, 73, 3)
    x_list = []
    y_list = []
    mask_list = []
    doy_list = []
    ndvi_list = []
    season_ids = []

    for r in records:
        assert len(r.ndvi_smoothed) == 73
        c_doy = cyclical_doy(r.doy)
        x_rec = np.column_stack([r.ndvi_smoothed, c_doy]).astype(np.float32)
        x_list.append(x_rec)
        y_list.append(r.labels.astype(np.int64))
        mask_list.append(np.ones(73, dtype=bool))
        doy_list.append(r.doy.astype(np.int64))
        ndvi_list.append(r.ndvi_smoothed.astype(np.float32))
        season_ids.append(r.season_id)

    np.savez_compressed(
        filepath,
        x=np.stack(x_list, axis=0),
        y=np.stack(y_list, axis=0),
        mask=np.stack(mask_list, axis=0),
        doy=np.stack(doy_list, axis=0),
        ndvi=np.stack(ndvi_list, axis=0),
        season_ids=np.array(season_ids),
    )
    return compute_file_sha256(filepath)


def build_and_freeze_cv1_partition() -> tuple[Path, Path, Path]:
    """Execute complete fold partition, generate tables, build packs, and freeze manifest.

    Must be run BEFORE any fits.
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OPS_CV1_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_CV1_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and verifying all 2,655 records...")
    records, original_split_by_id = load_and_verify_all_records()
    records_by_id = {r.season_id: r for r in records}
    crop_by_id = {r.season_id: r.season_id.rsplit("_", 1)[-1] for r in records}

    print("Partitioning outer folds (5 x 531)...")
    outer_fold = build_outer_folds(records)

    print("Assigning pipeline roles (13,275 rows)...")
    roles = assign_roles_for_all_folds(records, outer_fold)

    # 1. Write results/tables/ext_CV1_outer_folds.csv (2,655 rows)
    outer_folds_rows = []
    for sid in sorted(outer_fold.keys()):
        outer_folds_rows.append({
            "season_id": sid,
            "outer_fold": outer_fold[sid],
            "crop": crop_by_id[sid],
            "original_split": original_split_by_id[sid],
        })
    df_outer_folds = pd.DataFrame(outer_folds_rows)
    outer_folds_csv = TABLES_DIR / "ext_CV1_outer_folds.csv"
    df_outer_folds.to_csv(outer_folds_csv, index=False)
    outer_folds_sha = compute_file_sha256(outer_folds_csv)
    print(f"Saved: {outer_folds_csv} ({len(df_outer_folds)} rows, sha256={outer_folds_sha})")

    # 2. Write results/tables/ext_CV1_roles.csv (13,275 rows)
    roles_rows = []
    for k in range(5):
        for sid in sorted(outer_fold.keys()):
            roles_rows.append({
                "outer_fold": k,
                "season_id": sid,
                "crop": crop_by_id[sid],
                "original_split": original_split_by_id[sid],
                "role": roles[(k, sid)],
            })
    df_roles = pd.DataFrame(roles_rows)
    roles_csv = TABLES_DIR / "ext_CV1_roles.csv"
    df_roles.to_csv(roles_csv, index=False)
    roles_sha = compute_file_sha256(roles_csv)
    print(f"Saved: {roles_csv} ({len(df_roles)} rows, sha256={roles_sha})")

    # 3. Build data packs for each fold in canonical season_id order
    data_packs_meta: dict[str, dict[str, Any]] = {}
    for k in range(5):
        # Extract and sort canonical IDs for each role
        train_sids = sorted([sid for sid in outer_fold if roles[(k, sid)] == "train"])
        val_sids = sorted([sid for sid in outer_fold if roles[(k, sid)] == "val"])
        test_sids = sorted([sid for sid in outer_fold if roles[(k, sid)] == "outer_test"])

        assert len(train_sids) == 1805
        assert len(val_sids) == 319
        assert len(test_sids) == 531

        train_recs = [records_by_id[sid] for sid in train_sids]
        val_recs = [records_by_id[sid] for sid in val_sids]
        test_recs = [records_by_id[sid] for sid in test_sids]

        p_train = EXTERNAL_CV1_DIR / f"ext_CV1_f{k}_train.npz"
        p_val = EXTERNAL_CV1_DIR / f"ext_CV1_f{k}_val.npz"
        p_test = EXTERNAL_CV1_DIR / f"ext_CV1_f{k}_test_sealed.npz"

        sha_train = save_packed_npz(p_train, train_recs)
        sha_val = save_packed_npz(p_val, val_recs)
        sha_test = save_packed_npz(p_test, test_recs)

        data_packs_meta[f"f{k}"] = {
            "train": {"path": str(p_train.relative_to(ROOT_DIR)), "sha256": sha_train, "seasons": 1805},
            "val": {"path": str(p_val.relative_to(ROOT_DIR)), "sha256": sha_val, "seasons": 319},
            "test_sealed": {"path": str(p_test.relative_to(ROOT_DIR)), "sha256": sha_test, "seasons": 531},
        }
        print(f"Fold {k} packs generated (train 1805, val 319, test 531)")

    # 4. Hash dependencies and protocol
    prereg_sha = (ROOT_DIR / "ops" / "prereg_CV1.sha").read_text(encoding="utf-8").strip().split()[0]
    task_sha = compute_file_sha256(ROOT_DIR / "ops" / "tasks" / "T-CV1.md")

    code_deps = {
        "ext_cv1_folds.py": compute_file_sha256(ROOT_DIR / "src" / "ext_cv1_folds.py"),
        "ext_cv1_train.py": compute_file_sha256(ROOT_DIR / "src" / "ext_cv1_train.py"),
        "ext_au1_train.py": compute_file_sha256(ROOT_DIR / "src" / "ext_au1_train.py"),
        "ext_au1_eval.py": compute_file_sha256(ROOT_DIR / "src" / "ext_au1_eval.py"),
        "ext_h2_metrics.py": compute_file_sha256(ROOT_DIR / "src" / "ext_h2_metrics.py"),
        "models/transformer.py": compute_file_sha256(ROOT_DIR / "src" / "models" / "transformer.py"),
    }

    # 5. Write frozen input manifest (ops/CV1/manifest_frozen.json)
    frozen_manifest = {
        "protocol": "ops/prereg_CV1.md",
        "prereg_CV1_sha256": prereg_sha,
        "task": "ops/tasks/T-CV1.md",
        "task_sha256": task_sha,
        "recipe": {
            "model": "Standard Transformer (d_model=64, nhead=4, layers=2, ffn=128, dropout=0.1)",
            "optimizer": "Adam (lr=1e-3, wd=0.0)",
            "batch_size": 32,
            "max_epochs": 150,
            "patience": 15,
            "metric": "clean validation macro-F1 (earliest maximum)",
            "augmentation": {
                "arm": "aug",
                "a_range": [0.70, 1.30],
                "b_range": [-0.05, 0.05],
                "target_channel": 0,
                "rng": "RandomState(seed * 1000 + 777)",
            },
            "seeds": [42, 123],
            "arms": ["ctrl", "aug"],
            "outer_folds": [0, 1, 2, 3, 4],
        },
        "tables": {
            "outer_folds": {"path": "results/tables/ext_CV1_outer_folds.csv", "sha256": outer_folds_sha},
            "roles": {"path": "results/tables/ext_CV1_roles.csv", "sha256": roles_sha},
        },
        "data_packs": data_packs_meta,
        "code_dependencies": code_deps,
        "original_packs_for_tie_out": {
            "train": {
                "path": "data/external/h/ext_H_train.npz",
                "sha256": compute_file_sha256(ROOT_DIR / "data" / "external" / "h" / "ext_H_train.npz"),
            },
            "val": {
                "path": "data/external/h/ext_H_val.npz",
                "sha256": compute_file_sha256(ROOT_DIR / "data" / "external" / "h" / "ext_H_val.npz"),
            },
        },
        "tie_out_reference": {
            "ctrl_42": {
                "checkpoint": "results/models/ext_AU1_ctrl_42.pt",
                "sha256": compute_file_sha256(ROOT_DIR / "results" / "models" / "ext_AU1_ctrl_42.pt"),
                "val_pred": "results/preds/ext_AU1_ctrl_42.npz",
                "val_pred_sha256": compute_file_sha256(ROOT_DIR / "results" / "preds" / "ext_AU1_ctrl_42.npz"),
                "best_epoch": 135,
                "val_macro_f1": 0.9144495320583276,
            },
            "aug_42": {
                "checkpoint": "results/models/ext_AU1_aug_42.pt",
                "sha256": compute_file_sha256(ROOT_DIR / "results" / "models" / "ext_AU1_aug_42.pt"),
                "val_pred": "results/preds/ext_AU1_aug_42.npz",
                "val_pred_sha256": compute_file_sha256(ROOT_DIR / "results" / "preds" / "ext_AU1_aug_42.npz"),
                "best_epoch": 96,
                "val_macro_f1": 0.9202474399756864,
            },
        },
    }

    frozen_manifest_path = OPS_CV1_DIR / "manifest_frozen.json"
    frozen_manifest_path.write_text(json.dumps(frozen_manifest, indent=2), encoding="utf-8")
    frozen_manifest_sha = compute_file_sha256(frozen_manifest_path)
    print(f"Frozen input manifest written to: {frozen_manifest_path} (sha256={frozen_manifest_sha})")

    # 6. Write worker manifests for tie-out and for each fold (strictly NO test pack)
    # Tie-out worker manifest
    tie_out_worker_manifest = {
        "manifest_frozen_sha256": frozen_manifest_sha,
        "is_tie_out": True,
        "data_packs": {
            "train": frozen_manifest["original_packs_for_tie_out"]["train"],
            "val": frozen_manifest["original_packs_for_tie_out"]["val"],
        },
    }
    (OPS_CV1_DIR / "worker_manifest_tie_out.json").write_text(
        json.dumps(tie_out_worker_manifest, indent=2), encoding="utf-8"
    )

    for k in range(5):
        w_manifest = {
            "manifest_frozen_sha256": frozen_manifest_sha,
            "outer_fold": k,
            "data_packs": {
                "train": data_packs_meta[f"f{k}"]["train"],
                "val": data_packs_meta[f"f{k}"]["val"],
            },
        }
        (OPS_CV1_DIR / f"worker_manifest_f{k}.json").write_text(
            json.dumps(w_manifest, indent=2), encoding="utf-8"
        )
    print("Worker manifests generated for tie-out and folds 0..4 (test packs strictly excluded)")

    return outer_folds_csv, roles_csv, frozen_manifest_path


if __name__ == "__main__":
    build_and_freeze_cv1_partition()
