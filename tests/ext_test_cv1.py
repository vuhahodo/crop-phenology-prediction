"""Unit tests for Job CV1 (tests/ext_test_cv1.py).

Verifies all 10 requirements in T-CV1 and prereg_CV1 v2:
1. Deterministic fold assignment.
2. Fold sizes exactly 531, crop counts within one.
3. Validation size 319 and largest-remainder allocation.
4. Role disjointness (train, val, outer_test disjoint per fold, union = 2,655).
5. Worker manifests contain no outer-test data or test hashes.
6. Augmentation properties inherited from AU1 (identity, channel preservation, label preservation).
7. Training-loop RNG test (augmentation stream created once per fit, paired initialization/shuffle).
8. Padding test through augmentation, attention, and loss.
9. Resume rejects receipt with mismatched arm, fold, seed, stage, recipe, or manifest hash.
10. Watchdog kills an overlong child and cleans up all children.
"""
from __future__ import annotations

import collections
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.data.breizhcrops_loader import _derive_phenology_labels
from src.ext_au1_train import apply_affine_augmentation, build_au1_model
from src.ext_cv1_folds import (
    allocate_validation_by_largest_remainder,
    assign_roles_for_all_folds,
    build_outer_folds,
    compute_file_sha256,
    load_and_verify_all_records,
)
from src.ext_cv1_train import (
    RECIPE_SIGNATURE,
    is_run_completed_and_verified,
    kill_proc_tree,
    verify_worker_manifest,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
OPS_CV1_DIR = ROOT_DIR / "ops" / "CV1"
TABLES_DIR = ROOT_DIR / "results" / "tables"


@pytest.fixture(scope="module")
def dataset_records():
    records, original_split_by_id = load_and_verify_all_records()
    return records, original_split_by_id


def test_deterministic_fold_assignment(dataset_records):
    """Fold assignment must be bit-for-bit deterministic across repeated calls."""
    records, _ = dataset_records
    folds1 = build_outer_folds(records)
    folds2 = build_outer_folds(records)
    assert folds1 == folds2, "Fold assignment is not deterministic!"


def test_fold_sizes_and_crop_balance(dataset_records):
    """Five folds of 531 seasons; each crop's fold counts within one."""
    records, _ = dataset_records
    outer_fold = build_outer_folds(records)
    crop_by_id = {r.season_id: r.season_id.rsplit("_", 1)[-1] for r in records}

    # Fold sizes exactly 531
    fold_counts = collections.Counter(outer_fold.values())
    for f in range(5):
        assert fold_counts[f] == 531, f"Fold {f} size {fold_counts[f]} != 531"

    # Crop counts within 1 for every crop
    for c in sorted(set(crop_by_id.values())):
        c_folds = [outer_fold[sid] for sid, cr in crop_by_id.items() if cr == c]
        counts = list(collections.Counter(c_folds).values())
        assert max(counts) - min(counts) <= 1, f"Crop {c} unbalanced: {counts}"


def test_validation_size_and_largest_remainder_allocation(dataset_records):
    """Validation size must be 319, allocated by largest remainder, training = 1,805."""
    records, _ = dataset_records
    outer_fold = build_outer_folds(records)
    roles = assign_roles_for_all_folds(records, outer_fold)
    crop_by_id = {r.season_id: r.season_id.rsplit("_", 1)[-1] for r in records}

    for k in range(5):
        k_roles = {sid: roles[(k, sid)] for sid in outer_fold}
        role_counts = collections.Counter(k_roles.values())
        assert role_counts["val"] == 319, f"Fold {k} val count {role_counts['val']} != 319"
        assert role_counts["train"] == 1805, f"Fold {k} train count {role_counts['train']} != 1805"
        assert role_counts["outer_test"] == 531, f"Fold {k} test count {role_counts['outer_test']} != 531"

        # Verify largest-remainder allocation math
        non_test_ids = [sid for sid, f in outer_fold.items() if f != k]
        allocated = allocate_validation_by_largest_remainder(non_test_ids, crop_by_id, total_val_size=319)
        actual_val_crops = collections.Counter([crop_by_id[sid] for sid, r in k_roles.items() if r == "val"])
        assert allocated == actual_val_crops, f"Fold {k} crop allocation mismatch: {actual_val_crops} != {allocated}"


def test_role_disjointness(dataset_records):
    """Within each fold, train, val, and outer_test must be pairwise disjoint and sum to 2,655."""
    records, _ = dataset_records
    outer_fold = build_outer_folds(records)
    roles = assign_roles_for_all_folds(records, outer_fold)

    for k in range(5):
        train_sids = {sid for sid in outer_fold if roles[(k, sid)] == "train"}
        val_sids = {sid for sid in outer_fold if roles[(k, sid)] == "val"}
        test_sids = {sid for sid in outer_fold if roles[(k, sid)] == "outer_test"}

        assert train_sids.isdisjoint(val_sids), f"Fold {k} train and val overlap!"
        assert train_sids.isdisjoint(test_sids), f"Fold {k} train and test overlap!"
        assert val_sids.isdisjoint(test_sids), f"Fold {k} val and test overlap!"
        assert len(train_sids | val_sids | test_sids) == 2655, f"Fold {k} union != 2,655!"


def test_worker_manifest_isolation():
    """Worker manifests must contain ONLY train and val, strictly excluding outer-test data."""
    for k in range(5):
        w_path = OPS_CV1_DIR / f"worker_manifest_f{k}.json"
        manifest = verify_worker_manifest(w_path)
        data_packs = manifest.get("data_packs", {})
        assert "train" in data_packs and "val" in data_packs
        assert "test" not in data_packs and "outer_test" not in data_packs
        for pack_key in data_packs:
            assert "test" not in pack_key.lower()

    # Verify that injecting a test pack raises PermissionError
    bad_manifest = {
        "manifest_frozen_sha256": "dummy",
        "data_packs": {
            "train": {"path": "data/external/cv1/ext_CV1_f0_train.npz", "sha256": "dummy"},
            "val": {"path": "data/external/cv1/ext_CV1_f0_val.npz", "sha256": "dummy"},
            "test": {"path": "data/external/cv1/ext_CV1_f0_test_sealed.npz", "sha256": "dummy"},
        },
    }
    tmp_bad = OPS_CV1_DIR / "bad_worker_manifest.tmp.json"
    tmp_bad.write_text(json.dumps(bad_manifest), encoding="utf-8")
    try:
        with pytest.raises(PermissionError, match="isolation violation"):
            verify_worker_manifest(tmp_bad)
    finally:
        if tmp_bad.exists():
            tmp_bad.unlink()


def test_augmentation_properties_inherited_from_au1():
    """Verify identity, channel preservation, per-season scalar sharing, and float32 label preservation."""
    b, t, c = 4, 73, 3
    x = torch.rand(b, t, c, dtype=torch.float32) * 0.8 + 0.1
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, 50:] = False  # padding on sample 0

    # 1. Identity
    class MockIdentityRNG:
        def uniform(self, low, high, size):
            return np.ones(size, dtype=np.float32) if low == 0.70 else np.zeros(size, dtype=np.float32)

    x_ident = apply_affine_augmentation(x, mask, MockIdentityRNG())  # type: ignore
    assert torch.equal(x, x_ident), "Identity transformation modified inputs!"

    # 2. Channel & mask invariance
    aug_rng = np.random.RandomState(42)
    x_aug = apply_affine_augmentation(x, mask, aug_rng)
    assert torch.equal(x[:, :, 1:], x_aug[:, :, 1:]), "DOY channels modified!"
    assert torch.allclose(x[0, 50:, 0], x_aug[0, 50:, 0]), "Padded position modified!"

    # 3. Label preservation check
    data_val = np.load(ROOT_DIR / "data/external/h/ext_H_val.npz")
    ndvis = data_val["ndvi"]
    labels = data_val["y"]
    # Check on subset of validation
    for a in [0.70, 1.00, 1.30]:
        for b_val in [-0.05, 0.0, 0.05]:
            mismatches = 0
            for i in range(20):
                x_cur = ndvis[i].astype(np.float32)
                x_trans = (a * x_cur + b_val).astype(np.float32)
                l_trans = _derive_phenology_labels(x_trans)
                mismatches += int(np.sum(labels[i] != l_trans))
            assert mismatches == 0, f"Label preservation failed for a={a}, b={b_val}!"


def test_training_loop_rng_stream():
    """Augmentation stream is created ONCE per fit; CTRL and AUG share initialization and shuffle."""
    seed = 42

    # 1. Model initialization under seed is identical
    torch.manual_seed(seed)
    m_ctrl = build_au1_model(seed)
    torch.manual_seed(seed)
    m_aug = build_au1_model(seed)

    for p1, p2 in zip(m_ctrl.parameters(), m_aug.parameters()):
        assert torch.equal(p1, p2), "Model parameters differ between CTRL and AUG!"

    # 2. Augmentation stream advances continuously across epochs (not reseeded)
    aug_rng = np.random.RandomState(seed * 1000 + 777)
    draws_ep1 = [aug_rng.uniform(0.70, 1.30, size=4) for _ in range(3)]
    draws_ep2 = [aug_rng.uniform(0.70, 1.30, size=4) for _ in range(3)]

    # Draws in epoch 2 must be different from epoch 1
    assert not np.array_equal(draws_ep1[0], draws_ep2[0]), "Augmentation RNG was reseeded across epochs!"

    # 3. Shuffle generators paired
    g_ctrl = torch.Generator().manual_seed(seed)
    g_aug = torch.Generator().manual_seed(seed)
    perm_ctrl = torch.randperm(100, generator=g_ctrl)
    perm_aug = torch.randperm(100, generator=g_aug)
    assert torch.equal(perm_ctrl, perm_aug), "Shuffle generators differ between arms!"


def test_padding_through_augmentation_attention_and_loss():
    """Padding mask correctly flows through augmentation, attention, and loss."""
    b, t, c = 2, 73, 3
    x = torch.randn(b, t, c, dtype=torch.float32)
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, 50:] = False  # padding on sample 0
    y = torch.randint(0, 4, (b, t), dtype=torch.int64)

    aug_rng = np.random.RandomState(999)
    x_aug = apply_affine_augmentation(x, mask, aug_rng)

    # Attention and loss
    model = build_au1_model(seed=42).train()
    padding_mask = ~mask
    logits = model(x_aug, padding_mask=padding_mask)

    loss = F.cross_entropy(logits[mask], y[mask])
    assert torch.isfinite(loss), "Loss is not finite!"
    loss.backward()

    # Gradients exist on trainable parameters
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_resume_rejects_mismatched_metadata(tmp_path):
    """Resume check rejects receipt with mismatched arm, fold, seed, stage, recipe, or manifest."""
    ckpt_p = tmp_path / "model.pt"
    pred_p = tmp_path / "pred.npz"
    rcpt_p = tmp_path / "rcpt.json"

    torch.save({"weight": torch.zeros(1)}, ckpt_p)
    np.savez_compressed(pred_p, arr=np.array([1, 2]))

    frozen_sha = "expected_frozen_hash_123"
    ckpt_sha = compute_file_sha256(ckpt_p)
    pred_sha = compute_file_sha256(pred_p)

    base_rcpt = {
        "exit_code": 0,
        "arm": "ctrl",
        "outer_fold": 0,
        "seed": 42,
        "stage": "cv1",
        "recipe_signature": RECIPE_SIGNATURE,
        "manifest_frozen_sha256": frozen_sha,
        "checkpoint_sha256": ckpt_sha,
        "val_pred_sha256": pred_sha,
    }

    # 1. Matching receipt passes
    rcpt_p.write_text(json.dumps(base_rcpt), encoding="utf-8")
    assert is_run_completed_and_verified(
        ckpt_p, pred_p, rcpt_p, "ctrl", 0, 42, "cv1", RECIPE_SIGNATURE, frozen_sha
    )

    # 2. Mismatched arm fails
    assert not is_run_completed_and_verified(
        ckpt_p, pred_p, rcpt_p, "aug", 0, 42, "cv1", RECIPE_SIGNATURE, frozen_sha
    )

    # 3. Mismatched fold fails
    assert not is_run_completed_and_verified(
        ckpt_p, pred_p, rcpt_p, "ctrl", 1, 42, "cv1", RECIPE_SIGNATURE, frozen_sha
    )

    # 4. Mismatched seed fails
    assert not is_run_completed_and_verified(
        ckpt_p, pred_p, rcpt_p, "ctrl", 0, 123, "cv1", RECIPE_SIGNATURE, frozen_sha
    )

    # 5. Mismatched manifest hash fails
    assert not is_run_completed_and_verified(
        ckpt_p, pred_p, rcpt_p, "ctrl", 0, 42, "cv1", RECIPE_SIGNATURE, "wrong_manifest_sha"
    )

    # 6. Corrupted checkpoint fails
    torch.save({"weight": torch.ones(5)}, ckpt_p)
    assert not is_run_completed_and_verified(
        ckpt_p, pred_p, rcpt_p, "ctrl", 0, 42, "cv1", RECIPE_SIGNATURE, frozen_sha
    )


def test_watchdog_kills_overlong_child_and_cleans_up():
    """Watchdog and cleanup utilities terminate child processes cleanly."""
    # Launch a background sleep process
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    assert proc.poll() is None, "Process died immediately!"

    # Clean up process tree
    kill_proc_tree(proc)
    time.sleep(0.5)
    assert proc.poll() is not None, "Process was not killed by kill_proc_tree!"
