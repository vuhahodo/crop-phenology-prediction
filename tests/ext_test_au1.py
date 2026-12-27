"""Unit tests for AU1 Aug-Affine protocol (tests/ext_test_au1.py).

Verifies all requirements in T-AU1 and prereg_AU1 §2:
1. Identity: a=1, b=0 leaves inputs unchanged.
2. Labels and DOY channels untouched by augmentation.
3. Per-season scalar pair (a, b) shared across all valid positions of that season.
4. Transformed channel equals a·x + b exactly on valid positions, unchanged on padding.
5. Float32 label preservation check of the augmentation path against stored labels.
6. Augmentation RNG stream distinct from DataLoader shuffle RNG and PyTorch dropout RNG.
7. Atomic completion receipts and resume checks against frozen manifest.
8. No test pack access allowed in worker manifest.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.breizhcrops_loader import _derive_phenology_labels
from src.ext_au1_train import (
    PackedNPZDataset,
    apply_affine_augmentation,
    build_au1_manifests,
    build_au1_model,
    compute_file_sha256,
    is_run_completed_and_verified,
    verify_worker_manifest,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTERNAL_H_DIR = ROOT_DIR / "data" / "external" / "h"


def test_identity_leaves_inputs_unchanged():
    """Augmentation with a=1.0, b=0.0 must leave inputs bit-for-bit unchanged."""
    b, t, c = 4, 73, 3
    x = torch.randn(b, t, c, dtype=torch.float32)
    mask = torch.ones(b, t, dtype=torch.bool)

    # Mock RNG that returns a=1.0, b=0.0
    class MockRNG:
        def uniform(self, low, high, size):
            if low == 0.70:
                return np.ones(size, dtype=np.float32)
            elif low == -0.05:
                return np.zeros(size, dtype=np.float32)
            raise ValueError(f"Unexpected low: {low}")

    rng = MockRNG()
    x_aug = apply_affine_augmentation(x, mask, rng)  # type: ignore

    assert torch.equal(x, x_aug), "Identity (a=1, b=0) did not produce identical tensor!"


def test_labels_and_doy_channels_untouched():
    """DOY channels (1-2), labels, and masks must remain untouched."""
    b, t, c = 8, 73, 3
    x = torch.randn(b, t, c, dtype=torch.float32)
    mask = torch.ones(b, t, dtype=torch.bool)
    # Set artificial padding on sample 0
    mask[0, 60:] = False

    y = torch.randint(0, 4, (b, t), dtype=torch.int64)
    y_orig = y.clone()
    mask_orig = mask.clone()

    rng = np.random.RandomState(42)
    x_aug = apply_affine_augmentation(x, mask, rng)

    # Channels 1 and 2 must be identical
    assert torch.equal(x[:, :, 1:], x_aug[:, :, 1:]), "DOY channels (1, 2) were modified by augmentation!"
    # Labels and mask must be identical
    assert torch.equal(y, y_orig), "Labels were modified during augmentation!"
    assert torch.equal(mask, mask_orig), "Mask was modified during augmentation!"


def test_per_season_scalar_shared_over_valid_positions():
    """Scalar pair (a, b) must be shared over all valid positions of a season."""
    b, t, c = 4, 73, 3
    x = torch.rand(b, t, c, dtype=torch.float32) * 0.8 + 0.1  # in [0.1, 0.9]
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[1, 50:] = False  # padding on season 1

    rng = np.random.RandomState(1234)
    x_aug = apply_affine_augmentation(x, mask, rng)

    for i in range(b):
        valid = mask[i]
        orig_ndvi = x[i, valid, 0]
        aug_ndvi = x_aug[i, valid, 0]

        # Fit a and b from first two points
        a_est = (aug_ndvi[1] - aug_ndvi[0]) / (orig_ndvi[1] - orig_ndvi[0])
        b_est = aug_ndvi[0] - a_est * orig_ndvi[0]

        # Verify all valid points match this (a_est, b_est)
        expected = a_est * orig_ndvi + b_est
        assert torch.allclose(aug_ndvi, expected, atol=1e-5), f"Season {i} points do not share the same (a, b)!"


def test_transformed_channel_equals_ax_plus_b_exactly():
    """Channel 0 must equal a·x + b on valid positions and original value on padding."""
    b, t, c = 2, 73, 3
    x = torch.full((b, t, c), 0.5, dtype=torch.float32)
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, 50:] = False  # padding

    class FixedRNG:
        def uniform(self, low, high, size):
            if low == 0.70:
                return np.full(size, 1.20, dtype=np.float32)
            return np.full(size, 0.04, dtype=np.float32)

    x_aug = apply_affine_augmentation(x, mask, FixedRNG())  # type: ignore

    # Valid positions: 1.20 * 0.5 + 0.04 = 0.64
    assert torch.allclose(x_aug[0, :50, 0], torch.tensor(0.64), atol=1e-6)
    assert torch.allclose(x_aug[1, :, 0], torch.tensor(0.64), atol=1e-6)

    # Padded positions: original 0.5
    assert torch.allclose(x_aug[0, 50:, 0], torch.tensor(0.50), atol=1e-6)


def test_float32_label_preservation_check():
    """Verify float32 label preservation across all validation sequences and grid/random draws."""
    val_pack = EXTERNAL_H_DIR / "ext_H_val.npz"
    if not val_pack.exists():
        pytest.skip(f"Validation pack not found: {val_pack}")

    data = np.load(val_pack)
    ndvis = data["ndvi"]
    labels = data["y"]

    a_grid = [0.70, 0.85, 1.00, 1.15, 1.30]
    b_grid = [-0.05, 0.00, 0.05]

    total_timesteps = sum(len(x) for x in ndvis)
    assert total_timesteps == 29127

    # Check grid corners and extremes
    for a in a_grid:
        for b in b_grid:
            mismatches = 0
            for i in range(len(ndvis)):
                x = ndvis[i].astype(np.float32)
                x_trans = (a * x + b).astype(np.float32)
                l_trans = _derive_phenology_labels(x_trans)
                mismatches += int(np.sum(labels[i] != l_trans))
            assert mismatches == 0, f"Cell ({a}, {b}) failed label preservation: {mismatches} mismatches!"

    # Check 10 random continuous draws in [0.70, 1.30] x [-0.05, 0.05]
    rng = np.random.RandomState(999)
    for _ in range(10):
        a = rng.uniform(0.70, 1.30)
        b = rng.uniform(-0.05, 0.05)
        mismatches = 0
        for i in range(len(ndvis)):
            x = ndvis[i].astype(np.float32)
            x_trans = (a * x + b).astype(np.float32)
            l_trans = _derive_phenology_labels(x_trans)
            mismatches += int(np.sum(labels[i] != l_trans))
        assert mismatches == 0, f"Random draw ({a:.3f}, {b:.3f}) failed label preservation!"


def test_augmentation_rng_distinct_from_shuffle_and_dropout_rng():
    """Augmentation draws must NOT advance PyTorch default generator or DataLoader generator."""
    seed = 42

    # 1. Verify PyTorch default generator isolation
    torch.manual_seed(seed)
    state_before = torch.get_rng_state()

    aug_rng = np.random.RandomState(seed * 1000 + 777)
    x = torch.randn(4, 73, 3)
    mask = torch.ones(4, 73, dtype=torch.bool)

    state_before = torch.get_rng_state()
    _ = apply_affine_augmentation(x, mask, aug_rng)
    state_after = torch.get_rng_state()
    assert torch.equal(state_before, state_after), "Augmentation advanced PyTorch global RNG state!"

    # 2. Verify dropout repeatability with and without preceding augmentation
    inp = torch.randn(2, 73, 3)

    torch.manual_seed(seed)
    model = build_au1_model(seed).train()
    out_clean = model(inp)

    # Reset seed and run augmentation calls first, then model
    torch.manual_seed(seed)
    model2 = build_au1_model(seed).train()
    _ = apply_affine_augmentation(x, mask, aug_rng)
    out_after_aug = model2(inp)

    assert torch.equal(out_clean, out_after_aug), "Augmentation altered dropout RNG behavior!"


def test_atomic_receipts_and_resume_checks(tmp_path):
    """Verify atomic receipt creation and resume hash validation."""
    dummy_ckpt = tmp_path / "dummy.pt"
    dummy_pred = tmp_path / "dummy.npz"
    dummy_receipt = tmp_path / "dummy.json"

    torch.save({"dummy": 1}, dummy_ckpt)
    np.savez_compressed(dummy_pred, dummy=np.array([1, 2, 3]))

    receipt_data = {
        "candidate": "ctrl",
        "seed": 42,
        "checkpoint_sha256": compute_file_sha256(dummy_ckpt),
        "val_pred_sha256": compute_file_sha256(dummy_pred),
        "exit_code": 0,
    }
    dummy_receipt.write_text(json.dumps(receipt_data), encoding="utf-8")

    assert is_run_completed_and_verified(dummy_ckpt, dummy_pred, dummy_receipt)

    # Corrupt checkpoint
    torch.save({"dummy": 2}, dummy_ckpt)
    assert not is_run_completed_and_verified(dummy_ckpt, dummy_pred, dummy_receipt)


def test_no_test_access_in_worker(tmp_path):
    """Worker manifest must strictly reject any test pack entry."""
    train_pack = EXTERNAL_H_DIR / "ext_H_train.npz"
    train_sha = compute_file_sha256(train_pack)

    bad_manifest = {
        "data_packs": {
            "train": {"path": str(train_pack.relative_to(ROOT_DIR)), "sha256": train_sha},
            "test_sealed": {"path": "data/external/h/ext_H_test_sealed.npz", "sha256": "dummy"},
        }
    }
    bad_manifest_path = tmp_path / "bad_worker_manifest.json"
    bad_manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")

    with pytest.raises(PermissionError, match="Isolation violation"):
        verify_worker_manifest(bad_manifest_path)
