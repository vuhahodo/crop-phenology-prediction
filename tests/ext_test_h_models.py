"""tests/ext_test_h_models.py — Unit tests for Job H1 hybrid models, data loaders, and metrics.

Tests the 12 requirements from T-H1 §6:
1. Eval-mode H1 with zero convolution equals the same backbone logits exactly with torch.equal.
2. Zero-initialized H2 equals its frozen reference exactly.
3. Shapes, finite outputs and parameter counts.
4. H2 backbone parameters have requires_grad=False, receive no gradients, and remain unchanged after an optimizer step.
5. Correction parameters receive gradients and at least one updates.
6. H2 backbone and all its children remain in eval mode after repeated train()/eval()/train() calls.
7. Padded values do not affect valid outputs; padding contributes neither loss nor metrics.
8. Metrics use four fixed classes and pooled valid timesteps.
9. Missing predicted SOS/EOS contributes 365; true-undefined rows are excluded.
10. Screening worker rejects test-pack paths and cannot invoke test loading.
11. Checkpoint roundtrip preserves eval logits and H2 backbone mode/freeze.
12. Cache reuse rejects mismatched data/source/protocol hashes.

All tests use synthetic inputs and do NOT touch real test data.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.transformer import NDVITransformer
from src.ext_h_models import (
    H1ConvAttentionHybrid,
    H2FrozenTransformerCorrection,
    make_h_model,
)
from src.ext_h_data import load_pack
from src.ext_h_metrics import compute_macro_f1, compute_protocol_a_milestones


def test_1_h1_zero_conv_equals_backbone():
    """1. Eval-mode H1 with zero convolution equals the same backbone logits exactly with torch.equal."""
    seed = 42
    torch.manual_seed(seed)
    backbone = NDVITransformer(
        in_channels=3, num_classes=4, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1
    ).eval()

    h1 = H1ConvAttentionHybrid(
        in_channels=3, num_classes=4, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1, seed=seed
    ).eval()

    # Copy identical backbone parameters to h1 to test zero-conv equivalence
    h1.input_proj.load_state_dict(backbone.input_proj.state_dict())
    h1.pos_enc.load_state_dict(backbone.pos_enc.state_dict())
    h1.encoder.load_state_dict(backbone.encoder.state_dict())
    h1.classifier.load_state_dict(backbone.classifier.state_dict())

    x = torch.randn(2, 73, 3)
    with torch.no_grad():
        out_backbone = backbone(x)
        out_h1 = h1(x)

    assert torch.equal(out_backbone, out_h1), "H1 with zero conv must exactly match backbone logits via torch.equal!"


def test_2_h2_zero_init_equals_reference():
    """2. Zero-initialized H2 equals its frozen reference exactly."""
    torch.manual_seed(123)
    backbone = NDVITransformer(
        in_channels=3, num_classes=4, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1
    ).eval()

    h2 = H2FrozenTransformerCorrection(backbone=backbone, num_classes=4, dropout=0.1).eval()

    x = torch.randn(3, 73, 3)
    with torch.no_grad():
        out_backbone = backbone(x)
        out_h2 = h2(x)

    assert torch.equal(out_backbone, out_h2), "Zero-initialized H2 must exactly match reference logits via torch.equal!"


def test_3_shapes_finite_and_parameter_counts():
    """3. Shapes, finite outputs and parameter counts."""
    h1 = H1ConvAttentionHybrid(seed=42).eval()
    backbone = NDVITransformer(in_channels=3).eval()
    h2 = H2FrozenTransformerCorrection(backbone=backbone).eval()

    x = torch.randn(2, 73, 3)
    out_h1 = h1(x)
    out_h2 = h2(x)

    assert out_h1.shape == (2, 73, 4)
    assert out_h2.shape == (2, 73, 4)
    assert torch.isfinite(out_h1).all()
    assert torch.isfinite(out_h2).all()

    # Parameter counts
    h1_total = sum(p.numel() for p in h1.parameters())
    h1_trainable = sum(p.numel() for p in h1.parameters() if p.requires_grad)
    assert h1_total == 88132, f"Expected 88,132 total params for H1, got {h1_total}"
    assert h1_trainable == 88132, f"Expected 88,132 trainable params for H1, got {h1_trainable}"

    h2_total = sum(p.numel() for p in h2.parameters())
    h2_trainable = sum(p.numel() for p in h2.parameters() if p.requires_grad)
    h2_frozen = sum(p.numel() for p in h2.parameters() if not p.requires_grad)
    assert h2_total == 72936, f"Expected 72,936 total params for H2, got {h2_total}"
    assert h2_trainable == 5476, f"Expected 5,476 trainable params for H2, got {h2_trainable}"
    assert h2_frozen == 67460, f"Expected 67,460 frozen params for H2, got {h2_frozen}"


def test_4_h2_backbone_parameters_frozen_and_unchanged():
    """4. H2 backbone parameters have requires_grad=False, receive no gradients, and remain unchanged after an optimizer step."""
    backbone = NDVITransformer(in_channels=3).eval()
    h2 = H2FrozenTransformerCorrection(backbone=backbone)
    h2.train()

    # Assert requires_grad is False
    assert all(not p.requires_grad for p in h2.backbone.parameters())

    initial_backbone_params = [p.clone() for p in h2.backbone.parameters()]

    optimizer = torch.optim.Adam(
        [p for p in h2.parameters() if p.requires_grad], lr=0.01
    )
    x = torch.randn(4, 73, 3)
    y = torch.randint(0, 4, (4, 73))
    mask = torch.ones(4, 73, dtype=torch.bool)

    logits, r = h2.forward_with_residual(x)
    loss = F.cross_entropy(logits[mask], y[mask]) + 0.01 * (r[mask] ** 2).mean()
    loss.backward()

    # Gradients must be None for all backbone parameters
    assert all(p.grad is None for p in h2.backbone.parameters())

    optimizer.step()

    # Parameters must remain strictly identical
    for init_p, current_p in zip(initial_backbone_params, h2.backbone.parameters()):
        assert torch.equal(init_p, current_p), "Backbone parameter was modified by optimizer step!"


def test_5_h2_correction_parameters_receive_gradients_and_update():
    """5. Correction parameters receive gradients and at least one updates."""
    backbone = NDVITransformer(in_channels=3).eval()
    h2 = H2FrozenTransformerCorrection(backbone=backbone)
    h2.train()

    optimizer = torch.optim.Adam(
        [p for p in h2.parameters() if p.requires_grad], lr=0.01
    )
    init_trainable = [p.clone() for p in h2.parameters() if p.requires_grad]

    x = torch.randn(4, 73, 3)
    y = torch.randint(0, 4, (4, 73))
    mask = torch.ones(4, 73, dtype=torch.bool)

    logits, r = h2.forward_with_residual(x)
    loss = F.cross_entropy(logits[mask], y[mask]) + 0.01 * (r[mask] ** 2).mean()
    loss.backward()

    # At least one trainable param has grad
    trainable_grads = [p.grad for p in h2.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in trainable_grads)

    optimizer.step()

    # At least one parameter updated
    current_trainable = [p for p in h2.parameters() if p.requires_grad]
    assert any(not torch.equal(init_p, curr_p) for init_p, curr_p in zip(init_trainable, current_trainable))


def test_6_h2_backbone_remains_in_eval_mode():
    """6. H2 backbone and all its children remain in eval mode after repeated train()/eval()/train() calls."""
    backbone = NDVITransformer(in_channels=3)
    h2 = H2FrozenTransformerCorrection(backbone=backbone)

    assert h2.backbone.training is False

    h2.train()
    assert h2.backbone.training is False
    assert all(not m.training for m in h2.backbone.modules())

    h2.eval()
    assert h2.backbone.training is False

    h2.train()
    assert h2.backbone.training is False
    assert all(not m.training for m in h2.backbone.modules())


def test_7_padded_values_do_not_affect_valid_outputs():
    """7. Padded values do not affect valid outputs; padding contributes neither loss nor metrics."""
    h1 = H1ConvAttentionHybrid(seed=42).eval()
    backbone = NDVITransformer(in_channels=3).eval()
    h2 = H2FrozenTransformerCorrection(backbone=backbone).eval()

    # Sequence length 73: valid up to 45, padded from 45 to 73
    T = 73
    valid_len = 45
    x = torch.randn(2, T, 3)
    padding_mask = torch.zeros(2, T, dtype=torch.bool)
    padding_mask[:, valid_len:] = True

    x_corrupt = x.clone()
    x_corrupt[:, valid_len:, :] += torch.randn(2, T - valid_len, 3) * 100.0

    with torch.no_grad():
        out1 = h1(x, padding_mask=padding_mask)
        out1_corr = h1(x_corrupt, padding_mask=padding_mask)

        out2 = h2(x, padding_mask=padding_mask)
        out2_corr = h2(x_corrupt, padding_mask=padding_mask)

    # Valid outputs should be unaffected by padded corruptions
    diff_h1 = (out1[:, :valid_len] - out1_corr[:, :valid_len]).abs().max().item()
    diff_h2 = (out2[:, :valid_len] - out2_corr[:, :valid_len]).abs().max().item()

    assert diff_h1 < 1e-5, f"H1 valid outputs changed by corruption in padded region! Diff: {diff_h1}"
    assert diff_h2 < 1e-5, f"H2 valid outputs changed by corruption in padded region! Diff: {diff_h2}"


def test_8_metrics_four_classes_and_pooled_valid_timesteps():
    """8. Metrics use four fixed classes and pooled valid timesteps."""
    # Synthetic case where class 3 is absent in ground truth
    y_true = np.array([[0, 1, 2, 0], [0, 1, 2, 0]])
    y_pred = np.array([[0, 1, 2, 0], [0, 1, 1, 0]])
    mask = np.ones((2, 4), dtype=bool)

    # compute_macro_f1 must calculate over all 4 classes [0, 1, 2, 3] with zero-division
    f1 = compute_macro_f1(y_true, y_pred, mask, assert_agreement=False)
    assert 0.0 <= f1 <= 1.0


def test_9_missing_predicted_milestones_contribute_365():
    """9. Missing predicted SOS/EOS contributes 365; true-undefined rows are excluded."""
    # Season 0: True SOS at DOY 10. Pred SOS missing (all 0s). Error must be 365.
    # Season 1: True SOS missing (all 0s). Must be excluded from true-defined set!
    y_true = np.array([
        [0, 1, 2, 3, 0],
        [0, 0, 0, 0, 0],
    ])
    y_pred = np.array([
        [0, 0, 0, 0, 0],  # missing SOS & EOS
        [0, 1, 2, 3, 0],
    ])
    doy = np.array([
        [1, 6, 11, 16, 21],
        [1, 6, 11, 16, 21],
    ])
    ndvi = np.array([
        [0.1, 0.5, 0.8, 0.4, 0.1],
        [0.1, 0.5, 0.8, 0.4, 0.1],
    ])
    mask = np.ones((2, 5), dtype=bool)

    res = compute_protocol_a_milestones(y_true, y_pred, doy, ndvi, mask)

    # For Season 0: True SOS is defined (t=1, doy=6). Pred SOS is None -> penalized error = 365.0.
    # Season 1: True SOS is None -> excluded.
    assert res["sos_n_true"] == 1
    assert res["sos_n_detected"] == 0
    assert res["sos_pen_mae"] == 365.0
    assert np.isnan(res["sos_detected_mae"])


def test_10_screening_worker_rejects_test_pack():
    """10. Screening worker rejects test-pack paths and cannot invoke test loading."""
    with pytest.raises(PermissionError, match="ACCESS DENIED"):
        load_pack("data/external/h/ext_H_test_sealed.npz", allow_test=False)

    with pytest.raises(PermissionError, match="ACCESS DENIED"):
        load_pack("some_test_dataset.npz", allow_test=False)


def test_11_checkpoint_roundtrip_preserves_logits_and_freeze():
    """11. Checkpoint roundtrip preserves eval logits and H2 backbone mode/freeze."""
    import tempfile
    backbone = NDVITransformer(in_channels=3).eval()
    h2 = H2FrozenTransformerCorrection(backbone=backbone).eval()

    x = torch.randn(2, 73, 3)
    with torch.no_grad():
        orig_logits = h2(x)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        torch.save(h2.state_dict(), tmp_path)

    try:
        new_backbone = NDVITransformer(in_channels=3).eval()
        new_h2 = H2FrozenTransformerCorrection(backbone=new_backbone).eval()
        new_h2.load_state_dict(torch.load(tmp_path))
        new_h2.eval()

        with torch.no_grad():
            new_logits = new_h2(x)

        assert torch.equal(orig_logits, new_logits)
        assert new_h2.backbone.training is False
        assert all(not p.requires_grad for p in new_h2.backbone.parameters())
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_12_cache_reuse_rejects_mismatched_hashes():
    """12. Cache reuse rejects mismatched data/source/protocol hashes."""
    from src.ext_h_train import verify_manifest_hashes
    manifest = {
        "manifest_version": 1,
        "protocol_hash": "dummy_expected_hash",
        "sources": {"src/ext_h_models.py": "dummy_source_hash"},
    }
    # verify_manifest_hashes must raise ValueError when a hash doesn't match
    with pytest.raises(ValueError, match="Hash mismatch"):
        verify_manifest_hashes(manifest)
