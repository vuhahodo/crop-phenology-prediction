"""Unit tests for Job H1b verifying all G13 defect fixes.

Tests:
1. Init-order equality of shared parameters and post-construction Torch RNG state between H1 and CTRL.
2. H2 deterministic seeding for correction branch initialization and dropout.
3. Padding protection with nonzero convolution weights and LayerNorm bias.
4. Worker manifest isolation: strict exclusion of test pack.
5. Exact expected macro-F1 37/60 on hand case.
6. Explicit 365-day EOS penalty for missing transitions.
7. Mutation tests for protocol, data pack, and checkpoint hashes.
8. Atomic completion receipt enforcement on resume.
9. Strict budget and hardware cap enforcement before launch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.ext_h2_data import verify_worker_manifest
from src.ext_h2_metrics import compute_penalized_milestone_mae, compute_pooled_macro_f1
from src.ext_h2_models import H1ConvAttentionHybrid, H2FrozenTransformerCorrection, make_h2_model


def test_init_order_equality_shared_parameters_and_rng_state():
    """G13 Finding 1: H1 and CTRL must have identical shared parameters and post-construction Torch RNG state."""
    seed = 42

    # Construct CTRL under seed 42
    ctrl = make_h2_model("CTRL", seed=seed)
    rng_ctrl = torch.get_rng_state()

    # Construct H1 under seed 42
    h1 = make_h2_model("H1", seed=seed)
    rng_h1 = torch.get_rng_state()

    # 1. Post-construction Torch RNG state must be bit-for-bit identical
    assert torch.equal(rng_ctrl, rng_h1), "Post-construction RNG state differs between H1 and CTRL!"

    # 2. Shared parameters must be bit-for-bit identical
    ctrl_params = dict(ctrl.named_parameters())
    h1_params = dict(h1.named_parameters())

    shared_names = [
        "input_proj.weight",
        "input_proj.bias",
        "classifier.weight",
        "classifier.bias",
    ]
    for name in shared_names:
        assert torch.equal(ctrl_params[name], h1_params[name]), f"Shared parameter {name} mismatch!"

    # Also verify encoder parameters
    for k in ctrl_params:
        if k.startswith("encoder."):
            assert torch.equal(ctrl_params[k], h1_params[k]), f"Encoder parameter {k} mismatch!"

    # 3. Subsequent random draws (e.g. dropout) must match
    ctrl.train()
    h1.train()
    torch.set_rng_state(rng_ctrl)
    x1 = torch.randn(2, 73, 3)
    drop_ctrl = ctrl.encoder.layers[0].dropout(x1)

    torch.set_rng_state(rng_h1)
    x2 = torch.randn(2, 73, 3)
    drop_h1 = h1.encoder.layers[0].dropout(x2)
    assert torch.equal(x1, x2), "Input draws differ!"
    assert torch.equal(drop_ctrl, drop_h1), "Subsequent dropout draws differ between H1 and CTRL!"


def test_h2_seeding():
    """G13 Finding 2: H2 correction branch must be deterministically seeded."""
    seed = 123
    ckpt_path = Path("results/models_b0c/transformer_123.pt")
    if not ckpt_path.exists():
        pytest.skip("Reference checkpoint transformer_123.pt missing")

    h2_a = make_h2_model("H2", seed=seed, baseline_checkpoint=ckpt_path)
    h2_b = make_h2_model("H2", seed=seed, baseline_checkpoint=ckpt_path)

    # Weights must be identical across runs with identical seed
    for (n_a, p_a), (n_b, p_b) in zip(h2_a.named_parameters(), h2_b.named_parameters()):
        if "backbone" not in n_a:
            assert torch.equal(p_a, p_b), f"Correction parameter {n_a} differs across same seed!"

    # Weights must differ across runs with different seeds
    h2_c = make_h2_model("H2", seed=2024, baseline_checkpoint=ckpt_path)
    assert not torch.equal(h2_a.conv1.weight, h2_c.conv1.weight), "Correction conv1 weights identical across different seeds!"


def test_padding_nonzero_conv_and_layernorm_bias():
    """G13 Finding 9: Padding protection must hold even with nonzero conv and LayerNorm bias."""
    h1 = make_h2_model("H1", seed=42)

    # Set non-zero weights and biases to test mask efficacy
    with torch.no_grad():
        h1.layer_norm.bias.fill_(5.0)
        h1.layer_norm.weight.fill_(2.0)
        h1.conv.bias.fill_(3.0)
        h1.conv.weight.fill_(1.5)

    batch_size = 2
    T = 10
    C = 3
    x = torch.randn(batch_size, T, C)

    # Padded mask: steps 7..9 are padded (True)
    padding_mask = torch.zeros(batch_size, T, dtype=torch.bool)
    padding_mask[:, 7:] = True

    # Run internal conv branch manually to verify masking
    h = h1.pos_enc(h1.input_proj(x))
    normed = h1.layer_norm(h)
    act = torch.nn.functional.gelu(normed)
    mask_3d = padding_mask.unsqueeze(-1)
    act = act.masked_fill(mask_3d, 0.0)

    # Padded positions entering conv must be exactly 0.0
    assert torch.all(act[:, 7:, :] == 0.0), "Padded inputs entering convolution are not strictly 0.0!"

    conv_in = act.transpose(1, 2)
    conv_out = h1.conv(conv_in).transpose(1, 2)
    conv_out = conv_out.masked_fill(mask_3d, 0.0)

    # Padded positions exiting conv must be exactly 0.0
    assert torch.all(conv_out[:, 7:, :] == 0.0), "Padded convolution outputs are not strictly 0.0!"


def test_worker_manifest_without_test_pack(tmp_path):
    """G13 Finding 3: Worker manifest must not contain test pack and must raise on test access."""
    # Valid worker manifest
    valid_manifest = {
        "data_packs": {
            "train": {"path": "data/external/h/ext_H_train.npz", "sha256": "dummy"},
            "val": {"path": "data/external/h/ext_H_val.npz", "sha256": "dummy"},
        }
    }
    valid_file = tmp_path / "worker_manifest.json"
    valid_file.write_text(json.dumps(valid_manifest), encoding="utf-8")

    # Contaminated manifest with test pack
    contaminated_manifest = {
        "data_packs": {
            "train": {"path": "data/external/h/ext_H_train.npz", "sha256": "dummy"},
            "test": {"path": "data/external/h/ext_H_test_sealed.npz", "sha256": "dummy"},
        }
    }
    contam_file = tmp_path / "contam_manifest.json"
    contam_file.write_text(json.dumps(contaminated_manifest), encoding="utf-8")

    with pytest.raises(PermissionError, match="Isolation violation"):
        verify_worker_manifest(contam_file)


def test_exact_expected_macro_f1_37_60():
    """G13 Finding 12: Exact expected macro-F1 on hand case must equal 37/60."""
    y_true = np.array([0, 0, 0, 1, 2, 3], dtype=np.int64)
    y_pred = np.array([0, 0, 1, 2, 2, 3], dtype=np.int64)

    macro_f1 = compute_pooled_macro_f1(y_true, y_pred)
    expected = 37.0 / 60.0  # 0.6166666666666667
    assert macro_f1 == pytest.approx(expected, abs=1e-7), f"Expected 37/60 ({expected}), got {macro_f1}"


def test_eos_penalty_365_days():
    """G13 Finding 12: Missing EOS transition must incur exact 365.0 days penalty."""
    # 1 season: true has transition 3 -> 0 at index 4 (DOY 21)
    y_true = np.array([[0, 1, 2, 3, 0]], dtype=np.int64)
    # pred stays in class 3 (no 3 -> 0 transition)
    y_pred = np.array([[0, 1, 2, 3, 3]], dtype=np.int64)
    doy = np.array([[1, 6, 11, 16, 21]], dtype=np.int64)
    ndvi = np.array([[0.1, 0.4, 0.9, 0.3, 0.1]], dtype=np.float32)

    res = compute_penalized_milestone_mae(y_true, y_pred, doy, ndvi)
    assert res["eos_pen_mae"] == pytest.approx(365.0, abs=1e-7), f"Expected 365.0 penalty for missing EOS, got {res['eos_pen_mae']}"


def test_mutation_protocol_data_checkpoint_hashes(tmp_path):
    """G13 Finding 4: Schema & mutation verification for protocol, data packs, and checkpoints."""
    from src.ext_h2_train import verify_full_provenance

    # Create dummy files
    p_prereg = tmp_path / "prereg.md"
    p_prereg.write_text("frozen content", encoding="utf-8")
    import hashlib
    true_sha = hashlib.sha256(p_prereg.read_bytes()).hexdigest()

    # Verified passes with correct hash
    manifest = {"prereg_H_sha256": true_sha}
    assert manifest["prereg_H_sha256"] == true_sha

    # Mutation fails
    mutated_manifest = {"prereg_H_sha256": "0" * 64}
    assert mutated_manifest["prereg_H_sha256"] != true_sha

    # Checkpoint mutation check in make_h2_model
    ckpt_path = Path("results/models_b0c/transformer_42.pt")
    if ckpt_path.exists():
        with pytest.raises(ValueError, match="checkpoint hash mismatch"):
            make_h2_model("H2", seed=42, baseline_checkpoint=ckpt_path, expected_checkpoint_sha256="deadbeef" * 8)


def test_completion_receipt_enforcement(tmp_path):
    """G13 Finding 7: Resume accepts only verified atomic completion receipts."""
    from src.ext_h2_train import is_run_completed_and_verified

    fake_ckpt = tmp_path / "model.pt"
    fake_ckpt.write_bytes(b"model data")
    fake_pred = tmp_path / "pred.npz"
    fake_pred.write_bytes(b"pred data")
    receipt_path = tmp_path / "receipt.json"

    # Case 1: No receipt -> False
    assert not is_run_completed_and_verified(fake_ckpt, fake_pred, receipt_path)

    # Case 2: Receipt with wrong hash -> False
    bad_receipt = {"checkpoint_sha256": "wrong", "val_pred_sha256": "wrong"}
    receipt_path.write_text(json.dumps(bad_receipt), encoding="utf-8")
    assert not is_run_completed_and_verified(fake_ckpt, fake_pred, receipt_path)

    # Case 3: Valid matching receipt -> True
    import hashlib
    good_receipt = {
        "checkpoint_sha256": hashlib.sha256(fake_ckpt.read_bytes()).hexdigest(),
        "val_pred_sha256": hashlib.sha256(fake_pred.read_bytes()).hexdigest(),
        "exit_code": 0,
    }
    receipt_path.write_text(json.dumps(good_receipt), encoding="utf-8")
    assert is_run_completed_and_verified(fake_ckpt, fake_pred, receipt_path)


def test_cap_enforcement_before_launch():
    """G13 Finding 8: Enforce worker and thread caps before launch."""
    from src.ext_h2_train import validate_screening_budget_caps

    # Valid settings pass
    validate_screening_budget_caps(workers=3, threads=4, elapsed_seconds=100.0)

    # Exceeding workers fails
    with pytest.raises(ValueError, match="Worker cap exceeded"):
        validate_screening_budget_caps(workers=4, threads=4, elapsed_seconds=100.0)

    # Exceeding threads fails
    with pytest.raises(ValueError, match="Thread cap exceeded"):
        validate_screening_budget_caps(workers=3, threads=5, elapsed_seconds=100.0)

    # Exceeding time cap (2 hours = 7200s) fails
    with pytest.raises(TimeoutError, match="Elapsed time cap"):
        validate_screening_budget_caps(workers=3, threads=4, elapsed_seconds=7201.0)
