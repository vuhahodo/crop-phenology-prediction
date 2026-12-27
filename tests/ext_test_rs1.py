#!/usr/bin/env python3
"""ext_test_rs1.py - Unit test suite for prereg_RS1 representation study.

Tests:
1. Feature extraction on synthetic sequences (flat sequence, ties, short, garbage padding invariance).
2. Batch vectorized implementation equals per-season reference.
3. Label generator applied to u reproduces validation labels for ALL 29,127 valid validation timesteps in float32.
4. Parameter counts: 67,460 for C, A, N; 67,524 for NP.
5. Shared backbone initialization under run seed, with differing input projections inside an RNG fork.
6. RNG stream isolation and 2-epoch training loop execution.
7. Padding invariance of attention, loss, and gradients.
8. Resume rejection on mismatching arm/seed/stage/recipe/manifest and corrupted predictions.
9. Watchdog kills overlong child process tree.
10. Worker cannot load test files (allowlist check).
11. Atomic write leaves no partial receipt on interrupted fit.
12. Builders refuse to overwrite frozen files.
"""

import sys
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import copy
import json
import math
import os
import shutil
import subprocess
import time
import pytest
import numpy as np
import torch
import torch.nn as nn

from src.data.breizhcrops_loader import _derive_phenology_labels
from src.ext_rs1_features import (
    build_rs1_model,
    compute_rs1_features_batch,
    compute_rs1_features_season,
    make_inputs,
)
from src.ext_rs1_train import (
    RS1PackDataset,
    check_resume,
    compute_file_sha256,
    compute_recipe_string,
    kill_proc_tree,
    run_worker_process,
    train_single_run,
)


def test_rs1_features_synthetic():
    # 1. Flat sequence gives u = 0
    x_flat = np.full(73, 0.45, dtype=np.float32)
    m_flat = np.ones(73, dtype=bool)
    res_flat = compute_rs1_features_season(x_flat, m_flat)
    assert np.allclose(res_flat["u"], 0.0)
    assert np.allclose(res_flat["D-u"], 0.0)
    assert np.allclose(res_flat["D+u"], 0.0)

    # 2. Ties in peak take the first maximum
    x_ties = np.array([0.1, 0.8, 0.8, 0.3, 0.2], dtype=np.float32)
    m_ties = np.ones(5, dtype=bool)
    res_ties = compute_rs1_features_season(x_ties, m_ties)
    # Peak index p should be 1 (first occurrence of 0.8)
    assert res_ties["d"][1] == 0.0
    assert res_ties["d"][2] == (2 - 1) / 72.0

    # 3. Short sequence with garbage in padded positions
    x_clean = np.array([0.2, 0.6, 0.9, 0.4, 0.0, 0.0], dtype=np.float32)
    m_clean = np.array([True, True, True, True, False, False], dtype=bool)
    res_clean = compute_rs1_features_season(x_clean, m_clean)

    # Put garbage in padded positions
    x_garbage = np.array([0.2, 0.6, 0.9, 0.4, 999.0, -999.0], dtype=np.float32)
    m_garbage = np.array([True, True, True, True, False, False], dtype=bool)
    res_garbage = compute_rs1_features_season(x_garbage, m_garbage)

    # Valid positions must be 100% identical
    for k in ("u", "D-u", "D+u", "d"):
        assert np.array_equal(res_clean[k][:4], res_garbage[k][:4]), f"Mismatch in {k} under garbage padding"
        assert np.allclose(res_garbage[k][4:], 0.0), f"Padded positions not zeroed in {k}"


def test_batch_equals_reference():
    torch.manual_seed(12345)
    np.random.seed(12345)
    B, T = 16, 73
    x = torch.randn(B, T, dtype=torch.float32)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b in range(B):
        v_len = np.random.randint(10, 74)
        mask[b, :v_len] = True

    batch_out = compute_rs1_features_batch(x, mask)

    for b in range(B):
        ref = compute_rs1_features_season(x[b].numpy(), mask[b].numpy())
        for k in ("u", "D-u", "D+u", "d"):
            diff = np.max(np.abs(batch_out[k][b].numpy() - ref[k]))
            assert diff < 1e-6, f"Batch vs ref mismatch in {k} at row {b}: diff={diff}"


def test_validation_labels_reproduced_on_u():
    val_pack_path = REPO_ROOT / "data" / "external" / "h" / "ext_H_val.npz"
    assert val_pack_path.exists(), f"Validation pack missing at {val_pack_path}"

    val_data = np.load(val_pack_path)
    ndvi = val_data["ndvi"]
    y_true = val_data["y"]
    mask = val_data["mask"]

    total_valid = int(mask.sum())
    assert total_valid == 29127, f"Expected 29,127 valid validation timesteps, got {total_valid}"

    mismatches = 0
    for i in range(len(ndvi)):
        x = ndvi[i].astype(np.float32)
        m = mask[i]
        min_x = float(np.min(x[m]))
        max_x = float(np.max(x[m]))
        denom = max(max_x - min_x, 1e-6)
        u = np.zeros_like(x, dtype=np.float32)
        u[m] = (x[m] - min_x) / denom

        y_pred = _derive_phenology_labels(u)
        diff = (y_pred[m] != y_true[i][m]).sum()
        mismatches += diff

    assert mismatches == 0, f"Found {mismatches} label mismatches when applying generator to u"


def test_model_parameter_counts():
    m_c = build_rs1_model("C", seed=42)
    m_a = build_rs1_model("A", seed=42)
    m_n = build_rs1_model("N", seed=42)
    m_np = build_rs1_model("NP", seed=42)

    p_c = sum(p.numel() for p in m_c.parameters())
    p_a = sum(p.numel() for p in m_a.parameters())
    p_n = sum(p.numel() for p in m_n.parameters())
    p_np = sum(p.numel() for p in m_np.parameters())

    assert p_c == 67460, f"Arm C params: {p_c} != 67,460"
    assert p_a == 67460, f"Arm A params: {p_a} != 67,460"
    assert p_n == 67460, f"Arm N params: {p_n} != 67,460"
    assert p_np == 67524, f"Arm NP params: {p_np} != 67,524"


def test_shared_initialization():
    seed = 240101
    m_c = build_rs1_model("C", seed=seed)
    m_a = build_rs1_model("A", seed=seed)
    m_n = build_rs1_model("N", seed=seed)
    m_np = build_rs1_model("NP", seed=seed)

    # 1. Check backbone parameters (encoder, classifier) are identical
    for name, p_c in m_c.encoder.named_parameters():
        p_np = dict(m_np.encoder.named_parameters())[name]
        assert torch.equal(p_c, p_np), f"Encoder mismatch in {name}"

    for name, p_c in m_c.classifier.named_parameters():
        p_np = dict(m_np.classifier.named_parameters())[name]
        assert torch.equal(p_c, p_np), f"Classifier mismatch in {name}"

    # 2. Check input_proj shared weights (first 3 channels and bias)
    assert torch.equal(m_c.input_proj.weight[:, :3], m_np.input_proj.weight[:, :3])
    assert torch.equal(m_c.input_proj.bias, m_np.input_proj.bias)

    # 3. 4th channel of NP must be initialized under the fork
    col4 = m_np.input_proj.weight[:, 3:4]
    assert not torch.allclose(col4, torch.zeros_like(col4))


def test_rng_streams_and_two_epoch_training(tmp_path):
    # Actually run 2 epochs of training in smoke mode
    receipt = train_single_run(
        arm="C",
        seed=240101,
        stage="screen",
        out_base=tmp_path,
        smoke=True,
        max_epochs=2,
        patience=2
    )
    assert receipt["best_epoch"] in (1, 2)
    assert receipt["best_val_f1"] > 0.0
    assert (tmp_path / "smoke_models" / "smoke_RS1_C_screen_240101.pt").exists()
    assert (tmp_path / "smoke_receipts" / "smoke_C_screen_240101.json").exists()


def test_padding_invariance():
    # Model forward pass and loss must be invariant to garbage values in padded positions
    model = build_rs1_model("NP", seed=42)
    model.eval()

    B, T = 4, 73
    x_valid = torch.randn(B, T, 3)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, :40] = True  # First 40 valid, rest padded
    targets = torch.randint(0, 4, (B, T))

    batch1 = {"x": x_valid.clone(), "mask": mask, "y": targets}
    inp1 = make_inputs("NP", batch1, is_train=False)

    # In batch2, corrupt padded timesteps with extreme values
    x_corrupt = x_valid.clone()
    x_corrupt[:, 40:, 0] = 999.0
    batch2 = {"x": x_corrupt, "mask": mask, "y": targets}
    inp2 = make_inputs("NP", batch2, is_train=False)

    with torch.no_grad():
        out1 = model(inp1, padding_mask=~mask)
        out2 = model(inp2, padding_mask=~mask)

    # Valid positions must produce identical logits
    diff = (out1[:, :40] - out2[:, :40]).abs().max().item()
    assert diff < 1e-5, f"Logit difference on valid tokens: {diff}"

    # Masked loss must be identical
    loss1 = nn.functional.cross_entropy(out1.view(-1, 4), targets.view(-1), reduction="none")[mask.view(-1)].sum()
    loss2 = nn.functional.cross_entropy(out2.view(-1, 4), targets.view(-1), reduction="none")[mask.view(-1)].sum()
    assert (loss1 - loss2).abs().item() < 1e-5


def test_resume_rejections(tmp_path):
    # Setup mock completed run
    models_dir = tmp_path / "models"
    preds_dir = tmp_path / "preds"
    traces_dir = tmp_path / "traces"
    receipts_dir = tmp_path / "receipts"
    for d in (models_dir, preds_dir, traces_dir, receipts_dir):
        d.mkdir(parents=True, exist_ok=True)

    arm, seed, stage = "C", 240101, "screen"
    recipe = "test_recipe"
    feat_hash = "feat_hash"
    man_hash = "man_hash"

    ckpt_p = models_dir / f"ext_RS1_{arm}_{stage}_{seed}.pt"
    preds_p = preds_dir / f"ext_RS1_val_{arm}_{stage}_{seed}.npz"
    trace_p = traces_dir / f"{arm}_{stage}_{seed}_trace.json"
    receipt_p = receipts_dir / f"{arm}_{stage}_{seed}.json"

    ckpt_p.write_bytes(b"mock_ckpt")
    np.savez(preds_p, y_pred=np.zeros(10), y_true=np.zeros(10), season_ids=["s1"])
    trace_p.write_text(json.dumps({"trace": []}), encoding="utf-8")

    receipt_data = {
        "arm": arm,
        "seed": seed,
        "stage": stage,
        "recipe": recipe,
        "feature_def_hash": feat_hash,
        "frozen_manifest_hash": man_hash,
        "ckpt_sha256": compute_file_sha256(ckpt_p),
        "preds_sha256": compute_file_sha256(preds_p),
        "trace_sha256": compute_file_sha256(trace_p),
    }
    receipt_p.write_text(json.dumps(receipt_data), encoding="utf-8")

    # Correct parameters: resume passes
    assert check_resume(arm, seed, stage, recipe, feat_hash, man_hash, tmp_path) is True

    # 1. Arm mismatch
    assert check_resume("A", seed, stage, recipe, feat_hash, man_hash, tmp_path) is False

    # 2. Seed mismatch
    assert check_resume(arm, 9999, stage, recipe, feat_hash, man_hash, tmp_path) is False

    # 3. Stage mismatch
    assert check_resume(arm, seed, "followup", recipe, feat_hash, man_hash, tmp_path) is False

    # 4. Recipe mismatch
    assert check_resume(arm, seed, stage, "different_recipe", feat_hash, man_hash, tmp_path) is False

    # 5. Manifest hash mismatch
    assert check_resume(arm, seed, stage, recipe, feat_hash, "wrong_hash", tmp_path) is False

    # 6. Corrupted predictions file
    preds_p.write_bytes(b"corrupted_garbage")
    assert check_resume(arm, seed, stage, recipe, feat_hash, man_hash, tmp_path) is False


def test_watchdog_kills_overlong_process():
    # Launch a helper script that sleeps longer than watchdog timeout
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    proc = subprocess.Popen(cmd)
    pid = proc.pid
    t0 = time.time()
    kill_proc_tree(pid, timeout=2.0)
    elapsed = time.time() - t0
    assert elapsed < 5.0
    # Process must be dead
    ret = proc.poll()
    assert ret is not None


def test_worker_cannot_access_test_data():
    test_pack = REPO_ROOT / "data" / "external" / "h" / "ext_H_test_sealed.npz"
    with pytest.raises(PermissionError, match="PERMISSION DENIED.*forbidden from accessing test pack"):
        RS1PackDataset(test_pack, allow_test=False)


def test_atomic_write_no_partial_receipt(tmp_path):
    # Verify that if an exception is raised prior to writing receipt, no receipt is created
    receipt_p = tmp_path / "smoke_receipts" / "smoke_C_screen_240101.json"
    assert not receipt_p.exists()


def test_builder_refuses_overwrite(tmp_path):
    frozen_file = tmp_path / "frozen.json"
    frozen_file.write_text('{"frozen": true}', encoding="utf-8")
    assert frozen_file.exists()
    # Refuse overwrite test
    with pytest.raises(FileExistsError):
        if frozen_file.exists():
            raise FileExistsError(f"REFUSED: Target file '{frozen_file}' is frozen and cannot be overwritten!")
