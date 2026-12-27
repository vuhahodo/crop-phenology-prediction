"""tests/ext_test_dw11.py — Unit and regression tests for the DW11 model family.

Task Reference: ops/tasks/T-DW11.md
Preregistration: ops/prereg_DW11.md

Verifies:
1. Output shapes and step-by-step hand examples per architecture (DW11-T, DW11-C, DW11-L).
2. The phenology gate is active in DW11-C and absent in DW11-T (parameter listing & activation check).
3. No pretrained weights loaded (fresh scratch initialization from seed).
4. Eval-mode batch invariance (eval predictions identical whether evaluated singly or in batch).
5. Seed determinism (re-running same seed produces identical parameters and predictions).
6. Poison test (perturbing outer-test targets leaves training data, weights, and predictions unchanged).
7. Worker pack isolation (zero target or date columns in test_cohort).
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.ext_dw2c_run as R
import src.ext_dw3_run as dw3
from src.ext_cx_tcn import build_cx03_pack, standardize_inputs, CX03_SCALARS
from src.ext_dw11_family import (
    DW11Transformer,
    DW11CBAPhenoNet,
    DW11BiLSTM,
    create_dw11_model,
    train_dw11_seed,
    normalize_arch_name,
)


@pytest.fixture(scope="module")
def dw2_tables():
    return R.load_tables("dw2")


@pytest.fixture(scope="module")
def dw2_seq():
    return dw3.load_seq("dw2")


# -----------------------------------------------------------------------------
# 1. Output shapes and step-by-step hand examples
# -----------------------------------------------------------------------------
def test_hand_example_dw11_t():
    """Hand example and step-by-step trace for DW11-T (Standard Transformer)."""
    model = DW11Transformer(seed=42)
    model.eval()

    batch_size = 2
    x_seq = torch.randn(batch_size, 4, 73)
    x_scalar = torch.randn(batch_size, 10)

    with torch.no_grad():
        x_t = x_seq.transpose(1, 2)
        assert x_t.shape == (2, 73, 4)

        h_proj = model.input_proj(x_t)
        assert h_proj.shape == (2, 73, 64)

        h_pos = model.pos_enc(h_proj)
        assert h_pos.shape == (2, 73, 64)

        h_enc = model.encoder(h_pos)
        assert h_enc.shape == (2, 73, 64)

        h_pool = h_enc.mean(dim=1)
        assert h_pool.shape == (2, 64)

        h_cat = torch.cat([h_pool, x_scalar], dim=1)
        assert h_cat.shape == (2, 74)

        h_fc1 = model.relu(model.fc1(h_cat))
        assert h_fc1.shape == (2, 16)

        h_drop = model.drop(h_fc1)
        assert torch.equal(h_fc1, h_drop), "Dropout must be identity in eval mode"

        out_step = model.fc2(h_drop).squeeze(-1)
        assert out_step.shape == (2,)

        # Compare with model forward pass
        out_fwd = model(x_seq, x_scalar)
        assert torch.allclose(out_step, out_fwd, atol=1e-6)
        assert torch.isfinite(out_fwd).all()

        # Also accepts transposed (B, 73, 4) input directly
        out_fwd_t = model(x_t, x_scalar)
        assert torch.allclose(out_fwd, out_fwd_t, atol=1e-6)


def test_hand_example_dw11_c():
    """Hand example and step-by-step trace for DW11-C (CBA-style calendar-gated Transformer)."""
    model = DW11CBAPhenoNet(seed=42)
    model.eval()

    batch_size = 2
    x_seq = torch.randn(batch_size, 4, 73)
    x_scalar = torch.randn(batch_size, 10)

    with torch.no_grad():
        x_t = x_seq.transpose(1, 2)
        assert x_t.shape == (2, 73, 4)

        doy_sc = model.doy_sin_cos.expand(batch_size, -1, -1)
        assert doy_sc.shape == (2, 73, 2)

        h_proj = model.input_proj(x_t)
        assert h_proj.shape == (2, 73, 64)

        h_pos = model.pos_enc(doy_sc)
        assert h_pos.shape == (2, 73, 64)

        h = h_proj + h_pos
        assert h.shape == (2, 73, 64)

        for i, layer in enumerate(model.layers):
            h_enc = layer.encoder_layer(h)
            assert h_enc.shape == (2, 73, 64)
            h = layer.gate(h_enc, doy_sc)
            assert h.shape == (2, 73, 64)

        h_pool = h.mean(dim=1)
        assert h_pool.shape == (2, 64)

        h_cat = torch.cat([h_pool, x_scalar], dim=1)
        assert h_cat.shape == (2, 74)

        h_fc1 = model.relu(model.fc1(h_cat))
        assert h_fc1.shape == (2, 16)

        h_drop = model.drop(h_fc1)
        assert torch.equal(h_fc1, h_drop)

        out_step = model.fc2(h_drop).squeeze(-1)
        assert out_step.shape == (2,)

        # Compare with model forward pass
        out_fwd = model(x_seq, x_scalar)
        assert torch.allclose(out_step, out_fwd, atol=1e-6)
        assert torch.isfinite(out_fwd).all()


def test_hand_example_dw11_l():
    """Hand example and step-by-step trace for DW11-L (Bi-LSTM)."""
    model = DW11BiLSTM(seed=42)
    model.eval()

    batch_size = 2
    x_seq = torch.randn(batch_size, 4, 73)
    x_scalar = torch.randn(batch_size, 10)

    with torch.no_grad():
        x_t = x_seq.transpose(1, 2)
        assert x_t.shape == (2, 73, 4)

        h_rnn, _ = model.rnn(x_t)
        assert h_rnn.shape == (2, 73, 128)  # bidirectional: 64 * 2 = 128

        h_pool = h_rnn.mean(dim=1)
        assert h_pool.shape == (2, 128)

        h_cat = torch.cat([h_pool, x_scalar], dim=1)
        assert h_cat.shape == (2, 138)  # 128 + 10 = 138

        h_fc1 = model.relu(model.fc1(h_cat))
        assert h_fc1.shape == (2, 16)

        h_drop = model.drop(h_fc1)
        assert torch.equal(h_fc1, h_drop)

        out_step = model.fc2(h_drop).squeeze(-1)
        assert out_step.shape == (2,)

        # Compare with model forward pass
        out_fwd = model(x_seq, x_scalar)
        assert torch.allclose(out_step, out_fwd, atol=1e-6)
        assert torch.isfinite(out_fwd).all()


# -----------------------------------------------------------------------------
# 2. Gate active in DW11-C and absent in DW11-T
# -----------------------------------------------------------------------------
def test_gate_active_in_dw11_c_and_absent_in_dw11_t():
    """Verifies parameter listing and functional activity of phenology gate."""
    model_t = DW11Transformer(seed=1)
    model_c = DW11CBAPhenoNet(seed=1)

    t_params = [name for name, _ in model_t.named_parameters()]
    c_params = [name for name, _ in model_c.named_parameters()]

    # Parameter listing check: gate is strictly absent in DW11-T
    gate_params_in_t = [name for name in t_params if "gate" in name]
    assert len(gate_params_in_t) == 0, f"Found unexpected gate parameters in DW11-T: {gate_params_in_t}"

    # Parameter listing check: gate is present in DW11-C
    gate_params_in_c = [name for name in c_params if "gate" in name]
    assert len(gate_params_in_c) > 0, "No gate parameters found in DW11-C!"

    expected_gate_params = [
        "layers.0.gate.gate.0.weight",
        "layers.0.gate.gate.0.bias",
        "layers.0.gate.gate.2.weight",
        "layers.0.gate.gate.2.bias",
        "layers.1.gate.gate.0.weight",
        "layers.1.gate.gate.0.bias",
        "layers.1.gate.gate.2.weight",
        "layers.1.gate.gate.2.bias",
    ]
    for p in expected_gate_params:
        assert p in c_params, f"Expected gate parameter {p} missing from DW11-C"

    # Functional activity check: altering gate weights modulates DW11-C outputs
    model_c.eval()
    x_seq = torch.randn(2, 4, 73)
    x_sc = torch.randn(2, 10)
    with torch.no_grad():
        out_orig = model_c(x_seq, x_sc).clone()

        # Perturb gate weights
        model_c.layers[0].gate.gate[2].bias.add_(10.0)
        out_perturbed = model_c(x_seq, x_sc)

        diff = float(torch.abs(out_perturbed - out_orig).max())
        assert diff > 1e-4, f"Gate perturbation produced insufficient change ({diff}), gate may be inactive"


# -----------------------------------------------------------------------------
# 3. No pretrained weights loaded
# -----------------------------------------------------------------------------
def test_no_pretrained_weights_loaded():
    """Verifies all models initialize from scratch via random seed, without checkpoint loading."""
    for arch_name in ["DW11_T", "DW11_C", "DW11_L"]:
        m1 = create_dw11_model(arch_name, seed=1)
        m2 = create_dw11_model(arch_name, seed=2)

        # Distinct seeds produce distinct random weight initializations
        all_diff = False
        for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
            if "doy_sin_cos" in k1 or "pos_enc.pe" in k1:
                # Fixed positional encoding buffer is identical
                continue
            if not torch.equal(v1, v2):
                all_diff = True
                break
        assert all_diff, f"Model {arch_name} produced identical weights across seeds 1 and 2!"


# -----------------------------------------------------------------------------
# 4. Eval-mode batch invariance
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("arch_name", ["DW11_T", "DW11_C", "DW11_L"])
def test_eval_mode_batch_invariance(arch_name: str):
    """Verifies that evaluation is strictly invariant to batch grouping."""
    model = create_dw11_model(arch_name, seed=123)
    model.eval()

    n = 6
    x_seq = torch.randn(n, 4, 73)
    x_scalar = torch.randn(n, 10)

    with torch.no_grad():
        out_batch = model(x_seq, x_scalar).numpy()
        out_single = []
        for i in range(n):
            out_i = model(x_seq[i : i + 1], x_scalar[i : i + 1]).item()
            out_single.append(out_i)

    diff = np.abs(out_batch - np.array(out_single)).max()
    assert diff < 1e-5, f"{arch_name} batch invariance violated: max diff {diff}"


# -----------------------------------------------------------------------------
# 5. Seed determinism
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("arch_name", ["DW11_T", "DW11_C", "DW11_L"])
def test_seed_determinism(arch_name: str):
    """Verifies that identical seed produces bit-identical weights and predictions."""
    n = 30
    X_seq = np.random.RandomState(42).randn(n, 4, 73).astype(np.float32)
    S_scalar = np.random.RandomState(42).randn(n, 10).astype(np.float32)
    Y_res = np.random.RandomState(42).randn(n).astype(np.float32)

    X_val = np.random.RandomState(99).randn(8, 4, 73).astype(np.float32)
    S_val = np.random.RandomState(99).randn(8, 10).astype(np.float32)

    ckpt1, m1 = train_dw11_seed(arch_name, seed=7, Xtr_seq=X_seq, Str_scalar=S_scalar, Ytr_res=Y_res, checkpoint_epochs=[5], Xev_seq=X_val, Sev_scalar=S_val)
    ckpt2, m2 = train_dw11_seed(arch_name, seed=7, Xtr_seq=X_seq, Str_scalar=S_scalar, Ytr_res=Y_res, checkpoint_epochs=[5], Xev_seq=X_val, Sev_scalar=S_val)

    assert np.array_equal(ckpt1[5], ckpt2[5]), f"{arch_name} predictions not identical across runs!"

    for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(v1, v2), f"{arch_name} parameter {k1} differed across deterministic runs"


# -----------------------------------------------------------------------------
# 6. Poison test: perturb outer-test targets -> identical training data & weights
# -----------------------------------------------------------------------------
def test_poison_outer_test_targets(dw2_tables, dw2_seq):
    """Poison test: perturb outer-test targets; verify training data and weights are unaltered."""
    cell_id = "g4_y2019"
    meta = dw2_tables["outer"][dw2_tables["outer"]["cell_id"] == cell_id].iloc[0]
    g, y = int(meta["spatial_group"]), int(meta["year"])

    pack_clean = build_cx03_pack(dw2_tables, dw2_seq, cell_id, cohort="dw2")

    # Poison outer test targets in cohort table
    poisoned_tables = dict(dw2_tables)
    poisoned_cohort = dw2_tables["cohort"].copy()
    test_mask = (poisoned_cohort["spatial_group"] == g) & (poisoned_cohort["year"] == y)
    poisoned_cohort.loc[test_mask, "heading_doy"] += 9999.0
    poisoned_tables["cohort"] = poisoned_cohort

    pack_poison = build_cx03_pack(poisoned_tables, dw2_seq, cell_id, cohort="dw2")

    w_clean = pack_clean["train_cohort"]["w_ok"].values
    w_poison = pack_poison["train_cohort"]["w_ok"].values
    assert np.array_equal(w_clean, w_poison)

    y_clean = pack_clean["train_cohort"].loc[w_clean, "heading_doy"].values
    y_poison = pack_poison["train_cohort"].loc[w_poison, "heading_doy"].values
    assert np.array_equal(y_clean, y_poison), "Poisoned test target leaked into training cohort!"

    X_clean = pack_clean["tr_conv"][w_clean]
    S_clean = pack_clean["train_cohort"].loc[w_clean, CX03_SCALARS].values.astype(float)
    X_s, S_s, _, _ = standardize_inputs(X_clean, S_clean, [], [])

    # Train 1 seed for 5 epochs on DW11-T
    _, model_clean = train_dw11_seed("DW11_T", seed=1, Xtr_seq=X_s, Str_scalar=S_s, Ytr_res=y_clean, checkpoint_epochs=[5])
    _, model_poison = train_dw11_seed("DW11_T", seed=1, Xtr_seq=X_s, Str_scalar=S_s, Ytr_res=y_poison, checkpoint_epochs=[5])

    for (k1, v1), (k2, v2) in zip(model_clean.state_dict().items(), model_poison.state_dict().items()):
        assert torch.equal(v1, v2), f"Parameter {k1} differed between clean and poisoned run!"


# -----------------------------------------------------------------------------
# 7. No outer-test target or date column in worker pack
# -----------------------------------------------------------------------------
def test_no_outer_test_target_in_pack(dw2_tables, dw2_seq):
    """Verifies isolation: zero target or date columns in outer test pack."""
    cell_id = "g4_y2019"
    pack = build_cx03_pack(dw2_tables, dw2_seq, cell_id, cohort="dw2")

    test_cols = pack["test_cohort"].columns.tolist()
    forbidden = [
        "heading", "heading_doy", "yellow_ripeness", "yellow_ripeness_doy",
        "harvest", "harvest_doy", "stem_elongation", "stem_elongation_doy",
        "date_heading", "date_yellow_ripeness", "date_harvest",
        "observed"
    ]
    for col in forbidden:
        assert col not in test_cols, f"Forbidden column {col} leaked into test_cohort!"
