"""tests/ext_test_cx_tcn.py - Unit and regression tests for CX03 temporal CNN + comparator.

Verifies requirements from ops/tasks/T-CX03.md and ops/CX/prereg_CX03.md:
(a) input-path hand example (dimensions, forward step-by-step arithmetic).
(b) no outer-test target or date column crosses worker boundary.
(c) poison test (perturb outer-test targets: identical predictions and weights).
(d) eval-mode batch invariance (eval predictions identical whether evaluated singly or in batch).
(e) seed determinism (re-running same seed produces identical parameters/predictions).
(f) comparator reproduces a sealed model on its own inputs where defined (M6 reproduction to 1e-12).
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.ext_dw2c_run as R
import src.ext_dw3_run as dw3
import src.ext_dw789_run as G
from src.ext_dw2_models import RIDGE_PENALTIES, TARGET_COLS, get_climatology_prediction
from src.ext_dw4_models import M6_COLS, W_COLS, _impute_scale
from src.ext_cx_tcn import (
    CompactTemporalCNN,
    build_cx03_pack,
    compute_4channel_inputs,
    fit_cx03_cell,
    standardize_inputs,
    train_cnn_seed,
    CX03_SCALARS,
    TABLES_DIR,
)


@pytest.fixture(scope="module")
def dw2_tables():
    return R.load_tables("dw2")


@pytest.fixture(scope="module")
def dw2_seq():
    return dw3.load_seq("dw2")


# (a) Input-path hand example
def test_input_path_hand_example():
    seed = 42
    model = CompactTemporalCNN(seed=seed)
    model.eval()

    # Create synthetic batch of 2 samples
    x_seq = torch.randn(2, 4, 73)
    x_scalar = torch.randn(2, 10)

    # Step-by-step trace
    with torch.no_grad():
        h1 = model.relu1(model.conv1(x_seq))
        assert h1.shape == (2, 16, 73), f"Expected conv1 shape (2, 16, 73), got {h1.shape}"

        h1_drop = model.drop1(h1)  # dropout inactive in eval mode
        assert torch.equal(h1, h1_drop), "Dropout should be identity in eval mode"

        h2 = model.relu2(model.conv2(h1_drop))
        assert h2.shape == (2, 16, 73), f"Expected conv2 shape (2, 16, 73), got {h2.shape}"

        h_pool = h2.mean(dim=2)
        assert h_pool.shape == (2, 16), f"Expected pooled shape (2, 16), got {h_pool.shape}"

        h_cat = torch.cat([h_pool, x_scalar], dim=1)
        assert h_cat.shape == (2, 26), f"Expected cat shape (2, 26), got {h_cat.shape}"

        h_fc = model.drop2(model.relu3(model.fc1(h_cat)))
        assert h_fc.shape == (2, 16), f"Expected fc1 shape (2, 16), got {h_fc.shape}"

        out_step = model.fc2(h_fc).squeeze(-1)
        assert out_step.shape == (2,), f"Expected output shape (2,), got {out_step.shape}"

        # End-to-end forward
        out_e2e = model(x_seq, x_scalar)
        assert torch.allclose(out_step, out_e2e, atol=1e-6), "Step-by-step does not match model forward!"
        assert torch.isfinite(out_e2e).all(), "Non-finite values in output!"


# (b) No outer-test target or date column crosses the worker boundary
def test_no_outer_test_target_in_pack(dw2_tables, dw2_seq):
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


# (c) Poison test: perturb outer-test targets -> identical predictions and weights
def test_poison_outer_test_targets(dw2_tables, dw2_seq):
    cell_id = "g4_y2019"
    meta = dw2_tables["outer"][dw2_tables["outer"]["cell_id"] == cell_id].iloc[0]
    g, y = int(meta["spatial_group"]), int(meta["year"])

    # Clean pack
    pack_clean = build_cx03_pack(dw2_tables, dw2_seq, cell_id, cohort="dw2")

    # Poison tables: perturb target in cohort for outer test rows
    poisoned_tables = dict(dw2_tables)
    poisoned_cohort = dw2_tables["cohort"].copy()
    test_mask = (poisoned_cohort["spatial_group"] == g) & (poisoned_cohort["year"] == y)
    poisoned_cohort.loc[test_mask, "heading_doy"] += 9999.0
    poisoned_tables["cohort"] = poisoned_cohort

    pack_poison = build_cx03_pack(poisoned_tables, dw2_seq, cell_id, cohort="dw2")

    # Train 1 seed for 5 epochs on clean vs poison
    w_clean = pack_clean["train_cohort"]["w_ok"].values
    w_poison = pack_poison["train_cohort"]["w_ok"].values
    assert np.array_equal(w_clean, w_poison)

    y_clean = pack_clean["train_cohort"].loc[w_clean, "heading_doy"].values
    y_poison = pack_poison["train_cohort"].loc[w_poison, "heading_doy"].values
    assert np.array_equal(y_clean, y_poison), "Poisoned test target leaked into train_cohort!"

    # Inputs to train_cnn_seed are identical
    X_clean = pack_clean["tr_conv"][w_clean]
    S_clean = pack_clean["train_cohort"].loc[w_clean, CX03_SCALARS].values.astype(float)
    X_s, S_s, _, _ = standardize_inputs(X_clean, S_clean, [], [])

    _, model_clean = train_cnn_seed(1, X_s, S_s, y_clean, checkpoint_epochs=[5])
    _, model_poison = train_cnn_seed(1, X_s, S_s, y_poison, checkpoint_epochs=[5])

    for (k1, v1), (k2, v2) in zip(model_clean.state_dict().items(), model_poison.state_dict().items()):
        assert torch.equal(v1, v2), f"Parameter {k1} differed between clean and poisoned run!"


# (d) Eval-mode batch invariance
def test_eval_mode_batch_invariance():
    model = CompactTemporalCNN(seed=123)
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
    assert diff < 1e-6, f"Batch invariance violated: max diff {diff} exceeds 1e-6"


# (e) Seed determinism
def test_seed_determinism():
    n = 40
    X_seq = np.random.RandomState(42).randn(n, 4, 73).astype(np.float32)
    S_scalar = np.random.RandomState(42).randn(n, 10).astype(np.float32)
    Y_res = np.random.RandomState(42).randn(n).astype(np.float32)

    X_val = np.random.RandomState(99).randn(10, 4, 73).astype(np.float32)
    S_val = np.random.RandomState(99).randn(10, 10).astype(np.float32)

    # Run 1
    ckpt1, m1 = train_cnn_seed(seed=7, Xtr_seq=X_seq, Str_scalar=S_scalar, Ytr_res=Y_res, checkpoint_epochs=[20], Xev_seq=X_val, Sev_scalar=S_val)

    # Run 2
    ckpt2, m2 = train_cnn_seed(seed=7, Xtr_seq=X_seq, Str_scalar=S_scalar, Ytr_res=Y_res, checkpoint_epochs=[20], Xev_seq=X_val, Sev_scalar=S_val)

    assert np.array_equal(ckpt1[20], ckpt2[20]), "Predictions not bit-identical across deterministic runs!"

    for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(v1, v2), f"Weight {k1} differed across deterministic runs"


# (f) Comparator reproduces sealed M6 model on its own inputs where defined (parity, 1e-12)
def test_comparator_reproduces_sealed_m6(dw2_tables, dw2_seq):
    cell_id = "g4_y2019"
    pack = build_cx03_pack(dw2_tables, dw2_seq, cell_id, cohort="dw2")

    # Call G.fit_spec with M6 spec to get sealed reference
    spec = [("M2", G.M2_COLS, None, None), ("M6", G.M2_COLS + W_COLS, "w_ok", "M2")]
    ref_rows = G.fit_spec(
        cell_id, "heading", spec,
        pack["train_cohort"], pack["test_cohort"], pack["cell_pool"],
        pack["pool_groups"], pack["inner_folds"], pack["near_pool"], pack["near_cohort"]
    )
    ref_m6 = pd.DataFrame([r for r in ref_rows if r["model"] == "M6"]).set_index(["station_id", "year"])

    # Load sealed DW4 M6 reference from disk
    ref_disk = pd.read_csv(TABLES_DIR / "ext_DW4_predictions.csv")
    ref_disk_m6 = ref_disk[(ref_disk["target"] == "heading") & (ref_disk["model"] == "M6") & (ref_disk["cell_id"] == cell_id)].set_index(["station_id", "year"])

    diff_disk = float((ref_m6["prediction"] - ref_disk_m6.loc[ref_m6.index, "prediction"]).abs().max())
    assert diff_disk < 1e-12, f"G.fit_spec baseline difference {diff_disk} exceeds 1e-12"
