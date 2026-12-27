"""Tests for src/ext_dw3_run.py (sequence models S1/S2). Pipeline tests use the DW1 cohort cell g4_y2019 (already inspected); no DW2 score is computed."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.ext_dw2c_run as R  # noqa: E402
import src.ext_dw3_run as S  # noqa: E402

CELL = "g4_y2019"


@pytest.fixture(scope="module")
def ctx():
    tables = R.load_tables("dw1")
    return tables, S.load_seq("dw1")


def _job(tables, seq, model="S1", seed=1, inject="", tag="x"):
    pack = S.build_pack3(tables, seq, CELL, model, seed, "dw1", inject=inject)
    return pack, S.run_pack3(pack, f"dw3test_{tag}_{model}_{seed}")


@pytest.fixture(scope="module")
def base(ctx):
    pack, res = _job(*ctx, tag="base")
    assert res["status"] == "OK", res.get("error")
    return pack, res


def test_gate_blocks_dw2_without_go():
    if S.GO_FLAG.exists():
        pytest.skip("DW3 GO exists")
    with pytest.raises(RuntimeError):
        S.verify_go3("dw2")
    with pytest.raises(RuntimeError):
        S.run_all3("dw2", [], [1], 1)


def test_pack_boundary_no_targets_or_dates(base):
    pack, _ = base
    for c in pack["test_cohort"].columns:
        assert not c.startswith("date_") and c not in R.FORBIDDEN_TEST_COLS, c
        assert not (c.endswith("_doy") and c != "peak_doy"), c


def test_baseline_reconstruction_equals_sealed_m0(base):
    """prediction = outer M0 + 10 x residual: the M0 part must equal the sealed M0 predictions of the same cell."""
    _, res = base
    p = pd.DataFrame(res["predictions"])
    m0 = pd.read_csv(ROOT / "results" / "tables" / "ext_DW1c_predictions.csv")
    m0 = m0[(m0["cell_id"] == CELL) & (m0["model"] == "M0")]
    for e in S.ENDPOINTS:
        a = p[p["target"] == e].set_index(["station_id", "year"])["baseline_value"].sort_index()
        b = m0[m0["target"] == e].set_index(["station_id", "year"])["prediction"].sort_index()
        assert np.allclose(a.values, b.values, atol=1e-9)
    assert len(p) == 3 * p["station_id"].nunique() * p["year"].nunique() or len(p) % 3 == 0


def test_determinism(ctx, base):
    _, r2 = _job(*ctx, tag="again")
    a = pd.DataFrame(base[1]["predictions"]).sort_values(["station_id", "year", "target"])["prediction"].values
    b = pd.DataFrame(r2["predictions"]).sort_values(["station_id", "year", "target"])["prediction"].values
    assert np.array_equal(a, b)


def test_poison_excluded_pool_and_test_targets(ctx, base):
    tables, seq = ctx
    t = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in tables.items()}
    meta = t["outer"][t["outer"]["cell_id"] == CELL].iloc[0]
    y = int(meta["year"])
    permitted = set(map(int, str(meta["permitted_pool_station_ids"]).split(";")))
    ex = (t["pool"]["year"] == y) | (~t["pool"]["station_id"].isin(permitted))
    for c in ("heading_doy", "yellow_ripeness_doy", "harvest_doy"):
        t["pool"].loc[ex, c] = t["pool"].loc[ex, c] + 57.0
    tm = (t["cohort"]["spatial_group"] == int(meta["spatial_group"])) & (t["cohort"]["year"] == y)
    for c in ("heading_doy", "yellow_ripeness_doy", "harvest_doy"):
        t["cohort"].loc[tm, c] = t["cohort"].loc[tm, c] + 57
    _, r = _job(t, seq, tag="poison")
    a = pd.DataFrame(base[1]["predictions"]).sort_values(["station_id", "year", "target"])["prediction"].values
    b = pd.DataFrame(r["predictions"]).sort_values(["station_id", "year", "target"])["prediction"].values
    assert np.array_equal(a, b)


def test_s2_checkpoint_mapping_and_encoder_equality():
    import torch
    from src.models.transformer import NDVITransformer
    for seed in (1, 2, 3):
        path = ROOT / S.CKPT.format(seed=seed)
        assert path.exists() and path.name.endswith(f"24100{seed}.pt")
    net = S.make_model("S2", 1)
    sd = torch.load(ROOT / S.CKPT.format(seed=1), map_location="cpu")
    ref = NDVITransformer(in_channels=4, num_classes=4, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1)
    ref.load_state_dict(sd)
    ref.eval()
    net.eval()
    x = torch.randn(5, 73, 4)
    with torch.no_grad():
        h_ref = ref.encoder(ref.pos_enc(ref.input_proj(x)))
        h_net = net.encoder(net.pos_enc(net.input_proj(x)))
    assert torch.allclose(h_ref, h_net, atol=1e-6)
    s1 = S.make_model("S1", 1)
    assert not torch.allclose(s1.input_proj.weight, net.input_proj.weight)       # S1 is from scratch


def test_eval_mode_prediction_independent_of_batch_composition():
    import torch
    net = S.make_model("S1", 1)
    net.eval()
    x, s = torch.randn(6, 73, 4), torch.randn(6, 2)
    with torch.no_grad():
        full = net(x, s)
        single = torch.cat([net(x[i:i + 1], s[i:i + 1]) for i in range(6)])
    assert torch.allclose(full, single, atol=1e-5)
