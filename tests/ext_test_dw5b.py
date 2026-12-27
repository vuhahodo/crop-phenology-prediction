"""Tests for DW5 (src/ext_dw5_feats.py, ext_dw5_models.py, ext_dw5_run.py). Pipeline tests use the DW1 cohort cell g4_y2019 (already inspected); no DW2 score is computed."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.ext_dw5_feats as F  # noqa: E402
import src.ext_dw5_models as M  # noqa: E402
import src.ext_dw5_run as D5  # noqa: E402

CELL, TARGET = "g4_y2019", "heading"


@pytest.fixture(scope="module")
def tabs():
    return D5.load_tables5("dw1")


def _run(t, tag, target=TARGET):
    return D5.run_pack5(D5.build_pack5(t, CELL, target, cohort="dw1"), f"dw5test_{tag}")


@pytest.fixture(scope="module")
def base(tabs):
    out = _run(tabs, "base")
    assert out["status"] == "OK", out.get("error")
    return out


def test_gate_blocks_without_go():
    if D5.GO_FLAG.exists():
        pytest.skip("DW5 GO exists")
    with pytest.raises(RuntimeError):
        D5.verify_go5()
    with pytest.raises(RuntimeError):
        D5.run_all5()
    with pytest.raises(RuntimeError):
        D5.evaluate5()


def test_double_logistic_recovers_known_parameters_and_flags_failures():
    t = F.GRID
    p = np.array([0.15, 0.6, 0.12, 0.10, 95.0, 85.0])
    y = F.model(p, t) + np.random.default_rng(0).normal(0, 0.005, len(t))
    r = F.fit_row(y)
    assert r["k4_ok"] and abs(r["t1"] - 95.0) < 6 and abs(r["t2"] - 180.0) < 8 and abs(r["a"] - 0.15) < 0.05
    assert not F.fit_row(np.full(len(t), np.nan))["k4_ok"]                 # no data
    y7 = np.full(len(t), np.nan)
    y7[:7] = 0.3
    assert not F.fit_row(y7)["k4_ok"]                                      # fewer than 8 grid values
    flat = F.fit_row(np.full(len(t), 0.4))
    assert flat["k4_ok"] in (True, False)                                  # must not raise


def test_candidates_complete_and_fallback_chain(tabs):
    t = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in tabs.items()}
    meta = t["outer"][t["outer"]["cell_id"] == CELL].iloc[0]
    test_st = set(map(int, str(meta["test_station_ids"]).split(";")))
    w = t["weather"].copy()
    w.loc[w["station_id"].isin(test_st) & (w["year"] == int(meta["year"])), "w_ok"] = False
    t["weather"] = w
    dl = t["dl"].copy()
    dl.loc[dl["station_id"].isin(test_st) & (dl["year"] == int(meta["year"])), "k4_ok"] = False
    t["dl"] = dl
    out = _run(t, "fb")
    o = pd.DataFrame(out["predictions"])
    assert set(o["model"]) == set(M.CANDS)
    g = {m: o[o["model"] == m].set_index(["station_id", "year"])["prediction"] for m in M.CANDS}
    # all test rows lost both weather and the fit: K2 = K1, K3 = K1, K4 = K0, K5 = K4 = K0
    for a, b in (("K2", "K1"), ("K3", "K1"), ("K4", "K0"), ("K5", "K0")):
        assert np.allclose(g[a].sort_index().values, g[b].sort_index().values), (a, b)
    assert o[o["model"].isin(["K2", "K3", "K4", "K5"])]["fallback_used"].all()


def test_selector_picks_lowest_score_with_tie_order(base):
    meta = base["meta"]
    sc = meta["selector_score"]
    best = min(M.TIE_ORDER, key=lambda n: (round(sc[n], 12), M.TIE_ORDER.index(n)))
    assert meta["selected"] == best


def test_poison_excluded_pool_and_test_targets(tabs, base):
    t = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in tabs.items()}
    meta = t["outer"][t["outer"]["cell_id"] == CELL].iloc[0]
    y = int(meta["year"])
    permitted = set(map(int, str(meta["permitted_pool_station_ids"]).split(";")))
    ex = (t["pool"]["year"] == y) | (~t["pool"]["station_id"].isin(permitted))
    for c in ("heading_doy", "yellow_ripeness_doy", "harvest_doy"):
        t["pool"].loc[ex, c] = t["pool"].loc[ex, c] + 57.0
    tm = (t["cohort"]["spatial_group"] == int(meta["spatial_group"])) & (t["cohort"]["year"] == y)
    for c in ("heading_doy", "yellow_ripeness_doy", "harvest_doy"):
        t["cohort"].loc[tm, c] = t["cohort"].loc[tm, c] + 57
    out = _run(t, "poison")
    a = pd.DataFrame(out["predictions"]).sort_values(["model", "station_id", "year"])["prediction"].values
    b = pd.DataFrame(base["predictions"]).sort_values(["model", "station_id", "year"])["prediction"].values
    assert np.array_equal(a, b)
    assert out["meta"]["selected"] == base["meta"]["selected"]


def test_k3_is_deterministic(tabs, base):
    again = _run(tabs, "again")
    a = pd.DataFrame(again["predictions"]).sort_values(["model", "station_id", "year"])["prediction"].values
    b = pd.DataFrame(base["predictions"]).sort_values(["model", "station_id", "year"])["prediction"].values
    assert np.array_equal(a, b)
