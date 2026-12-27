"""Tests for the DW4 weather pipeline (src/ext_dw4_run.py, src/ext_dw4_models.py, src/ext_dw4_daily.py). Pipeline tests use the DW1 cohort
(already inspected; its stations are in the weather map). No DW2/DW4 score is computed."""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.ext_dw4_run as D  # noqa: E402
import src.ext_dw4_models as M  # noqa: E402

CELL, TARGET = "g0_y2018", "heading"


@pytest.fixture(scope="module")
def tabs():
    return D.load_tables4("dw1")


def _run(tabs, tag, inject="", cohort="dw1"):
    pack = D.build_pack4(tabs, CELL, TARGET, inject=inject, cohort=cohort)
    return pack, D.run_pack4(pack, f"dw4test_{tag}")


@pytest.fixture(scope="module")
def base(tabs):
    pack, out = _run(tabs, "base")
    assert out["status"] == "OK", out.get("error")
    return pack, out


def test_gate_blocks_dw4_without_go():
    if D.GO_FLAG.exists():
        pytest.skip("DW4 GO exists")
    with pytest.raises(RuntimeError):
        D.verify_go4()
    with pytest.raises(RuntimeError):
        D.run_all4()
    with pytest.raises(RuntimeError):
        D.evaluate4()


def test_pack_has_no_target_or_date_columns(base):
    pack, _ = base
    for c in pack["test_cohort"].columns:
        assert not c.startswith("date_") and c not in {"heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy", "observed"}, c
    assert {"w_ok"} <= set(pack["test_cohort"].columns)


def test_thermal_time_theta_hand_example():
    # two rows, constant 10 degC/day -> G(d) = 10 d; observed heading 100 -> theta around 1000 (first day G >= theta is DOY theta/10)
    g = {(1, 2018): np.cumsum(np.full(212, 10.0)), (2, 2019): np.cumsum(np.full(212, 10.0))}
    pool = pd.DataFrame({"station_id": [1, 2], "year": [2018, 2019], "heading_doy": [100.0, 100.0]})
    th = M.fit_theta(pool, g, {(1, 2018): 1.0, (2, 2019): 1.0})
    assert th == 995.0          # every theta in (990, 1000] crosses on DOY 100; ties -> smallest grid value
    # crossing day by searchsorted: G >= 995 first at index 99 -> DOY 100
    assert int(np.searchsorted(g[(1, 2018)], th, side="left")) + 1 == 100
    # weights: row 2 (obs 120) weighted 3x pulls theta towards 1200
    pool2 = pd.DataFrame({"station_id": [1, 2], "year": [2018, 2019], "heading_doy": [100.0, 120.0]})
    assert M.fit_theta(pool2, g, {(1, 2018): 1.0, (2, 2019): 3.0}) == 1195.0   # DOY 120 needs theta in (1190, 1200]
    # no crossing in DOY 1..212 for huge thetas is NaN-handled (theta grid stops at 1500; series max is 2120 so crossing exists)
    g_cold = {(1, 2018): np.cumsum(np.full(212, 1.0))}
    assert np.isnan(M.fit_theta(pool.iloc[:1], g_cold, {(1, 2018): 1.0})) or M.fit_theta(pool.iloc[:1], g_cold, {(1, 2018): 1.0}) <= 212.0


def test_poison_excluded_pool_test_targets_and_weather_of_excluded_rows(tabs, base):
    t = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in tabs.items()}
    meta = t["outer"][t["outer"]["cell_id"] == CELL].iloc[0]
    y = int(meta["year"])
    permitted = set(map(int, str(meta["permitted_pool_station_ids"]).split(";")))
    ex = (t["pool"]["year"] == y) | (~t["pool"]["station_id"].isin(permitted))
    for c in ("heading_doy", "yellow_ripeness_doy", "harvest_doy"):
        t["pool"].loc[ex, c] = t["pool"].loc[ex, c] + 57.0
    test_mask = (t["cohort"]["spatial_group"] == int(meta["spatial_group"])) & (t["cohort"]["year"] == y)
    for c in ("heading_doy", "yellow_ripeness_doy", "harvest_doy"):
        t["cohort"].loc[test_mask, c] = t["cohort"].loc[test_mask, c] + 57
    pack, out = _run(t, "poison")
    a = pd.DataFrame(out["predictions"]).sort_values(["station_id", "year", "model"])["prediction"].values
    b = pd.DataFrame(base[1]["predictions"]).sort_values(["station_id", "year", "model"])["prediction"].values
    assert np.array_equal(a, b)


def test_sensitivity_permitted_pool_row_changes_predictions(tabs, base):
    t = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in tabs.items()}
    meta = t["outer"][t["outer"]["cell_id"] == CELL].iloc[0]
    y = int(meta["year"])
    permitted = set(map(int, str(meta["permitted_pool_station_ids"]).split(";")))
    ok = (t["pool"]["year"] != y) & (t["pool"]["station_id"].isin(permitted)) & (~t["pool"]["is_pilot"])
    t["pool"].loc[ok, "heading_doy"] = t["pool"].loc[ok, "heading_doy"] + 20.0
    _, out = _run(t, "sens")
    a = pd.DataFrame(out["predictions"]).sort_values(["station_id", "year", "model"])["prediction"].values
    b = pd.DataFrame(base[1]["predictions"]).sort_values(["station_id", "year", "model"])["prediction"].values
    assert not np.array_equal(a, b)


def test_m1_m2_equal_the_dw2_library_and_models_complete(tabs, base):
    from src.ext_dw2_models import fit_and_predict_cell
    pack, out = base
    p = pack
    direct, *_ = fit_and_predict_cell(cell_id=CELL, target_name=TARGET, train_cohort=p["train_cohort"], test_cohort=p["test_cohort"][
        [c for c in p["test_cohort"].columns if c not in D.W_COLS + ["w_ok"]]], cell_pool=p["cell_pool"], pool_groups_df=p["pool_groups"],
        inner_folds_df=p["inner_folds"], near_pool_for_cohort=p["near_pool"], near_cohort_for_cohort=p["near_cohort"], cohort_coords=p["cohort_coords"])
    d = pd.DataFrame(direct)
    o = pd.DataFrame(out["predictions"])
    for m in ("M0", "M1", "M2"):
        a = d[d["model"] == m].sort_values(["station_id", "year"])["prediction"].values
        b = o[o["model"] == m].sort_values(["station_id", "year"])["prediction"].values
        assert np.allclose(a, b, atol=1e-9), m
    assert set(o["model"]) == {"M0", "M1", "M2", "M5", "M6", "M7"}


def test_missing_weather_rows_fall_back_to_m1_m2(tabs):
    t = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in tabs.items()}
    w = t["weather"].copy()
    meta = t["outer"][t["outer"]["cell_id"] == CELL].iloc[0]
    test_st = set(map(int, str(meta["test_station_ids"]).split(";")))
    w.loc[w["station_id"].isin(test_st) & (w["year"] == int(meta["year"])), "w_ok"] = False
    t["weather"] = w
    _, out = _run(t, "fb")
    o = pd.DataFrame(out["predictions"])
    for a, b in (("M5", "M1"), ("M6", "M2")):
        x = o[o["model"] == a].set_index(["station_id", "year"])
        y = o[o["model"] == b].set_index(["station_id", "year"])
        assert np.allclose(x["prediction"], y.loc[x.index, "prediction"]) and x["fallback_used"].all()


def test_weather_features_match_hand_computation():
    ser = pd.Series(np.arange(366, dtype=float) - 100.0, index=pd.date_range("2020-01-01", "2020-12-31"))   # leap year, from -100 degC
    import src.ext_dw4_daily as DD
    f = DD.year_features(ser.values, ser.index)
    # G(60): days 1..60 have TMK -100..-41 -> all negative -> 0 ; G(150): TMK = d-101 for d=1..150, positive from d=102: sum_{k=1..49} k = 1225
    assert f["G_60"] == 0.0 and f["G_150"] == 1225.0
    feb = ser[ser.index.month == 2].values                                                                 # 29 days in a leap year
    assert len(feb) == 29 and abs(f["tmk_mean_feb"] - feb.mean()) < 1e-12
    ser2 = ser.copy()
    ser2.iloc[10] = np.nan
    assert np.isnan(DD.year_features(ser2.values, ser2.index)["G_60"]) and not np.isnan(DD.year_features(ser2.values, ser2.index)["tmk_mean_mar"])
