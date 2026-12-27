"""Tests for src/ext_dw2c_run.py and src/ext_dw2c_eval.py (Claude's DW2C implementation). All pipeline tests use the DW1 cohort
(already inspected); no DW2 score is computed. The gate test skips when ops/DW2/GO.flag exists."""
import json
import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.ext_dw2c_run as R  # noqa: E402
import src.ext_dw2c_eval as E  # noqa: E402

CELL, TARGET = "g0_y2018", "heading"


@pytest.fixture(scope="module")
def dw1_tables():
    return R.load_tables("dw1")


@pytest.fixture(scope="module")
def baseline(dw1_tables):
    res = R.run_cell(CELL, TARGET, "dw1", tables=dw1_tables, tag_suffix="_base")
    assert res["status"] == "OK", res.get("error")
    return pd.DataFrame(res["predictions"]), res


def test_gate_blocks_every_dw2_entry_point(tmp_path):
    if R.GO_FLAG.exists():
        pytest.skip("GO.flag exists")
    with pytest.raises(RuntimeError):
        R.run_cell("g0_y2018", "heading", "dw2")
    with pytest.raises(RuntimeError):
        R.run_all("dw2")
    with pytest.raises(RuntimeError):
        R.verify_go("dw2")
    r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw2c_run.py"), "--run", "--cohort", "dw2", "--cell", "g0_y2018", "--target", "heading"],
                       cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode != 0 and "blocked" in (r.stderr + r.stdout).lower()
    pk = R.build_pack(R.load_tables("dw1"), CELL, TARGET, "dw1")
    pk["header"]["cohort"] = "dw2"
    pk["header"]["go_sha"] = "sha256:forged"
    pp = tmp_path / "forged.pkl"
    pickle.dump(pk, open(pp, "wb"))
    r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw2c_run.py"), "--worker", str(pp), str(tmp_path / "o.json")],
                       cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode != 0 and "GO gate" in r.stderr


def test_legacy_settings_rejected_for_dw2():
    with pytest.raises(ValueError):
        R.check_settings("dw2", "mean_of_folds", "strict")
    with pytest.raises(ValueError):
        R.check_settings("dw2", "pooled", "legacy")
    R.check_settings("dw1", "pooled", "strict")
    for args in (["--rule", "mean_of_folds"], ["--isolation", "legacy"]):
        r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw2c_run.py"), "--run", "--cohort", "dw2"] + args,
                           cwd=str(ROOT), capture_output=True, text=True)
        assert r.returncode != 0


def test_pack_and_sandbox_boundary(dw1_tables, tmp_path):
    pack = R.build_pack(dw1_tables, CELL, TARGET, "dw1")
    for c in pack["test_cohort"].columns:
        assert c not in R.FORBIDDEN_TEST_COLS and not c.startswith("date_") and not (c.endswith("_doy") and c != "peak_doy"), c
    meta = dw1_tables["outer"][dw1_tables["outer"]["cell_id"] == CELL].iloc[0]
    assert (pack["cell_pool"]["year"] != int(meta["year"])).all()
    pp, op = tmp_path / "p.pkl", tmp_path / "o.json"
    pickle.dump(pack, open(pp, "wb"))
    r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw2c_run.py"), "--selftest-sandbox", str(pp), str(op)],
                       cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    res = json.loads(op.read_text())
    assert res["results/tables/ext_DW2_cohort.csv"] == "denied"
    assert res["results/tables/ext_DW1_cohort.csv"] == "denied"
    assert res["data/external/dwd/dw2_sample.csv"] == "denied"


def test_pipeline_equals_library_call(dw1_tables, baseline):
    from src.ext_dw2_models import fit_and_predict_cell
    p = R.build_pack(dw1_tables, CELL, TARGET, "dw1")
    direct, *_ = fit_and_predict_cell(cell_id=CELL, target_name=TARGET, train_cohort=p["train_cohort"], test_cohort=p["test_cohort"],
                                      cell_pool=p["cell_pool"], pool_groups_df=p["pool_groups"], inner_folds_df=p["inner_folds"],
                                      near_pool_for_cohort=p["near_pool"], near_cohort_for_cohort=p["near_cohort"], cohort_coords=p["cohort_coords"])
    a = pd.DataFrame(direct).sort_values(["station_id", "year", "model"]).reset_index(drop=True)
    b = baseline[0].sort_values(["station_id", "year", "model"]).reset_index(drop=True)
    assert np.array_equal(a["prediction"].values, b["prediction"].values)


def test_poison_excluded_pool_and_test_targets_leave_predictions_unchanged(dw1_tables, baseline):
    t = {k: v.copy() for k, v in dw1_tables.items()}
    meta = t["outer"][t["outer"]["cell_id"] == CELL].iloc[0]
    y = int(meta["year"])
    permitted = set(map(int, str(meta["permitted_pool_station_ids"]).split(";")))
    ex = (t["pool"]["year"] == y) | (~t["pool"]["station_id"].isin(permitted))
    assert ex.sum() > 0
    for c in ("heading_doy", "yellow_ripeness_doy", "harvest_doy"):
        t["pool"].loc[ex, c] = t["pool"].loc[ex, c] + 57.0
    test_mask = (t["cohort"]["spatial_group"] == int(meta["spatial_group"])) & (t["cohort"]["year"] == y)
    for c in ("heading_doy", "yellow_ripeness_doy", "harvest_doy"):
        t["cohort"].loc[test_mask, c] = t["cohort"].loc[test_mask, c] + 57
    res = R.run_cell(CELL, TARGET, "dw1", tables=t, tag_suffix="_poison")
    assert res["status"] == "OK"
    a = pd.DataFrame(res["predictions"]).sort_values(["station_id", "year", "model"]).reset_index(drop=True)
    b = baseline[0].sort_values(["station_id", "year", "model"]).reset_index(drop=True)
    assert np.array_equal(a["prediction"].values, b["prediction"].values), "predictions changed after poisoning excluded data"
    sa = pd.DataFrame(res["penalty_scores"])[["model", "penalty", "fold_id", "val_mae"]].reset_index(drop=True)
    sb = pd.DataFrame(baseline[1]["penalty_scores"])[["model", "penalty", "fold_id", "val_mae"]].reset_index(drop=True)
    assert sa.equals(sb)


def test_sensitivity_permitted_pool_row_changes_predictions(dw1_tables, baseline):
    t = {k: v.copy() for k, v in dw1_tables.items()}
    meta = t["outer"][t["outer"]["cell_id"] == CELL].iloc[0]
    y = int(meta["year"])
    permitted = set(map(int, str(meta["permitted_pool_station_ids"]).split(";")))
    ok = (t["pool"]["year"] != y) & (t["pool"]["station_id"].isin(permitted)) & (~t["pool"]["is_pilot"])
    t["pool"].loc[ok, "heading_doy"] = t["pool"].loc[ok, "heading_doy"] + 20.0
    res = R.run_cell(CELL, TARGET, "dw1", tables=t, tag_suffix="_sens")
    a = pd.DataFrame(res["predictions"]).sort_values(["station_id", "year", "model"])["prediction"].values
    b = baseline[0].sort_values(["station_id", "year", "model"])["prediction"].values
    assert not np.array_equal(a, b)


def test_worker_exception_falls_back_to_m0_with_all_rows(dw1_tables, baseline):
    res = R.run_cell(CELL, TARGET, "dw1", tables=dw1_tables, inject="crash", tag_suffix="_crash")
    assert res["status"] == "FALLBACK_M0"
    df = pd.DataFrame(res["predictions"])
    ref = baseline[0]
    assert len(df) == len(ref)
    m0 = df[df["model"] == "M0"].set_index(["station_id", "year"])["prediction"]
    for m in ("M1", "M2", "M3", "M4"):
        sub = df[df["model"] == m].set_index(["station_id", "year"])
        assert (sub["prediction"] == m0.loc[sub.index]).all() and sub["fallback_used"].all()
    ref_m0 = ref[ref["model"] == "M0"].set_index(["station_id", "year"])["prediction"]
    assert np.allclose(m0.sort_index().values, ref_m0.sort_index().values)


def test_eval_completeness_checks():
    coh = pd.DataFrame({"station_id": [1, 2], "year": [2018, 2018]})
    rows = [{"station_id": s, "year": 2018, "target": t, "model": m, "prediction": 100.0, "fallback_used": False}
            for t, ms in E.MODELS.items() for s in (1, 2) for m in ms]
    good = pd.DataFrame(rows)
    E.check_completeness(good, coh)
    with pytest.raises(AssertionError):
        E.check_completeness(pd.concat([good, good.iloc[[0]]]), coh)
    bad = good.copy()
    bad.loc[3, "prediction"] = np.nan
    with pytest.raises(AssertionError):
        E.check_completeness(bad, coh)
    with pytest.raises(AssertionError):
        E.check_completeness(good.iloc[1:], coh)


def test_manifest_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "MANIFEST", tmp_path / "m.json")
    monkeypatch.setattr(R, "GO_FLAG", tmp_path / "GO.flag")
    h = R.freeze("dw2")
    (tmp_path / "GO.flag").write_text("sha256:" + h)
    R.verify_go("dw2")
    man = json.loads((tmp_path / "m.json").read_text())
    k = next(iter(man["files"]))
    man["files"][k] = "0" * 64
    (tmp_path / "m.json").write_text(json.dumps(man))
    with pytest.raises(RuntimeError):
        R.verify_go("dw2")
    (tmp_path / "GO.flag").write_text("sha256:" + R.sha256_file(tmp_path / "m.json"))
    with pytest.raises(RuntimeError):
        R.verify_go("dw2")
