"""src/ext_dw6_run.py - DW6 exploratory extension M8 = M6 + {PT_120, PT_150, CHILL_60} (prereg_DW6; Claude).
Reuses the DW4 runner machinery (pack, subprocess worker, sandbox); the gate is ops/DW6/GO.flag bound to ops/DW6/manifest_frozen.json.
Consistency checks: M6 recomputed here equals the sealed DW4 M6 predictions (max abs diff reported).
usage: python src/ext_dw6_run.py --features | --freeze | --run | --eval | --worker PACK OUT
"""
from __future__ import annotations

import argparse
import builtins
import datetime
import json
import os
import pathlib
import pickle
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import src.ext_dw2c_run as R
import src.ext_dw4_run as D4
from src.ext_dw2_eval import compute_error_stats
from src.ext_dw3_eval import boot
from src.ext_dw4_models import W_COLS, _impute_scale
from src.ext_dw2_models import M2_COLS, RIDGE_PENALTIES, TARGET_COLS, get_climatology_prediction

DW6_DIR = ROOT / "ops" / "DW6"
GO_FLAG = DW6_DIR / "GO.flag"
MANIFEST = DW6_DIR / "manifest_frozen.json"
T = R.TABLES
X_COLS = ["PT_120", "PT_150", "CHILL_60"]


def daylength(lat_deg: float, doy: np.ndarray) -> np.ndarray:
    phi = np.radians(lat_deg)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365.0 - 1.39)
    x = np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0)
    return 24.0 / np.pi * np.arccos(x)


def build_features() -> pd.DataFrame:
    import pickle as pk
    daily = pk.load(open(ROOT / "data/external/weather/daily_tmk_2018_2022.pkl", "rb"))
    wf = pd.read_csv(T / "ext_DW4_features_claude.csv")
    smap = pd.read_csv(T / "ext_DW4_station_map.csv")
    lat = {}
    for f in ("ext_DW2_pool_groups.csv", "ext_DW1_pool_groups.csv"):
        d = pd.read_csv(T / f)
        lat.update(dict(zip(d["station_id"], d["lat"])))
    rows = []
    for r in wf.itertuples():
        s = daily[int(r.climate_station)]
        y = s[s.index.year == r.year].values
        j = np.arange(1, len(y) + 1)
        L = daylength(lat[r.station_id], j.astype(float))
        feats = {}
        for d in (120, 150):
            w = y[:d]
            feats[f"PT_{d}"] = np.nan if np.isnan(w).any() else float((np.maximum(w, 0) * L[:d] / 12.0).sum())
        w = y[:60]
        feats["CHILL_60"] = np.nan if np.isnan(w).any() else float(((w >= 0) & (w < 8)).sum())
        rows.append({"station_id": int(r.station_id), "year": int(r.year), **feats, "w6_ok": bool(r.w_ok and not any(np.isnan(v) for v in feats.values()))})
    df = pd.DataFrame(rows)
    df.to_csv(T / "ext_DW6_features.csv", index=False)
    return df


def verify_go6() -> None:
    if not GO_FLAG.exists() or not MANIFEST.exists():
        raise RuntimeError("DW6 execution blocked: GO.flag or manifest missing.")
    if GO_FLAG.read_text(encoding="utf-8").strip() != "sha256:" + R.sha256_file(MANIFEST):
        raise RuntimeError("DW6 execution blocked: GO.flag not bound to the frozen manifest.")
    for rel, h in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"].items():
        if R.sha256_file(ROOT / rel) != h:
            raise RuntimeError(f"DW6 execution blocked: {rel} changed since freezing.")


def freeze6() -> str:
    files = ["ops/prereg_DW6.md", "ops/prereg_DW6.sha", "results/tables/ext_DW6_features.csv", "results/tables/ext_DW4_predictions.csv", "ops/DW4/verdict.json",
             "src/ext_dw6_run.py", "src/ext_dw4_run.py", "src/ext_dw4_models.py", "src/ext_dw2_models.py", "src/ext_dw2c_run.py", "src/ext_dw3_eval.py",
             "results/tables/ext_DW4_features_claude.csv", "results/tables/ext_DW4_clusters.csv"]
    files += [f"results/tables/{v}" for v in R.TABLE_NAMES["dw2"].values()]
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    files += sorted(set(str(p).replace("\\", "/") for p in coh["curve_path"]))
    payload = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "files": {f: R.sha256_file(ROOT / f) for f in files}}
    DW6_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    with builtins.open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    os.replace(tmp, MANIFEST)
    return R.sha256_file(MANIFEST)


# ---------------------------------------------------------------- worker-side fit (M6, M8)
def fit_m6_m8(cell_id, target_name, train, test, cell_pool, pool_groups, inner_folds, near_pool, near_cohort):
    tcol = TARGET_COLS[target_name]
    for c in test.columns:
        if c.startswith("date_") or c in {"heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy", "observed"}:
            raise ValueError(f"isolation violation: {c}")
    train = train.reset_index(drop=True).copy()
    test = test.reset_index(drop=True).copy()
    te_base = np.array([get_climatology_prediction(cell_pool, str(r.state), tcol)[0] for r in test.itertuples()])
    tr_base = []
    for r in train.itertuples():
        sub = cell_pool[(cell_pool["year"] != r.year) & (~cell_pool["station_id"].isin(near_pool.get(int(r.station_id), set()))) &
                        (~((cell_pool["station_id"] == r.station_id) & (cell_pool["year"] == r.year)))]
        tr_base.append(get_climatology_prediction(sub, str(r.state), tcol)[0])
    train["res"] = train[tcol].values - np.array(tr_base)
    folds = inner_folds[inner_folds["outer_cell_id"] == cell_id]
    M6C, M8C = M2_COLS + W_COLS, M2_COLS + W_COLS + X_COLS
    spec = {"M6": (M6C, "w_ok"), "M8": (M8C, "w6_ok")}
    sum_err = {m: {a: 0.0 for a in RIDGE_PENALTIES} for m in spec}
    n_rows = {m: {a: 0 for a in RIDGE_PENALTIES} for m in spec}
    for f in folds.itertuples():
        hy, hg = int(f.held_out_year), int(f.held_out_group)
        if f.fold_type == "leave_year_out":
            vm, tm, ipool = train["year"] == hy, train["year"] != hy, cell_pool[cell_pool["year"] != hy]
        else:
            vm = train["spatial_group"] == hg
            bp, bc = set(), set()
            for s in set(train[vm]["station_id"]):
                bp |= near_pool.get(s, set())
                bc |= near_cohort.get(s, set())
            ipool = cell_pool[~cell_pool["station_id"].isin(set(pool_groups[pool_groups["spatial_group"] == hg]["station_id"]) | bp)]
            tm = ~train["station_id"].isin(set(train[train["spatial_group"] == hg]["station_id"]) | bc)
        dv0, dt0 = train[vm], train[tm]
        for m, (cols, flag) in spec.items():
            dv, dt = dv0[dv0[flag]].copy(), dt0[dt0[flag]].copy()
            if len(dv) == 0 or len(dt) < 5:
                continue
            bva = np.array([get_climatology_prediction(ipool, str(r.state), tcol)[0] for r in dv.itertuples()])
            btr = []
            for r in dt.itertuples():
                sub = ipool[(ipool["year"] != r.year) & (~ipool["station_id"].isin(near_pool.get(int(r.station_id), set()))) &
                            (~((ipool["station_id"] == r.station_id) & (ipool["year"] == r.year)))]
                btr.append(get_climatology_prediction(sub, str(r.state), tcol)[0])
            Xt, (Xv,) = _impute_scale(dt[cols].values.astype(float), [dv[cols].values.astype(float)])
            yt = dt[tcol].values - np.array(btr)
            for a in RIDGE_PENALTIES:
                p = bva + Ridge(alpha=a, random_state=42).fit(Xt, yt).predict(Xv)
                sum_err[m][a] += float(np.abs(p - dv[tcol].values).sum())
                n_rows[m][a] += len(dv)
    best = {m: min(RIDGE_PENALTIES, key=lambda a: ((sum_err[m][a] / n_rows[m][a]) if n_rows[m][a] else np.inf, -a)) for m in spec}
    out = {}
    for m, (cols, flag) in spec.items():
        dt = train[train[flag]]
        Xt, (Xe,) = _impute_scale(dt[cols].values.astype(float), [test[cols].values.astype(float)])
        out[m] = Ridge(alpha=best[m], random_state=42).fit(Xt, dt["res"].values).predict(Xe)
    rows = []
    for i, r in enumerate(test.itertuples()):
        b = te_base[i]
        p6 = b + out["M6"][i] if r.w_ok else np.nan                    # M6 outside weather -> not produced here (DW4 holds the M2 fallback)
        p8 = b + out["M8"][i] if r.w6_ok else p6
        rows.append({"cell_id": cell_id, "station_id": int(r.station_id), "year": int(r.year), "target": target_name, "model": "M6", "prediction": p6,
                     "baseline_value": b, "fallback_used": not bool(r.w_ok), "selected_penalty": best["M6"]})
        rows.append({"cell_id": cell_id, "station_id": int(r.station_id), "year": int(r.year), "target": target_name, "model": "M8", "prediction": p8,
                     "baseline_value": b, "fallback_used": not bool(r.w6_ok), "selected_penalty": best["M8"]})
    return rows


def worker_main6(pack_path: str, out_path: str) -> None:
    with R._REAL_OPEN(pack_path, "rb") as f:
        pack = pickle.load(f)
    h = pack["header"]
    if h["cohort"] == "dw2" and (not GO_FLAG.exists() or GO_FLAG.read_text(encoding="utf-8").strip() != h["go_sha"]):
        raise RuntimeError("worker: GO gate failed")
    R.install_sandbox(pack["curve_paths"])
    rows = fit_m6_m8(h["cell_id"], h["target"], pack["train_cohort"], pack["test_cohort"], pack["cell_pool"], pack["pool_groups"], pack["inner_folds"],
                     pack["near_pool"], pack["near_cohort"])
    tmp = out_path + ".tmp"
    with R._REAL_OPEN(tmp, "w", encoding="utf-8") as f:
        json.dump({"status": "OK", "predictions": rows}, f)
    os.replace(tmp, out_path)


def build_pack6(tables, cell_id, target, cohort="dw2"):
    pack = D4.build_pack4(tables, cell_id, target, cohort=cohort)
    f6 = tables["f6"][["station_id", "year", "w6_ok"] + X_COLS]
    for k in ("train_cohort", "test_cohort"):
        pack[k] = pack[k].merge(f6, on=["station_id", "year"], how="left")
        pack[k]["w6_ok"] = pack[k]["w6_ok"].fillna(False).astype(bool)
    pack["header"]["go_sha"] = GO_FLAG.read_text(encoding="utf-8").strip() if GO_FLAG.exists() else ""
    return pack


def run_pack6(pack, tag):
    pp, op = R.PACKS / f"{tag}.pkl", R.DW2_DIR / "worker_out" / f"{tag}.json"
    (R.DW2_DIR / "worker_out").mkdir(parents=True, exist_ok=True)
    R.PACKS.mkdir(parents=True, exist_ok=True)
    if op.exists():
        op.unlink()
    with open(pp, "wb") as f:
        pickle.dump(pack, f)
    r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw6_run.py"), "--worker", str(pp), str(op)], cwd=str(ROOT), capture_output=True, text=True, timeout=R.WATCHDOG_SECONDS)
    if r.returncode != 0 or not op.exists():
        return {"status": "FAILED", "error": (r.stderr or "")[-2000:]}
    return json.loads(op.read_text(encoding="utf-8"))


def run_all6():
    verify_go6()
    tables = D4.load_tables4("dw2")
    tables["f6"] = pd.read_csv(T / "ext_DW6_features.csv")
    allp = []
    for c in tables["outer"]["cell_id"]:
        for t in R.TARGETS:
            t0 = time.time()
            out = run_pack6(build_pack6(tables, c, t), f"dw6_{c}_{t}")
            if out.get("status") != "OK":
                raise RuntimeError(f"DW6 worker failed for {c} {t}: {out.get('error')}")
            allp += out["predictions"]
            print(c, t, f"{time.time() - t0:.1f}s", flush=True)
    pd.DataFrame(allp).to_csv(T / "ext_DW6_predictions.csv", index=False)
    print("saved ext_DW6_predictions", len(allp))


def eval6():
    verify_go6()
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    cm = dict(zip(*pd.read_csv(T / "ext_DW4_clusters.csv")[["station_id", "cluster_id"]].T.values))
    p6 = pd.read_csv(T / "ext_DW6_predictions.csv")
    d4 = pd.read_csv(T / "ext_DW4_predictions.csv")
    m6 = d4[d4["model"] == "M6"]
    # M6 (this run) is NaN where weather is incomplete; the sealed DW4 M6 carries the M2 fallback; M8 falls back to M6 -> use DW4's M6 there
    p6m6 = p6[p6["model"] == "M6"].merge(m6[["station_id", "year", "target", "prediction"]], on=["station_id", "year", "target"], suffixes=("", "_dw4"))
    ok = p6m6["prediction"].notna()
    consistency = float((p6m6.loc[ok, "prediction"] - p6m6.loc[ok, "prediction_dw4"]).abs().max())
    m8 = p6[p6["model"] == "M8"].merge(m6[["station_id", "year", "target", "prediction"]], on=["station_id", "year", "target"], suffixes=("", "_dw4"))
    m8["prediction"] = m8["prediction"].fillna(m8["prediction_dw4"])
    allp = pd.concat([m6[["station_id", "year", "target", "model", "prediction", "fallback_used"]], m8[["station_id", "year", "target", "model", "prediction", "fallback_used"]]])
    col = {"heading": "heading_doy", "yellow_ripeness": "yellow_ripeness_doy", "harvest": "harvest_doy"}
    obs = {e: {(int(r.station_id), int(r.year)): float(getattr(r, c)) for r in coh.itertuples()} for e, c in col.items()}
    allp["observed"] = [obs[t][(int(s), int(y))] for t, s, y in zip(allp["target"], allp["station_id"], allp["year"])]
    allp["cluster_id"] = allp["station_id"].map(cm)
    keys = set(zip(coh["station_id"].astype(int), coh["year"].astype(int)))
    for e in R.TARGETS:
        for m in ("M6", "M8"):
            sub = allp[(allp["target"] == e) & (allp["model"] == m)]
            assert set(zip(sub["station_id"].astype(int), sub["year"].astype(int))) == keys and np.isfinite(sub["prediction"]).all()
    out = {"consistency_M6_vs_DW4_max_abs": consistency, "endpoints": {}}
    for e in R.TARGETS:
        sub = allp[allp["target"] == e]
        b = boot(sub, "M6", "M8")
        ae = sub.assign(ae=(sub["prediction"] - sub["observed"]).abs()).groupby(["model", "year"])["ae"].mean().unstack(0)
        out["endpoints"][e] = {"mae_M6": b["mae_a"], "mae_M8": b["mae_b"], "M6_minus_M8": b["point_delta"], "ci90": [b["ci90_low"], b["ci90_high"]], "lb95": b["lb95_one_sided"],
                               "years_M8_better": int((ae["M6"] - ae["M8"] > 0).sum()), "fallback_rows_M8": int(sub[sub["model"] == "M8"]["fallback_used"].sum())}
    h = out["endpoints"]["heading"]
    out["stop_rule_pass"] = bool(h["M6_minus_M8"] >= 0.25 and h["years_M8_better"] >= 4)
    (DW6_DIR / "verdict.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.features:
        d = build_features()
        print("rows", len(d), "w6_ok", int(d.w6_ok.sum()), d[X_COLS].describe().round(1).to_string())
    elif a.freeze:
        print("manifest sha256:", freeze6())
    elif a.worker:
        worker_main6(*a.worker)
    elif a.run:
        run_all6()
    elif a.eval:
        print(json.dumps(eval6(), indent=1, default=float))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
