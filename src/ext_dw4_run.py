"""src/ext_dw4_run.py - DW4 runner (weather comparator) with the same process boundary and gating as src/ext_dw2c_run.py (Claude).
Gate: ops/DW4/GO.flag must equal 'sha256:' + sha256(ops/DW4/manifest_frozen.json) and every manifest file hash must match.
Entry points: --freeze, --run, --eval, --worker PACK OUT (internal).
Outputs: results/tables/ext_DW4_predictions.csv, ext_DW4_metrics.csv, ext_DW4_bootstrap.csv, ext_DW4_clusters.csv, ops/DW4/verdict.json.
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
from scipy.sparse import csgraph, csr_matrix

import src.ext_dw2c_run as R
from src.ext_dw2_eval import compute_error_stats, paired_cluster_bootstrap

DW4_DIR = ROOT / "ops" / "DW4"
GO_FLAG = DW4_DIR / "GO.flag"
MANIFEST = DW4_DIR / "manifest_frozen.json"
T = R.TABLES
TARGETS = R.TARGETS
W_COLS = ["G_60", "G_90", "G_120", "G_150", "tmk_mean_feb", "tmk_mean_mar", "tmk_mean_apr", "tmk_mean_may"]


def verify_go4() -> None:
    if not GO_FLAG.exists() or not MANIFEST.exists():
        raise RuntimeError(f"DW4 execution blocked: {GO_FLAG} or manifest missing (outcome-blindness gate).")
    if GO_FLAG.read_text(encoding="utf-8").strip() != "sha256:" + R.sha256_file(MANIFEST):
        raise RuntimeError("DW4 execution blocked: GO.flag not bound to the frozen manifest.")
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for rel, h in man["files"].items():
        if R.sha256_file(ROOT / rel) != h:
            raise RuntimeError(f"DW4 execution blocked: {rel} changed since freezing.")


def freeze4() -> str:
    files = ["ops/prereg_DW4.md", "ops/prereg_DW4.sha", "ops/prereg_DW2.md", "ops/DW4/deviation_station8430.md", "ops/DW4/implementation_notes.md", "ops/DW4A_report.md",
             "results/tables/ext_DW4_station_map.csv", "results/tables/ext_DW4_features_claude.csv", "data/external/weather/daily_tmk_2018_2022.pkl",
             "results/tables/ext_DW2c_predictions.csv", "ops/DW2/ext_DW2c_verdict.json", "src/ext_dw4_models.py", "src/ext_dw4_run.py",
             "src/ext_dw4_daily.py", "src/ext_dw2_models.py", "src/ext_dw2c_run.py"]
    files += [f"results/tables/{v}" for v in R.TABLE_NAMES["dw2"].values()]
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    files += sorted(set(str(p).replace("\\", "/") for p in coh["curve_path"]))
    payload = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "files": {f: R.sha256_file(ROOT / f) for f in files}}
    DW4_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    with builtins.open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    os.replace(tmp, MANIFEST)
    return R.sha256_file(MANIFEST)


# ----------------------------------------------------------------------------- parent: tables and packs
def load_tables4(cohort: str = "dw2") -> dict:
    d = R.load_tables(cohort)
    wf = pd.read_csv(T / "ext_DW4_features_claude.csv")
    d["weather"] = wf
    d["station_map"] = pd.read_csv(T / "ext_DW4_station_map.csv")
    with open(ROOT / "data" / "external" / "weather" / "daily_tmk_2018_2022.pkl", "rb") as f:
        d["daily"] = pickle.load(f)
    cnt = d["station_map"].groupby("climate_station_id")["phenology_station_id"].nunique()
    d["n_per_climate"] = cnt.to_dict()
    return d


def cum_g(series: pd.Series, year: int) -> np.ndarray | None:
    s = series[series.index.year == year].values[:212]
    return None if np.isnan(s).any() else np.cumsum(np.maximum(s, 0.0))


def build_pack4(tables: dict, cell_id: str, target: str, inject: str = "", cohort: str = "dw2") -> dict:
    pack = R.build_pack(tables, cell_id, target, cohort, inject=inject)
    wf = tables["weather"][["station_id", "year", "climate_station", "w_ok"] + W_COLS]
    for k in ("train_cohort", "test_cohort"):
        pack[k] = pack[k].merge(wf[["station_id", "year", "w_ok"] + W_COLS], on=["station_id", "year"], how="left")
        pack[k]["w_ok"] = pack[k]["w_ok"].fillna(False).astype(bool)
    cs = dict(zip(wf["station_id"].astype(int), wf["climate_station"].astype(int)))
    okset = {(int(r.station_id), int(r.year)) for r in tables["weather"].itertuples() if r.w_ok}
    keys = {(int(s), int(y)) for s, y in zip(pack["cell_pool"]["station_id"], pack["cell_pool"]["year"])}
    keys |= {(int(s), int(y)) for s, y in zip(pack["test_cohort"]["station_id"], pack["test_cohort"]["year"])}
    g, wts = {}, {}
    for (s, y) in keys:
        if s not in cs:
            continue
        c = cs[s]
        arr = cum_g(tables["daily"][c], y)
        dist = float(tables["weather"][(tables["weather"]["station_id"] == s)]["distance_km"].iloc[0])
        if arr is not None and dist <= 30.0:
            g[(s, y)] = arr
            wts[(s, y)] = 1.0 / float(tables["n_per_climate"][c])
    pack["g_by_key"], pack["weights"] = g, wts
    pack["header"]["go_sha"] = GO_FLAG.read_text(encoding="utf-8").strip() if GO_FLAG.exists() else ""
    pack["header"]["kind"] = "dw4"
    return pack


# ----------------------------------------------------------------------------- worker
def worker_main4(pack_path: str, out_path: str) -> None:
    with R._REAL_OPEN(pack_path, "rb") as f:
        pack = pickle.load(f)
    if pack["header"]["cohort"] == "dw2" and (not GO_FLAG.exists() or GO_FLAG.read_text(encoding="utf-8").strip() != pack["header"]["go_sha"]):
        raise RuntimeError("worker: GO gate failed")
    R.install_sandbox(pack["curve_paths"])
    if pack["header"].get("inject") == "crash":
        raise RuntimeError("injected failure")
    from src.ext_dw4_models import fit_and_predict_cell_w
    rows, scores, theta = fit_and_predict_cell_w(
        pack["header"]["cell_id"], pack["header"]["target"], pack["train_cohort"], pack["test_cohort"], pack["cell_pool"], pack["pool_groups"],
        pack["inner_folds"], pack["near_pool"], pack["near_cohort"], pack["g_by_key"], pack["weights"])
    tmp = out_path + ".tmp"
    with R._REAL_OPEN(tmp, "w", encoding="utf-8") as f:
        json.dump({"status": "OK", "predictions": rows, "penalty_scores": scores, "theta": theta}, f)
    os.replace(tmp, out_path)


def run_pack4(pack: dict, tag: str) -> dict:
    R.PACKS.mkdir(parents=True, exist_ok=True)
    (R.DW2_DIR / "worker_out").mkdir(parents=True, exist_ok=True)
    pp, op = R.PACKS / f"{tag}.pkl", R.DW2_DIR / "worker_out" / f"{tag}.json"
    if op.exists():
        op.unlink()
    with open(pp, "wb") as f:
        pickle.dump(pack, f)
    r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw4_run.py"), "--worker", str(pp), str(op)], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=R.WATCHDOG_SECONDS)
    if r.returncode != 0 or not op.exists():
        return {"status": "FAILED", "error": (r.stderr or "")[-2000:]}
    return json.loads(op.read_text(encoding="utf-8"))


def fallback_rows(pack: dict) -> list:
    from src.ext_dw2_models import TARGET_COLS, get_climatology_prediction
    tc, t = TARGET_COLS[pack["header"]["target"]], pack["header"]["target"]
    models = ["M0", "M1", "M2", "M5", "M6"] + (["M7"] if t == "heading" else [])
    out = []
    for r in pack["test_cohort"].itertuples():
        v = get_climatology_prediction(pack["cell_pool"], str(r.state), tc)[0]
        for m in models:
            out.append({"cell_id": pack["header"]["cell_id"], "station_id": int(r.station_id), "year": int(r.year), "target": t, "model": m,
                        "prediction": v, "baseline_value": v, "selected_penalty": np.nan, "fallback_used": m != "M0"})
    return out


def run_all4(cell: str = "", target: str = "") -> None:
    verify_go4()
    tables = load_tables4()
    cells = [cell] if cell else list(tables["outer"]["cell_id"])
    allp, alls, ths = [], [], []
    for c in cells:
        for t in ([target] if target else TARGETS):
            t0 = time.time()
            pack = build_pack4(tables, c, t)
            out = run_pack4(pack, f"dw4_{c}_{t}")
            if out.get("status") != "OK":
                R.journal({"event": "DW4_WORKER_FAILED", "cell": c, "target": t, "error": out.get("error", "")})
                out = {"predictions": fallback_rows(pack), "penalty_scores": [], "theta": {}, "status": "FALLBACK_M0"}
            allp += out["predictions"]
            alls += out["penalty_scores"]
            ths.append({"cell_id": c, "target": t, "theta": json.dumps(out.get("theta", {}))})
            print(c, t, out["status"], f"{time.time() - t0:.1f}s", flush=True)
    pd.DataFrame(allp).to_csv(T / "ext_DW4_predictions.csv", index=False)
    pd.DataFrame(alls).to_csv(T / "ext_DW4_penalty_scores.csv", index=False)
    pd.DataFrame(ths).to_csv(T / "ext_DW4_theta.csv", index=False)
    print("saved ext_DW4_ predictions:", len(allp))


# ----------------------------------------------------------------------------- evaluation
def components4(cohort: pd.DataFrame, wf: pd.DataFrame) -> pd.DataFrame:
    st = cohort.drop_duplicates("station_id")[["station_id", "lat", "lon"]].reset_index(drop=True)
    la, lo = np.radians(st["lat"].values), np.radians(st["lon"].values)
    a = np.sin((la[:, None] - la[None]) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[:, None] - lo[None]) / 2) ** 2
    d = 6371.0 * 2 * np.arcsin(np.sqrt(a))
    adj = (d <= 25.0) & (d > 0)
    cs = wf.drop_duplicates("station_id").set_index("station_id")["climate_station"].to_dict()
    cl = st["station_id"].map(cs).values
    same = (cl[:, None] == cl[None]) & (np.arange(len(st))[:, None] != np.arange(len(st))[None]) & (~pd.isna(cl[:, None]))
    n, lab = csgraph.connected_components(csr_matrix(adj | same), directed=False)
    return pd.DataFrame({"station_id": st["station_id"], "cluster_id": lab})


def evaluate4() -> dict:
    verify_go4()
    t = R.TABLE_NAMES["dw2"]
    coh = pd.read_csv(T / t["cohort"])
    wf = pd.read_csv(T / "ext_DW4_features_claude.csv")
    cl = components4(coh, wf)
    cl.to_csv(T / "ext_DW4_clusters.csv", index=False)
    preds = pd.read_csv(T / "ext_DW4_predictions.csv")
    # exact keys
    models = {"heading": ["M0", "M1", "M2", "M5", "M6", "M7"], "yellow_ripeness": ["M0", "M1", "M2", "M5", "M6"], "harvest": ["M0", "M1", "M2", "M5", "M6"]}
    keys = set(zip(coh["station_id"].astype(int), coh["year"].astype(int)))
    for tt, ms in models.items():
        sub = preds[preds["target"] == tt]
        got = list(zip(sub["station_id"].astype(int), sub["year"].astype(int), sub["model"]))
        assert len(got) == len(set(got)) and set(got) == {(s, y, m) for (s, y) in keys for m in ms}, f"{tt}: key set"
        assert np.isfinite(sub["prediction"].values).all(), f"{tt}: non-finite"
    # consistency with the sealed DW2 predictions for M0, M1, M2
    d2 = pd.read_csv(T / "ext_DW2c_predictions.csv")
    mm = preds.merge(d2, on=["station_id", "year", "target", "model"], suffixes=("", "_dw2"))
    mm = mm[mm["model"].isin(["M0", "M1", "M2"])]
    consistency = float((mm["prediction"] - mm["prediction_dw2"]).abs().max())
    preds["cluster_id"] = preds["station_id"].map(dict(zip(cl["station_id"], cl["cluster_id"])))
    col = {"heading": "heading_doy", "yellow_ripeness": "yellow_ripeness_doy", "harvest": "harvest_doy"}
    obs = {tt: {(int(r.station_id), int(r.year)): float(getattr(r, c)) for r in coh.itertuples()} for tt, c in col.items()}
    preds["observed"] = [obs[a][(int(s), int(y))] for a, s, y in zip(preds["target"], preds["station_id"], preds["year"])]
    mrows, brows = [], []
    contrasts = [("M5", "M6"), ("M1", "M5"), ("M2", "M6"), ("M1", "M2"), ("M0", "M5"), ("M0", "M6")]
    for tt, ms in models.items():
        sub = preds[preds["target"] == tt]
        for m in ms:
            sm = sub[sub["model"] == m]
            mrows.append({"target": tt, "model": m, "stratum": "global", "stratum_value": "all", "n": len(sm), "fallback_rows": int(sm["fallback_used"].sum()),
                          **compute_error_stats(sm["prediction"].values - sm["observed"].values)})
            for yr, g in sm.groupby("year"):
                mrows.append({"target": tt, "model": m, "stratum": "year", "stratum_value": str(yr), "n": len(g), "fallback_rows": int(g["fallback_used"].sum()),
                              **compute_error_stats(g["prediction"].values - g["observed"].values)})
        for a, b in contrasts + ([("M5", "M7"), ("M7", "M6")] if tt == "heading" else []):
            brows.append({"target": tt, **paired_cluster_bootstrap(sub, a, b, n_draws=10000, seed=0)})
    dm, db = pd.DataFrame(mrows), pd.DataFrame(brows)
    dm.to_csv(T / "ext_DW4_metrics.csv", index=False)
    db.to_csv(T / "ext_DW4_bootstrap.csv", index=False)
    hb = db[(db["target"] == "heading") & (db["model_a"] == "M5") & (db["model_b"] == "M6")].iloc[0]
    hy = dm[(dm["target"] == "heading") & (dm["stratum"] == "year")]
    pos = 0
    for y in sorted(hy["stratum_value"].unique()):
        g = hy[hy["stratum_value"] == y].set_index("model")["mae"]
        pos += int(g["M5"] - g["M6"] > 0)
    m1m5 = db[(db["target"] == "heading") & (db["model_a"] == "M1") & (db["model_b"] == "M5")].iloc[0]
    summary = {"n_rows": int(len(coh)), "delta_W": {"point": hb["point_delta"], "lb95": hb["one_sided_95_lb"], "ci90": [hb["ci_two_sided_90_low"], hb["ci_two_sided_90_high"]]},
               "positive_years_M5_minus_M6": pos, "weather_value_M1_minus_M5": {"point": m1m5["point_delta"], "lb95": m1m5["one_sided_95_lb"],
               "ci90": [m1m5["ci_two_sided_90_low"], m1m5["ci_two_sided_90_high"]]},
               "fallback_rows_M5_M6_heading": int(preds[(preds["target"] == "heading") & preds["model"].isin(["M5", "M6"])]["fallback_used"].sum()),
               "consistency_M0_M1_M2_vs_DW2_max_abs": consistency, "n_components": int(cl["cluster_id"].nunique())}
    summary["conditions"] = {"lb_gt_1": bool(hb["one_sided_95_lb"] > 1.0), "ge4_of_5_years": bool(pos >= 4), "all_rows_predicted": True}
    summary["verdict"] = "PASS" if all(summary["conditions"].values()) else "DID_NOT_PASS"
    (DW4_DIR / "verdict.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--cell", default="")
    ap.add_argument("--target", default="")
    a = ap.parse_args()
    if a.freeze:
        print("manifest sha256:", freeze4())
    elif a.worker:
        worker_main4(*a.worker)
    elif a.run:
        run_all4(a.cell, a.target)
    elif a.eval:
        print(json.dumps(evaluate4(), indent=1, default=float))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
