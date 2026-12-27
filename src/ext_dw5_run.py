"""src/ext_dw5_run.py - DW5 runner (candidates K0-K5, nested selector SEL, primary contrasts P1/P2; prereg_DW5 v2). Claude.
Same process boundary, sandbox and gating as ext_dw2c_run.py: ops/DW5/GO.flag must equal 'sha256:' + sha256(ops/DW5/manifest_frozen.json) and every manifest hash must match
(the manifest hashes the sealed DW2/DW3/DW4 predictions, so DW5 can only run after those are sealed).
usage: python src/ext_dw5_run.py --freeze | --run [--cell C --target T] | --eval | --worker PACK OUT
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

import src.ext_dw2c_run as R
import src.ext_dw4_run as D4
from src.ext_dw2_eval import compute_error_stats
from src.ext_dw3_eval import boot

DW5_DIR = ROOT / "ops" / "DW5"
GO_FLAG = DW5_DIR / "GO.flag"
MANIFEST = DW5_DIR / "manifest_frozen.json"
T = R.TABLES
CANDS = ["K0", "K1", "K2", "K3", "K4", "K5"]
DL_COLS = ["t1", "t2", "c1", "c2", "a", "b", "peak_fit", "half_fit", "rmse"]


def verify_go5() -> None:
    if not GO_FLAG.exists() or not MANIFEST.exists():
        raise RuntimeError(f"DW5 execution blocked: {GO_FLAG} or manifest missing (outcome-blindness gate).")
    if GO_FLAG.read_text(encoding="utf-8").strip() != "sha256:" + R.sha256_file(MANIFEST):
        raise RuntimeError("DW5 execution blocked: GO.flag not bound to the frozen manifest.")
    for rel, h in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"].items():
        if R.sha256_file(ROOT / rel) != h:
            raise RuntimeError(f"DW5 execution blocked: {rel} changed since freezing.")


def freeze5() -> str:
    files = ["ops/prereg_DW5.md", "ops/prereg_DW5.sha", "ops/DW5/implementation_notes.md", "results/tables/ext_DW2c_predictions.csv", "results/tables/ext_DW4_predictions.csv",
             "results/tables/ext_DW3_predictions.csv", "results/tables/ext_DW3_jobs.csv", "results/tables/ext_DW5_dl_features_dw2.csv", "results/tables/ext_DW4_features_claude.csv",
             "results/tables/ext_DW4_clusters.csv", "ops/DW2/ext_DW2c_verdict.json", "ops/DW4/verdict.json", "ops/DW3/summary.json",
             "src/ext_dw5_run.py", "src/ext_dw5_models.py", "src/ext_dw5_feats.py", "src/ext_dw4_models.py", "src/ext_dw4_run.py", "src/ext_dw2_models.py", "src/ext_dw2c_run.py", "src/ext_dw3_eval.py"]
    files += [f"results/tables/{v}" for v in R.TABLE_NAMES["dw2"].values()]
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    files += sorted(set(str(p).replace("\\", "/") for p in coh["curve_path"]))
    payload = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "files": {f: R.sha256_file(ROOT / f) for f in files}}
    DW5_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    with builtins.open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    os.replace(tmp, MANIFEST)
    return R.sha256_file(MANIFEST)


def load_tables5(cohort: str = "dw2") -> dict:
    d = D4.load_tables4(cohort)
    d["dl"] = pd.read_csv(T / f"ext_DW5_dl_features_{cohort}.csv")
    return d


def build_pack5(tables: dict, cell_id: str, target: str, inject: str = "", cohort: str = "dw2") -> dict:
    pack = D4.build_pack4(tables, cell_id, target, inject=inject, cohort=cohort)
    for k in ("train_cohort", "test_cohort"):
        pack[k] = pack[k].merge(tables["dl"][["station_id", "year", "k4_ok"] + DL_COLS], on=["station_id", "year"], how="left")
        pack[k]["k4_ok"] = pack[k]["k4_ok"].fillna(False).astype(bool)
    pack["header"]["kind"] = "dw5"
    pack["header"]["go_sha"] = GO_FLAG.read_text(encoding="utf-8").strip() if GO_FLAG.exists() else ""
    return pack


def worker_main5(pack_path: str, out_path: str) -> None:
    with R._REAL_OPEN(pack_path, "rb") as f:
        pack = pickle.load(f)
    h = pack["header"]
    if h["cohort"] == "dw2" and (not GO_FLAG.exists() or GO_FLAG.read_text(encoding="utf-8").strip() != h["go_sha"]):
        raise RuntimeError("worker: GO gate failed")
    R.install_sandbox(pack["curve_paths"])
    if h.get("inject") == "crash":
        raise RuntimeError("injected failure")
    from src.ext_dw5_models import fit_cell_candidates
    rows, meta = fit_cell_candidates(h["cell_id"], h["target"], pack["train_cohort"], pack["test_cohort"], pack["cell_pool"], pack["pool_groups"], pack["inner_folds"],
                                     pack["near_pool"], pack["near_cohort"])
    tmp = out_path + ".tmp"
    with R._REAL_OPEN(tmp, "w", encoding="utf-8") as f:
        json.dump({"status": "OK", "predictions": rows, "meta": meta}, f)
    os.replace(tmp, out_path)


def run_pack5(pack: dict, tag: str) -> dict:
    R.PACKS.mkdir(parents=True, exist_ok=True)
    (R.DW2_DIR / "worker_out").mkdir(parents=True, exist_ok=True)
    pp, op = R.PACKS / f"{tag}.pkl", R.DW2_DIR / "worker_out" / f"{tag}.json"
    if op.exists():
        op.unlink()
    with open(pp, "wb") as f:
        pickle.dump(pack, f)
    r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw5_run.py"), "--worker", str(pp), str(op)], cwd=str(ROOT), capture_output=True, text=True, timeout=R.WATCHDOG_SECONDS)
    if r.returncode != 0 or not op.exists():
        return {"status": "FAILED", "error": (r.stderr or "")[-2000:]}
    return json.loads(op.read_text(encoding="utf-8"))


def run_all5(cell: str = "", target: str = "") -> None:
    verify_go5()
    tables = load_tables5()
    cells = [cell] if cell else list(tables["outer"]["cell_id"])
    allp, metas = [], []
    for c in cells:
        for t in ([target] if target else R.TARGETS):
            t0 = time.time()
            out = run_pack5(build_pack5(tables, c, t), f"dw5_{c}_{t}")
            if out.get("status") != "OK":
                R.journal({"event": "DW5_WORKER_FAILED", "cell": c, "target": t, "error": out.get("error", "")})
                pack = build_pack5(tables, c, t)
                from src.ext_dw2_models import TARGET_COLS, get_climatology_prediction
                rows = []
                for r in pack["test_cohort"].itertuples():
                    v = get_climatology_prediction(pack["cell_pool"], str(r.state), TARGET_COLS[t])[0]
                    for m in CANDS:
                        rows.append({"cell_id": c, "station_id": int(r.station_id), "year": int(r.year), "target": t, "model": m, "prediction": v, "baseline_value": v,
                                     "fallback_used": True, "selected_penalty": np.nan})
                out = {"status": "FALLBACK_M0", "predictions": rows, "meta": {"selected": "K0", "selector_score": {}, "best_alpha": {}}}
            allp += out["predictions"]
            metas.append({"cell_id": c, "target": t, "status": out["status"], **{k: json.dumps(v) for k, v in out["meta"].items()}})
            print(c, t, out["status"], f"{time.time() - t0:.1f}s", flush=True)
    pd.DataFrame(allp).to_csv(T / "ext_DW5_predictions.csv", index=False)
    pd.DataFrame(metas).to_csv(T / "ext_DW5_meta.csv", index=False)
    print("saved ext_DW5_predictions:", len(allp))


def evaluate5() -> dict:
    verify_go5()
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    cm = dict(zip(*pd.read_csv(T / "ext_DW4_clusters.csv")[["station_id", "cluster_id"]].T.values))
    p5 = pd.read_csv(T / "ext_DW5_predictions.csv")
    meta = pd.read_csv(T / "ext_DW5_meta.csv")
    sel = {r.cell_id: json.loads(r.selected) for r in meta[meta["target"] == "heading"].itertuples()}
    cohort_cell = {}
    cells = pd.read_csv(T / R.TABLE_NAMES["dw2"]["outer"])
    for r in cells.itertuples():
        for s in map(int, str(r.test_station_ids).split(";")):
            cohort_cell[(s, int(r.year))] = r.cell_id
    sealed = pd.concat([pd.read_csv(T / "ext_DW2c_predictions.csv"), pd.read_csv(T / "ext_DW4_predictions.csv")])
    sealed = sealed[sealed["model"].isin(["M0", "M1", "M2", "M5", "M6"])].drop_duplicates(["station_id", "year", "target", "model"])
    d3 = pd.read_csv(T / "ext_DW3_predictions.csv")
    rows3 = []
    for kind in ("S1", "S2"):
        s = d3[d3["model"].str.startswith(kind + "_s")]
        g = s.groupby(["station_id", "year", "target"])["prediction"].mean().reset_index()
        g["model"] = kind
        g["fallback_used"] = False
        rows3.append(g)
    sel_rows = []
    for r in p5.itertuples():
        pass
    key = p5.set_index(["station_id", "year", "target", "model"])["prediction"]
    sel_df = []
    for (s, y), c in cohort_cell.items():
        if (s, y) not in {(int(a), int(b)) for a, b in zip(coh["station_id"], coh["year"])}:
            continue
        for e in R.TARGETS:
            sel_df.append({"station_id": s, "year": y, "target": e, "model": "SEL", "prediction": float(key.loc[(s, y, e, sel[c])]), "fallback_used": False})
    allp = pd.concat([sealed[["station_id", "year", "target", "model", "prediction", "fallback_used"]], p5[["station_id", "year", "target", "model", "prediction", "fallback_used"]],
                      *rows3, pd.DataFrame(sel_df)], ignore_index=True)
    col = {"heading": "heading_doy", "yellow_ripeness": "yellow_ripeness_doy", "harvest": "harvest_doy"}
    obs = {e: {(int(r.station_id), int(r.year)): float(getattr(r, c)) for r in coh.itertuples()} for e, c in col.items()}
    allp["observed"] = [obs[t][(int(s), int(y))] for t, s, y in zip(allp["target"], allp["station_id"], allp["year"])]
    allp["cluster_id"] = allp["station_id"].map(cm)
    keys = set(zip(coh["station_id"].astype(int), coh["year"].astype(int)))
    for e in R.TARGETS:
        for m in ["M0", "M1", "M2", "M5", "M6", "S1", "S2", "SEL"] + CANDS:
            sub = allp[(allp["target"] == e) & (allp["model"] == m)]
            got = list(zip(sub["station_id"].astype(int), sub["year"].astype(int)))
            assert len(got) == len(set(got)) and set(got) == keys, f"{e} {m}: keys"
            assert np.isfinite(sub["prediction"].values).all(), f"{e} {m}: non-finite"
    mrows, brows = [], []
    for e in R.TARGETS:
        sub = allp[allp["target"] == e]
        for m in sorted(sub["model"].unique()):
            sm = sub[sub["model"] == m]
            mrows.append({"target": e, "model": m, "n": len(sm), "fallback_rows": int(sm["fallback_used"].sum()), **compute_error_stats(sm["prediction"].values - sm["observed"].values)})
        for a, b in (("M6", "SEL"), ("M6", "S2"), ("M2", "SEL"), ("M2", "S2"), ("M6", "K3"), ("M6", "K5"), ("M6", "K2"), ("M2", "K4"), ("M1", "K4"), ("K0", "K4"), ("M6", "S1"), ("S1", "S2"), ("M6", "M5")):
            brows.append({"target": e, **boot(sub, a, b)})
    dm, db = pd.DataFrame(mrows), pd.DataFrame(brows)
    dm.to_csv(T / "ext_DW5_metrics.csv", index=False)
    db.to_csv(T / "ext_DW5_bootstrap.csv", index=False)
    hy = allp[(allp["target"] == "heading") & allp["model"].isin(["M6", "SEL", "S2"])].copy()
    hy["ae"] = (hy["prediction"] - hy["observed"]).abs()
    ym = hy.groupby(["model", "year"])["ae"].mean().unstack(0)
    p1 = db[(db["target"] == "heading") & (db["model_a"] == "M6") & (db["model_b"] == "SEL")].iloc[0]
    p2 = db[(db["target"] == "heading") & (db["model_a"] == "M6") & (db["model_b"] == "S2")].iloc[0]
    out = {"baseline": "M6", "selected_counts": pd.Series(list(sel.values())).value_counts().to_dict(),
           "P1_SEL": {"point": p1["point_delta"], "lb975": p1["lb975_one_sided"], "ci90": [p1["ci90_low"], p1["ci90_high"]], "pos_years": int((ym["M6"] - ym["SEL"] > 0).sum())},
           "P2_S2": {"point": p2["point_delta"], "lb975": p2["lb975_one_sided"], "ci90": [p2["ci90_low"], p2["ci90_high"]], "pos_years": int((ym["M6"] - ym["S2"] > 0).sum())}}
    for k in ("P1_SEL", "P2_S2"):
        out[k]["claim_best"] = bool(out[k]["lb975"] > 0 and out[k]["pos_years"] >= 4)
    DW5_DIR.mkdir(parents=True, exist_ok=True)
    (DW5_DIR / "verdict.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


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
        print("manifest sha256:", freeze5())
    elif a.worker:
        worker_main5(*a.worker)
    elif a.run:
        run_all5(a.cell, a.target)
    elif a.eval:
        print(json.dumps(evaluate5(), indent=1, default=float))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
