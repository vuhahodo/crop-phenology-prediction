"""src/ext_cx03_run.py - gated, sandboxed runner and evaluator for CX03 (compact weather-aware temporal CNN + exact-input ridge comparator; registration
ops/CX/prereg_CX03.md) (Claude). Model code = Gemini's src/ext_cx_tcn.py (unit-tested, T-CX03). Same protocol as the sealed stages: frozen manifest, GO flag bound
to it, one subprocess per outer cell with a file sandbox (packs and the two sealed fallback prediction tables only), predictions sealed before targets are joined.
usage: python src/ext_cx03_run.py (--freeze | --run | --eval | --worker PACK OUT)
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
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import src.ext_dw2c_run as R
from src.ext_dw3_eval import boot

T = R.TABLES
D = ROOT / "ops" / "CX03"
GO_FLAG, MANIFEST = D / "GO.flag", D / "manifest_frozen.json"
ALLOWED_READS = ["results/tables/ext_DW2c_predictions.csv", "results/tables/ext_DW4_predictions.csv"]


def verify_go() -> None:
    if not GO_FLAG.exists() or not MANIFEST.exists():
        raise RuntimeError("CX03 execution blocked: GO.flag or manifest missing.")
    if GO_FLAG.read_text(encoding="utf-8").strip() != "sha256:" + R.sha256_file(MANIFEST):
        raise RuntimeError("CX03 execution blocked: GO.flag not bound to the frozen manifest.")
    for rel, h in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"].items():
        if R.sha256_file(ROOT / rel) != h:
            raise RuntimeError(f"CX03 execution blocked: {rel} changed since freezing.")


def freeze() -> str:
    files = ["ops/CX/prereg_CX03.md", "ops/CX/prereg_CX03.sha", "src/ext_cx_tcn.py", "src/ext_cx03_run.py", "src/ext_dw3_run.py", "src/ext_rs1_features.py", "src/ext_dw2c_run.py",
             "src/ext_dw2_models.py", "src/ext_dw4_models.py", "src/ext_dw3_eval.py", "data/external/s2/dw2_model_input.csv", "results/tables/ext_DW4_features_claude.csv",
             "results/tables/ext_DW4_predictions.csv", "results/tables/ext_DW2c_predictions.csv", "results/tables/ext_DW4_clusters.csv"]
    files += [f"results/tables/{v}" for v in R.TABLE_NAMES["dw2"].values()]
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    files += sorted(set(str(p).replace("\\", "/") for p in coh["curve_path"]))
    payload = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "files": {f: R.sha256_file(ROOT / f) for f in files}}
    D.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    with builtins.open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    os.replace(tmp, MANIFEST)
    return R.sha256_file(MANIFEST)


def worker_main(pack_path: str, out_path: str) -> None:
    with R._REAL_OPEN(pack_path, "rb") as f:
        pack = pickle.load(f)
    if not GO_FLAG.exists() or GO_FLAG.read_text(encoding="utf-8").strip() != pack["go_sha"]:
        raise RuntimeError("worker: GO gate failed")
    import torch
    torch.set_num_threads(4)
    import src.ext_cx_tcn as P
    R.install_sandbox(ALLOWED_READS)
    preds, info = P.fit_cx03_cell(pack["cell_id"], pack)
    tmp = out_path + ".tmp"
    with R._REAL_OPEN(tmp, "w", encoding="utf-8") as f:
        json.dump({"status": "OK", "predictions": preds, "info": info}, f, default=float)
    os.replace(tmp, out_path)


def run_all(workers: int = 3) -> None:
    verify_go()
    import src.ext_cx_tcn as P
    from src.ext_dw3_run import load_seq
    tables = R.load_tables("dw2")
    seq = load_seq("dw2")
    go_sha = GO_FLAG.read_text(encoding="utf-8").strip()
    (R.DW2_DIR / "worker_out").mkdir(parents=True, exist_ok=True)
    R.PACKS.mkdir(parents=True, exist_ok=True)

    def one(c):
        t0 = time.time()
        pack = P.build_cx03_pack(tables, seq, c, "dw2")
        bad = [x for x in pack["test_cohort"].columns if x.startswith("date_") or x in {"heading_doy", "yellow_ripeness_doy", "harvest_doy", "observed"}]
        assert not bad, bad
        pack["go_sha"] = go_sha
        tag = f"cx03_{c}"
        pp, op = R.PACKS / f"{tag}.pkl", R.DW2_DIR / "worker_out" / f"{tag}.json"
        if op.exists():
            op.unlink()
        with open(pp, "wb") as f:
            pickle.dump(pack, f)
        r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_cx03_run.py"), "--worker", str(pp), str(op)], cwd=str(ROOT), capture_output=True, text=True, timeout=R.WATCHDOG_SECONDS)
        if r.returncode != 0 or not op.exists():
            raise RuntimeError(f"CX03 worker failed for {c}: {(r.stderr or '')[-2000:]}")
        out = json.loads(op.read_text(encoding="utf-8"))
        print(c, f"{time.time() - t0:.1f}s", {k: out["info"][k] for k in ("selected_epoch", "selected_alpha", "train_rows_count", "fallbacks_used")}, flush=True)
        return out

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, list(tables["outer"]["cell_id"])))
    allp = [r for o in res for r in o["predictions"]]
    pd.DataFrame(allp).to_csv(T / "ext_CX03_predictions.csv", index=False)
    json.dump({o["info"]["cell_id"]: o["info"] for o in res}, open(D / "cell_info.json", "w"), indent=1, default=float)
    print("saved ext_CX03_predictions", len(allp))


def evaluate() -> dict:
    verify_go()
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    cm = dict(zip(*pd.read_csv(T / "ext_DW4_clusters.csv")[["station_id", "cluster_id"]].T.values))
    p = pd.read_csv(T / "ext_CX03_predictions.csv")
    d4 = pd.read_csv(T / "ext_DW4_predictions.csv")
    d2 = pd.read_csv(T / "ext_DW2c_predictions.csv")
    cols = ["station_id", "year", "target", "model", "prediction", "fallback_used"]
    ref = pd.concat([d4[(d4["model"].isin(["M5", "M6"])) & (d4["target"] == "heading")][cols], d2[(d2["model"] == "M2") & (d2["target"] == "heading")][cols]])
    allp = pd.concat([p[cols], ref])
    obs = {(int(r.station_id), int(r.year)): float(r.heading_doy) for r in coh.itertuples()}
    allp["observed"] = [obs[(int(s), int(y))] for s, y in zip(allp["station_id"], allp["year"])]
    allp["cluster_id"] = allp["station_id"].map(cm)
    keys = set(obs)
    for m, sub in allp.groupby("model"):
        assert set(zip(sub["station_id"].astype(int), sub["year"].astype(int))) == keys and np.isfinite(sub["prediction"]).all() and not sub.duplicated(["station_id", "year"]).any(), m
    out = {"n_rows": len(coh), "fallback_rows": int(p[p["model"] == "CX03_CNN"]["fallback_used"].sum())}
    for m in ("CX03_CNN", "CX03_Ridge", "M6", "M5", "M2"):
        s = allp[allp["model"] == m]
        e = (s["prediction"] - s["observed"]).abs()
        out[f"mae_{m}"], out[f"rmse_{m}"] = float(e.mean()), float(np.sqrt(((s["prediction"] - s["observed"]) ** 2).mean()))
        out[f"within3_{m}"], out[f"within6_le_{m}"], out[f"within6_lt_{m}"] = float((e <= 3).mean()), float((e <= 6).mean()), float((e < 6).mean())
    ae = allp.assign(ae=(allp["prediction"] - allp["observed"]).abs()).groupby(["model", "year"])["ae"].mean().unstack(0)
    for a, b in (("M6", "CX03_CNN"), ("M6", "CX03_Ridge"), ("CX03_Ridge", "CX03_CNN"), ("M5", "CX03_CNN"), ("M2", "CX03_CNN")):
        d = boot(allp, a, b)
        d["years_b_better"] = int((ae[a] - ae[b] > 0).sum())
        d["year_deltas"] = {int(y): float(v) for y, v in (ae[a] - ae[b]).items()}
        out[f"{a}_minus_{b}"] = d
    h = out["M6_minus_CX03_CNN"]
    out["continuation_rule_met"] = bool(h["point_delta"] >= 0.25 and h["years_b_better"] >= 4)
    (D / "verdict.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.freeze:
        print("manifest sha256:", freeze())
    elif a.worker:
        worker_main(*a.worker)
    elif a.run:
        run_all()
    elif a.eval:
        print(json.dumps(evaluate(), indent=1, default=float))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
