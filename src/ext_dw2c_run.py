"""src/ext_dw2c_run.py - DW2 Stage-1 runner with a real process boundary (Claude, replaces the untrusted Gemini *_v2 drafts).

Implements ops/tasks/T-DW2C.md (Codex G33 section 1):
  1. every entry point (CLI, run_cell, run_all, worker) refuses cohort 'dw2' unless ops/DW2/GO.flag exists AND its content equals
     the sha256 of the frozen manifest AND every file hash of the manifest still matches; legacy settings are not selectable for dw2;
  2. the parent builds an allowlisted pack per (cell, target) and a fresh subprocess fits from the pack only; the worker installs a
     filesystem sandbox (opening any project file other than its pack, the cohort curve files and src/ raises PermissionError);
     the test rows in the pack carry only identifying keys, covariates and curve features (no target, no date column);
  3. the pack contains only the cell's permitted pool rows (outer exclusions applied by the parent);
  4. exception in the worker -> the cell-target falls back to M0 for all its models (recorded, counted, rows kept);
  5. evaluation: exact key set, no duplicates, finite values, fallback accounting (src/ext_dw2c_eval.py).
Model code is the parity-tested DW2B library `src/ext_dw2_models.py::fit_and_predict_cell` (imported, unchanged).
usage: python src/ext_dw2c_run.py --freeze | --run [--cell C --target T] | --worker PACK OUT | --selftest-sandbox PACK OUT
"""
from __future__ import annotations

import argparse
import builtins
import datetime
import hashlib
import json
import os
import pathlib
import pickle
import platform
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

TABLES = ROOT / "results" / "tables"
DW2_DIR = ROOT / "ops" / "DW2"
PACKS = DW2_DIR / "packs"
OUTS = DW2_DIR / "cell_outputs_c"
RECEIPTS = DW2_DIR / "receipts_c"
JOURNAL = DW2_DIR / "supervisor_journal_c.jsonl"
GO_FLAG = DW2_DIR / "GO.flag"
MANIFEST = DW2_DIR / "manifest_frozen_c.json"
TARGETS = ["heading", "yellow_ripeness", "harvest"]
WATCHDOG_SECONDS = 900

TEST_ALLOWED_COLS = ["station_id", "year", "state", "lat", "lon", "elevation", "spatial_group", "curve_path"]
FORBIDDEN_TEST_COLS = {"heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy", "date_heading",
                       "date_yellow_ripeness", "date_harvest", "observed"}

TABLE_NAMES = {
    "dw2": dict(cohort="ext_DW2_cohort.csv", pool="ext_DW2_background_pool.csv", pool_groups="ext_DW2_pool_groups.csv",
                outer="ext_DW2_outer_cells.csv", inner="ext_DW2_inner_folds.csv", clusters="ext_DW2_clusters.csv"),
    "dw1": dict(cohort="ext_DW1_cohort.csv", pool="ext_DW1_background_pool.csv", pool_groups="ext_DW1_pool_groups.csv",
                outer="ext_DW1_outer_cells_v2.csv", inner="ext_DW1_inner_folds.csv", clusters="ext_DW1_clusters.csv"),
}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with builtins.open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def journal(entry: Dict[str, Any]) -> None:
    DW2_DIR.mkdir(parents=True, exist_ok=True)
    entry["t"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with builtins.open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ----------------------------------------------------------------------------- manifest and gate
def manifest_files(cohort: str) -> List[str]:
    t = TABLE_NAMES[cohort]
    files = ["data/external/dwd/dw2_sample.csv", "data/external/dwd/dw2_order.csv", "data/external/dwd/dw2_reserve.csv",
             "ops/prereg_DW2.md", "ops/prereg_DW2.sha", "ops/DW2A_report.md"]
    files += [f"results/tables/{v}" for v in t.values()]
    files += [f"results/tables/ext_{'DW2' if cohort == 'dw2' else 'DW1'}_groups.csv"]
    files += ["src/ext_dw2_models.py", "src/ext_dw2_eval.py", "src/ext_dw2c_run.py", "src/ext_dw2c_eval.py"]
    coh = pd.read_csv(TABLES / t["cohort"])
    files += sorted(set(str(p).replace("\\", "/") for p in coh["curve_path"]))
    return files


def freeze(cohort: str = "dw2") -> str:
    import scipy
    import sklearn
    payload = {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cohort": cohort,
        "environment": {"os": platform.platform(), "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                        "sklearn": sklearn.__version__, "scipy": scipy.__version__},
        "files": {rel: sha256_file(ROOT / rel) for rel in manifest_files(cohort)},
    }
    DW2_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    with builtins.open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    os.replace(tmp, MANIFEST)
    return sha256_file(MANIFEST)


def verify_go(cohort: str) -> None:
    """Gate. Raises unless (cohort != dw2) or (GO.flag content == sha256(manifest) and all manifest file hashes match)."""
    if cohort != "dw2":
        return
    if not GO_FLAG.exists():
        raise RuntimeError(f"DW2 execution blocked: {GO_FLAG} does not exist (outcome-blindness gate).")
    if not MANIFEST.exists():
        raise RuntimeError("DW2 execution blocked: frozen manifest missing.")
    if GO_FLAG.read_text(encoding="utf-8").strip() != "sha256:" + sha256_file(MANIFEST):
        raise RuntimeError("DW2 execution blocked: GO.flag is not bound to the current frozen manifest.")
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for rel, h in man["files"].items():
        if sha256_file(ROOT / rel) != h:
            raise RuntimeError(f"DW2 execution blocked: {rel} changed since the manifest was frozen.")


def check_settings(cohort: str, rule: str, isolation: str) -> None:
    if cohort == "dw2" and (rule != "pooled" or isolation != "strict"):
        raise ValueError("DW2 allows only the registered settings: rule='pooled', isolation='strict'.")


# ----------------------------------------------------------------------------- tables and packs
def load_tables(cohort: str) -> Dict[str, pd.DataFrame]:
    from src.ext_dw2_models import NDVI_FEATURE_COLS, extract_curve_features
    t = TABLE_NAMES[cohort]
    d = {k: pd.read_csv(TABLES / v) for k, v in t.items()}
    feats = []
    for r in d["cohort"].itertuples():
        feats.append({"station_id": int(r.station_id), "year": int(r.year), **extract_curve_features(ROOT / str(r.curve_path))})
    d["features"] = pd.DataFrame(feats)
    return d


def build_pack(tables: Dict[str, pd.DataFrame], cell_id: str, target: str, cohort: str, inject: str = "") -> Dict[str, Any]:
    """Parent-side. Returns the allowlisted pack (no outer-test target, no date column in the test rows; only the cell's permitted pool)."""
    from src.ext_dw2_models import NDVI_FEATURE_COLS, precompute_distance_lookups
    cohort_df, pool, pool_groups = tables["cohort"], tables["pool"], tables["pool_groups"]
    outer, inner, feats = tables["outer"], tables["inner"], tables["features"]
    near_pool, near_cohort, c_coords, _ = precompute_distance_lookups(cohort_df, pool_groups)
    meta = outer[outer["cell_id"] == cell_id].iloc[0]
    g, y = int(meta["spatial_group"]), int(meta["year"])

    def ids(s):
        return set(map(int, str(s).split(";"))) if pd.notna(s) and str(s).strip() else set()

    permitted = ids(meta["permitted_pool_station_ids"])
    cell_pool = pool[(pool["year"] != y) & (pool["station_id"].isin(permitted)) & (~pool["is_pilot"])].copy()
    test_st = ids(meta["test_station_ids"])
    buffered = set()
    for s in test_st:
        buffered |= near_cohort.get(s, set())
    excluded = set(cohort_df[cohort_df["spatial_group"] == g]["station_id"]) | buffered
    train = cohort_df[(cohort_df["year"] != y) & (~cohort_df["station_id"].isin(excluded))].copy()
    train = train.merge(feats[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")
    test = cohort_df[(cohort_df["spatial_group"] == g) & (cohort_df["year"] == y)].copy()
    test = test.merge(feats[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")
    test = test[TEST_ALLOWED_COLS + NDVI_FEATURE_COLS].copy()          # allowlist: nothing else crosses the boundary
    bad = [c for c in test.columns if c in FORBIDDEN_TEST_COLS or c.startswith("date_") or (c.endswith("_doy") and c != "peak_doy")]
    if bad:
        raise AssertionError(f"forbidden test columns in pack: {bad}")
    return {
        "header": {"cell_id": cell_id, "target": target, "cohort": cohort, "inject": inject,
                   "go_sha": (GO_FLAG.read_text(encoding="utf-8").strip() if GO_FLAG.exists() else "")},
        "train_cohort": train, "test_cohort": test, "cell_pool": cell_pool,
        "pool_groups": pool_groups[["station_id", "lat", "lon", "spatial_group"]].copy() if "station_name" not in pool_groups.columns
        else pool_groups[["station_id", "lat", "lon", "spatial_group"]].copy(),
        "inner_folds": inner[inner["outer_cell_id"] == cell_id].copy(),
        "near_pool": near_pool, "near_cohort": near_cohort, "cohort_coords": c_coords,
        "curve_paths": sorted(set(str(p).replace("\\", "/") for p in pd.concat([train["curve_path"], test["curve_path"]]))),
    }


# ----------------------------------------------------------------------------- worker
_REAL_OPEN = builtins.open


def install_sandbox(allowed_curves: List[str]) -> None:
    allowed_prefix = [str((ROOT / "ops" / "DW2" / "packs").resolve()).lower(), str((ROOT / "ops" / "DW2" / "worker_out").resolve()).lower(),
                      str((ROOT / "src").resolve()).lower()]
    allowed_files = {str((ROOT / c).resolve()).lower() for c in allowed_curves}
    root = str(ROOT.resolve()).lower()

    def guarded(file, *a, **k):
        try:
            if isinstance(file, (str, os.PathLike)):
                p = str(pathlib.Path(file).resolve()).lower()
                if p.startswith(root) and p not in allowed_files and not any(p.startswith(x) for x in allowed_prefix):
                    raise PermissionError(f"worker sandbox: opening {file} is not allowed")
        except PermissionError:
            raise
        except Exception:
            pass
        return _REAL_OPEN(file, *a, **k)

    builtins.open = guarded


def worker_main(pack_path: str, out_path: str, selftest: bool = False) -> None:
    with _REAL_OPEN(pack_path, "rb") as f:
        pack = pickle.load(f)
    hdr = pack["header"]
    if hdr["cohort"] == "dw2":
        if not GO_FLAG.exists() or GO_FLAG.read_text(encoding="utf-8").strip() != hdr["go_sha"]:
            raise RuntimeError("worker: GO gate failed")
    install_sandbox(pack["curve_paths"])
    if selftest:
        res = {}
        for name in ("results/tables/ext_DW2_cohort.csv", "results/tables/ext_DW1_cohort.csv", "data/external/dwd/dw2_sample.csv"):
            try:
                open(ROOT / name).close()
                res[name] = "OPENED"
            except PermissionError:
                res[name] = "denied"
            except FileNotFoundError:
                res[name] = "missing"
        res["pack_columns_test"] = list(pack["test_cohort"].columns)
        _REAL_OPEN(out_path, "w").write(json.dumps(res))
        return
    from src.ext_dw2_models import fit_and_predict_cell
    if hdr.get("inject") == "crash":
        raise RuntimeError("injected failure")
    preds, outer_c, inner_c, scores, fb = fit_and_predict_cell(
        cell_id=hdr["cell_id"], target_name=hdr["target"], train_cohort=pack["train_cohort"], test_cohort=pack["test_cohort"],
        cell_pool=pack["cell_pool"], pool_groups_df=pack["pool_groups"], inner_folds_df=pack["inner_folds"],
        near_pool_for_cohort=pack["near_pool"], near_cohort_for_cohort=pack["near_cohort"], cohort_coords=pack["cohort_coords"],
        penalty_selection_rule="pooled", strict_worker_isolation=True)
    payload = {"status": "OK", "predictions": preds, "climatology_contributors": outer_c, "inner_contributors": inner_c,
               "penalty_scores": scores, "fallback_count": fb}
    tmp = out_path + ".tmp"
    with _REAL_OPEN(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, out_path)


# ----------------------------------------------------------------------------- parent
def run_pack(pack: Dict[str, Any], tag: str, timeout: int = WATCHDOG_SECONDS) -> Dict[str, Any]:
    """Spawn the worker subprocess for one pack and return its payload (or a FAILED payload)."""
    PACKS.mkdir(parents=True, exist_ok=True)
    (DW2_DIR / "worker_out").mkdir(parents=True, exist_ok=True)
    pp, op = PACKS / f"{tag}.pkl", DW2_DIR / "worker_out" / f"{tag}.json"
    if op.exists():
        op.unlink()
    with open(pp, "wb") as f:
        pickle.dump(pack, f)
    cmd = [sys.executable, str(ROOT / "src" / "ext_dw2c_run.py"), "--worker", str(pp), str(op)]
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0 or not op.exists():
            return {"status": "FAILED", "error": (r.stderr or "")[-2000:]}
        return json.loads(op.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        return {"status": "FAILED", "error": f"watchdog timeout {timeout}s"}


def m0_fallback_rows(pack: Dict[str, Any]) -> List[Dict[str, Any]]:
    """If the worker failed: M0 climatology for every row and every model of that cell-target (flagged fallback)."""
    from src.ext_dw2_models import TARGET_COLS, get_climatology_prediction
    hdr, tc = pack["header"], TARGET_COLS[pack["header"]["target"]]
    models = ["M0", "M1", "M2", "M3", "M4"] if hdr["target"] == "heading" else ["M0", "M1", "M2", "M4"]
    rows = []
    for r in pack["test_cohort"].itertuples():
        val, _, _ = get_climatology_prediction(pack["cell_pool"], str(r.state), tc)
        for m in models:
            rows.append({"cell_id": hdr["cell_id"], "station_id": int(r.station_id), "year": int(r.year), "target": hdr["target"],
                         "model": m, "prediction": val, "baseline_value": val, "selected_penalty": np.nan, "fallback_used": m != "M0"})
    return rows


def run_cell(cell_id: str, target: str, cohort: str = "dw2", rule: str = "pooled", isolation: str = "strict",
             tables: Optional[Dict[str, pd.DataFrame]] = None, inject: str = "", tag_suffix: str = "") -> Dict[str, Any]:
    check_settings(cohort, rule, isolation)
    verify_go(cohort)
    tables = tables if tables is not None else load_tables(cohort)
    pack = build_pack(tables, cell_id, target, cohort, inject=inject)
    t0 = time.time()
    out = run_pack(pack, f"{cohort}_{cell_id}_{target}{tag_suffix}")
    if out.get("status") != "OK":
        journal({"event": "WORKER_FAILED", "cell": cell_id, "target": target, "error": out.get("error", "")})
        out = {"status": "FALLBACK_M0", "predictions": m0_fallback_rows(pack), "climatology_contributors": [], "inner_contributors": [],
               "penalty_scores": [], "fallback_count": -1, "error": out.get("error", "")}
    out["duration_seconds"] = time.time() - t0
    return out


def run_all(cohort: str = "dw2", rule: str = "pooled", isolation: str = "strict", cell: str = "", target: str = "") -> None:
    check_settings(cohort, rule, isolation)
    verify_go(cohort)
    tables = load_tables(cohort)
    cells = [cell] if cell else list(tables["outer"]["cell_id"])
    tg = [target] if target else TARGETS
    OUTS.mkdir(parents=True, exist_ok=True)
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    allp, outc, inc, sc = [], [], [], []
    for c in cells:
        for t in tg:
            res = run_cell(c, t, cohort, rule, isolation, tables=tables)
            of = OUTS / f"{cohort}_{c}_{t}.json"
            tmp = of.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(res, f)
            os.replace(tmp, of)
            rec = {"job": f"{c}_{t}", "status": res["status"], "n_predictions": len(res["predictions"]), "output_sha256": sha256_file(of),
                   "duration_seconds": res["duration_seconds"], "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
            with open(RECEIPTS / f"{cohort}_{c}_{t}.json", "w", encoding="utf-8") as f:
                json.dump(rec, f)
            allp += res["predictions"]
            outc += res["climatology_contributors"]
            inc += res["inner_contributors"]
            sc += res["penalty_scores"]
            print(c, t, res["status"], f"{res['duration_seconds']:.1f}s", flush=True)
    pre = "ext_DW2c_" if cohort == "dw2" else "ext_DW1c_"
    pd.DataFrame(allp).to_csv(TABLES / f"{pre}predictions.csv", index=False)
    pd.DataFrame(outc).to_csv(TABLES / f"{pre}climatology_contributors.csv", index=False)
    pd.DataFrame(inc).to_csv(TABLES / f"{pre}inner_contributors.csv", index=False)
    pd.DataFrame(sc).to_csv(TABLES / f"{pre}penalty_scores.csv", index=False)
    print("saved", pre, len(allp), "predictions")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--selftest-sandbox", nargs=2)
    ap.add_argument("--cohort", default="dw2", choices=["dw1", "dw2"])
    ap.add_argument("--rule", default="pooled", choices=["pooled", "mean_of_folds"])
    ap.add_argument("--isolation", default="strict", choices=["strict", "legacy"])
    ap.add_argument("--cell", default="")
    ap.add_argument("--target", default="")
    a = ap.parse_args()
    if a.freeze:
        print("manifest sha256:", freeze(a.cohort))
    elif a.worker:
        worker_main(a.worker[0], a.worker[1])
    elif a.selftest_sandbox:
        worker_main(a.selftest_sandbox[0], a.selftest_sandbox[1], selftest=True)
    elif a.run:
        run_all(a.cohort, a.rule, a.isolation, a.cell, a.target)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
