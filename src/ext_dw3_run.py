"""src/ext_dw3_run.py - DW3 round 1 (prereg_DW3 v2 + amendment A1 in prereg_DW5): S1 (Transformer from scratch) and S2 (RS1-NP pretrained), seeds 1-3,
trained on observed DWD heading / yellow ripeness / harvest residuals inside the DW2 outer/inner design (Claude).
Process boundary, sandbox and GO gating as in src/ext_dw2c_run.py (ops/DW3/GO.flag bound to ops/DW3/manifest_frozen.json).
Implementation decisions fixed before any DW3 score (ops/DW3/implementation_notes.md):
 - sequence input = the 73-step SG-smoothed, gap-interpolated NDVI of data/external/s2/dw2_model_input.csv (E2 builder output; same preprocessing family as
   the RS1/BreizhCrops inputs, no NaN so the 'training-fold mean imputation' of prereg_DW3 section 1 is moot);
 - four RS1-NP channels via src/ext_rs1_features.py; static lat/elevation standardized on the rows used for the fit;
 - targets: residual = observed DOY - cross-fitted M0 prediction, divided by 10; test prediction = outer M0 + 10 x residual;
 - validation split: A2 leave-one-year-out fold of the training year with median row count (median_low, earlier year on ties; next nearest to the median if
   < 30 validation or < 100 inner-training rows; none -> cell infeasible -> M0).
usage: python src/ext_dw3_run.py --freeze | --run [--cohort dw1|dw2] [--cell C] [--seeds 1 2 3] [--workers 3] | --worker PACK OUT | --eval
"""
from __future__ import annotations

import argparse
import builtins
import concurrent.futures
import datetime
import json
import os
import pathlib
import pickle
import subprocess
import sys
import time
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import src.ext_dw2c_run as R

DW3_DIR = ROOT / "ops" / "DW3"
GO_FLAG = DW3_DIR / "GO.flag"
MANIFEST = DW3_DIR / "manifest_frozen.json"
T = R.TABLES
SEQ_FILE = {"dw2": "data/external/s2/dw2_model_input.csv", "dw1": "data/external/s2/e2_model_input.csv"}
ENDPOINTS = ["heading", "yellow_ripeness", "harvest"]
TCOL = {"heading": "heading_doy", "yellow_ripeness": "yellow_ripeness_doy", "harvest": "harvest_doy"}
LR_GRID = {"S1": [1e-3, 3e-4], "S2": [3e-4, 1e-4]}
MAX_EPOCHS, PATIENCE, BATCH = 150, 15, 32
CKPT = "results/models/ext_RS1_NP_followup_24100{seed}.pt"


def verify_go3(cohort: str) -> None:
    if cohort != "dw2":
        return
    if not GO_FLAG.exists() or not MANIFEST.exists():
        raise RuntimeError(f"DW3 execution blocked: {GO_FLAG} or manifest missing (outcome-blindness gate).")
    if GO_FLAG.read_text(encoding="utf-8").strip() != "sha256:" + R.sha256_file(MANIFEST):
        raise RuntimeError("DW3 execution blocked: GO.flag not bound to the frozen manifest.")
    for rel, h in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"].items():
        if R.sha256_file(ROOT / rel) != h:
            raise RuntimeError(f"DW3 execution blocked: {rel} changed since freezing.")


def freeze3() -> str:
    files = ["ops/prereg_DW3.md", "ops/prereg_DW3.sha", "ops/prereg_DW5.md", "ops/prereg_DW5.sha", "ops/DW3/implementation_notes.md",
             "data/external/s2/dw2_model_input.csv", "results/tables/ext_DW2c_predictions.csv", "ops/DW2/ext_DW2c_verdict.json",
             "src/ext_dw3_run.py", "src/ext_dw2_models.py", "src/ext_dw2c_run.py", "src/ext_rs1_features.py", "src/models/transformer.py"]
    files += [CKPT.format(seed=s) for s in range(1, 6)]
    files += [f"results/tables/{v}" for v in R.TABLE_NAMES["dw2"].values()]
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    files += sorted(set(str(p).replace("\\", "/") for p in coh["curve_path"]))
    payload = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "files": {f: R.sha256_file(ROOT / f) for f in files}}
    DW3_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    with builtins.open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    os.replace(tmp, MANIFEST)
    return R.sha256_file(MANIFEST)


# ----------------------------------------------------------------------------- parent
def load_seq(cohort: str) -> Dict[tuple, np.ndarray]:
    d = pd.read_csv(ROOT / SEQ_FILE[cohort])
    cols = [f"ndvi_{i}" for i in range(73)]
    return {(int(r.station), int(r.year)): np.array([getattr(r, c) for c in cols], dtype=np.float32) for r in d.itertuples()}


def build_pack3(tables: dict, seq: dict, cell_id: str, model: str, seed: int, cohort: str, inject: str = "") -> dict:
    pack = R.build_pack(tables, cell_id, "heading", cohort, inject=inject)
    for k in ("train_cohort", "test_cohort"):
        pack[k]["_x"] = [seq[(int(s), int(y))] for s, y in zip(pack[k]["station_id"], pack[k]["year"])]
    if model == "S2":
        pack["curve_paths"] = list(pack["curve_paths"]) + [CKPT.format(seed=seed)]
    pack["header"].update({"kind": "dw3", "model": model, "seed": int(seed),
                           "go_sha": GO_FLAG.read_text(encoding="utf-8").strip() if GO_FLAG.exists() else ""})
    return pack


# ----------------------------------------------------------------------------- worker (torch)
def _np_input(xs: np.ndarray):
    import torch
    from src.ext_rs1_features import compute_rs1_features_batch
    x = torch.tensor(np.asarray(xs, dtype=np.float32))
    f = compute_rs1_features_batch(x, torch.ones_like(x, dtype=torch.bool))
    return torch.stack([f["u"], f["D-u"], f["D+u"], f["d"]], dim=-1)           # (B, 73, 4)


class SeqReg:
    pass


def make_model(kind: str, seed: int):
    import torch
    import torch.nn as nn
    from src.models.transformer import NDVITransformer

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(seed)
            base = NDVITransformer(in_channels=4, num_classes=4, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1)
            if kind == "S2":
                sd = torch.load(ROOT / CKPT.format(seed=seed), map_location="cpu")
                sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
                missing, unexpected = base.load_state_dict(sd, strict=False)
                assert all(k.startswith("classifier.") for k in missing) and not unexpected, (missing, unexpected)
            self.input_proj, self.pos_enc, self.encoder = base.input_proj, base.pos_enc, base.encoder
            torch.manual_seed(1000 + seed)
            self.head = nn.Sequential(nn.Linear(64 + 2, 64), nn.ReLU(), nn.Linear(64, 3))

        def forward(self, x, s):
            h = self.encoder(self.pos_enc(self.input_proj(x)))
            return self.head(torch.cat([h.mean(dim=1), s], dim=1))
    return Net()


def train_once(kind, seed, lr, Xtr, Str, Ytr, Xev, Sev, ev_fn, epochs=None):
    """Train; if epochs is None use early stopping on ev_fn(pred_residual_scaled) -> MAE (days) and return (best_mae, best_epoch, model)."""
    import copy
    import torch
    torch.set_num_threads(4)
    model = make_model(kind, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    n = len(Xtr)
    best = (np.inf, 0, None)
    bad = 0
    for ep in range(1, (epochs or MAX_EPOCHS) + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = torch.abs(model(Xtr[idx], Str[idx]) - Ytr[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if epochs is None:
            model.eval()
            with torch.no_grad():
                mae = ev_fn(model(Xev, Sev).numpy())
            if mae < best[0] - 1e-9:
                best, bad = (mae, ep, copy.deepcopy(model.state_dict())), 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if epochs is None:
        model.load_state_dict(best[2])
    model.eval()
    return best[0], best[1], model


def worker_main3(pack_path: str, out_path: str) -> None:
    import torch
    from src.ext_dw2_models import get_climatology_prediction
    t0 = time.time()
    with R._REAL_OPEN(pack_path, "rb") as f:
        pack = pickle.load(f)
    h = pack["header"]
    if h["cohort"] == "dw2" and (not GO_FLAG.exists() or GO_FLAG.read_text(encoding="utf-8").strip() != h["go_sha"]):
        raise RuntimeError("worker: GO gate failed")
    R.install_sandbox(pack["curve_paths"])
    if h.get("inject") == "crash":
        raise RuntimeError("injected failure")
    tr, te, cp = pack["train_cohort"].reset_index(drop=True), pack["test_cohort"].reset_index(drop=True), pack["cell_pool"]
    npc, nco = pack["near_pool"], pack["near_cohort"]
    kind, seed = h["model"], h["seed"]

    def baseline_cf(rows, pool, tcol):
        out = []
        for r in rows.itertuples():
            sub = pool[(pool["year"] != r.year) & (~pool["station_id"].isin(npc.get(int(r.station_id), set()))) &
                       (~((pool["station_id"] == r.station_id) & (pool["year"] == r.year)))]
            out.append(get_climatology_prediction(sub, str(r.state), tcol)[0])
        return np.array(out)

    def baseline_plain(rows, pool, tcol):
        return np.array([get_climatology_prediction(pool, str(r.state), tcol)[0] for r in rows.itertuples()])

    outer_tr = {e: baseline_cf(tr, cp, TCOL[e]) for e in ENDPOINTS}
    outer_te = {e: baseline_plain(te, cp, TCOL[e]) for e in ENDPOINTS}
    Ytr_out = np.stack([(tr[TCOL[e]].values - outer_tr[e]) / 10.0 for e in ENDPOINTS], axis=1).astype(np.float32)
    # validation year: median-count training year
    cnt = tr.groupby("year").size().sort_index()
    order = sorted(cnt.index, key=lambda y: (abs(cnt[y] - float(np.median(cnt.values))), y))
    sel = None
    for hy in order:
        nval, ntr_in = int((tr["year"] == hy).sum()), int((tr["year"] != hy).sum())
        if nval >= 30 and ntr_in >= 100:
            sel = hy
            break
    res: Dict[str, Any] = {"status": "OK", "cell_id": h["cell_id"], "model": kind, "seed": seed}
    if sel is None:
        res.update({"status": "INFEASIBLE", "predictions": []})
        pred_res = np.zeros((len(te), 3), dtype=np.float32)
        res["lr"], res["epochs"], res["val_mae"] = None, 0, None
    else:
        vmask = tr["year"] == sel
        ipool = cp[cp["year"] != sel]
        dv, dt = tr[vmask].reset_index(drop=True), tr[~vmask].reset_index(drop=True)
        base_v = {e: baseline_plain(dv, ipool, TCOL[e]) for e in ENDPOINTS}
        base_t = {e: baseline_cf(dt, ipool, TCOL[e]) for e in ENDPOINTS}
        Ytr_in = np.stack([(dt[TCOL[e]].values - base_t[e]) / 10.0 for e in ENDPOINTS], axis=1).astype(np.float32)
        obs_v = np.stack([dv[TCOL[e]].values for e in ENDPOINTS], axis=1)
        bv = np.stack([base_v[e] for e in ENDPOINTS], axis=1)

        def stat(df):
            return df[["lat", "elevation"]].values.astype(np.float32)

        mu_t, sd_t = stat(dt).mean(0), stat(dt).std(0) + 1e-6
        Xt_in, Xv = _np_input(np.stack(dt["_x"].values)), _np_input(np.stack(dv["_x"].values))
        St_in = torch.tensor((stat(dt) - mu_t) / sd_t)
        Sv = torch.tensor((stat(dv) - mu_t) / sd_t)

        def ev(pred_scaled):
            return float(np.abs(bv + 10.0 * pred_scaled - obs_v).mean())

        results = []
        for lr in LR_GRID[kind]:
            mae, ep, _ = train_once(kind, seed, lr, Xt_in, St_in, torch.tensor(Ytr_in), Xv, Sv, ev)
            results.append((mae, lr, ep))
        mae, lr, ep = min(results, key=lambda z: (z[0], z[1]))
        res.update({"lr": lr, "epochs": ep, "val_mae": mae, "val_year": int(sel), "lr_trials": [list(map(float, z)) for z in results]})
        mu, sd = stat(tr).mean(0), stat(tr).std(0) + 1e-6
        Xtr_o, Xte = _np_input(np.stack(tr["_x"].values)), _np_input(np.stack(te["_x"].values))
        Str_o, Ste = torch.tensor((stat(tr) - mu) / sd), torch.tensor((stat(te) - mu) / sd)
        _, _, model = train_once(kind, seed, lr, Xtr_o, Str_o, torch.tensor(Ytr_out), None, None, None, epochs=ep)
        with torch.no_grad():
            pred_res = model(Xte, Ste).numpy()
    rows = []
    for i, r in enumerate(te.itertuples()):
        for j, e in enumerate(ENDPOINTS):
            m0 = float(outer_te[e][i])
            p = m0 + 10.0 * float(pred_res[i, j]) if sel is not None else m0
            rows.append({"cell_id": h["cell_id"], "station_id": int(r.station_id), "year": int(r.year), "target": e, "model": f"{kind}_s{seed}",
                         "prediction": p, "baseline_value": m0, "fallback_used": sel is None})
    res["predictions"] = rows
    res["fit_seconds"] = time.time() - t0
    tmp = out_path + ".tmp"
    with R._REAL_OPEN(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(tmp, out_path)


def run_pack3(pack: dict, tag: str, timeout: int = 5400) -> dict:
    R.PACKS.mkdir(parents=True, exist_ok=True)
    (R.DW2_DIR / "worker_out").mkdir(parents=True, exist_ok=True)
    pp, op = R.PACKS / f"{tag}.pkl", R.DW2_DIR / "worker_out" / f"{tag}.json"
    if op.exists():
        op.unlink()
    with open(pp, "wb") as f:
        pickle.dump(pack, f)
    r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw3_run.py"), "--worker", str(pp), str(op)], cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not op.exists():
        return {"status": "FAILED", "error": (r.stderr or "")[-2000:], "predictions": []}
    return json.loads(op.read_text(encoding="utf-8"))


def run_all3(cohort: str, cells: List[str], seeds: List[int], workers: int, models=("S1", "S2"), out_name: str = "") -> None:
    verify_go3(cohort)
    tables = R.load_tables(cohort)
    seq = load_seq(cohort)
    cells = cells or list(tables["outer"]["cell_id"])
    jobs = [(c, m, s) for c in cells for m in models for s in seeds]
    out_dir = DW3_DIR / ("jobs_" + cohort)
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(job):
        c, m, s = job
        of = out_dir / f"{c}_{m}_s{s}.json"
        if of.exists():
            return json.loads(of.read_text())
        pack = build_pack3(tables, seq, c, m, s, cohort)
        res = run_pack3(pack, f"dw3_{cohort}_{c}_{m}_s{s}")
        if res.get("status") not in ("OK", "INFEASIBLE"):
            R.journal({"event": "DW3_WORKER_FAILED", "cell": c, "model": m, "seed": s, "error": res.get("error", "")})
            res = {"status": "FAILED", "cell_id": c, "model": m, "seed": s, "predictions": []}
        tmp = of.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        os.replace(tmp, of)
        print(c, m, s, res["status"], f"{res.get('fit_seconds', 0):.0f}s", flush=True)
        return res

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, jobs))
    rows = [r for res in results for r in res["predictions"]]
    pre = out_name or ("ext_DW3_" if cohort == "dw2" else "ext_DW3pilot_")
    pd.DataFrame(rows).to_csv(T / f"{pre}predictions.csv", index=False)
    meta = [{k: v for k, v in res.items() if k != "predictions"} for res in results]
    pd.DataFrame(meta).to_csv(T / f"{pre}jobs.csv", index=False)
    print("done", len(jobs), "jobs", f"{(time.time() - t0) / 60:.1f} min")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--worker", nargs=2)
    ap.add_argument("--cohort", default="dw2")
    ap.add_argument("--cell", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--models", nargs="*", default=["S1", "S2"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.freeze:
        print("manifest sha256:", freeze3())
    elif a.worker:
        worker_main3(*a.worker)
    elif a.run:
        run_all3(a.cohort, a.cell, a.seeds, a.workers, tuple(a.models), a.out)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
