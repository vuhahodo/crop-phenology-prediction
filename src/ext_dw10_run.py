"""src/ext_dw10_run.py - sealed runner for the exploratory stages DW7 (decision-date covariates), DW8 (lapse-rate corrected temperature) and DW9
(frozen RS1 embedding + weather ridge) (Claude; prereg_DW7/8/9). Same design as DW2C/DW4/DW6: gated by ops/<STAGE>/GO.flag bound to a frozen manifest,
subprocess worker with sandbox, predictions sealed before targets are joined by the evaluator, fallbacks counted and kept in the denominator.
Ridge machinery = fit_m6_m8 of ext_dw6_run (A2 inner folds, cross-fitted baselines, pooled inner-MAE penalty rule, ties to the stronger penalty), generalised
to an ordered model specification.
usage: python src/ext_dw10_run.py STAGE [--parity] (--freeze | --run | --eval | --worker PACK OUT)     STAGE in dw7, dw8, dw9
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
from sklearn.linear_model import Ridge

import src.ext_dw2c_run as R
from src.ext_dw3_eval import boot
from src.ext_dw4_models import W_COLS, _impute_scale
from src.ext_dw2_models import M1_COLS, M2_COLS, RIDGE_PENALTIES, TARGET_COLS, get_climatology_prediction

T = R.TABLES
TAUS = (90, 105, 120, 135)
ND_COLS = ["ndvi_61_75", "ndvi_76_90", "ndvi_91_105", "ndvi_106_120", "ndvi_121_135"]
TP_COLS = ["G_tau", "G_tau_minus_30", "G_tau_minus_60", "tmk_mean_tau_29_tau", "tmk_mean_tau_59_tau_30"]
X_COLS = ["PT_120", "PT_150", "CHILL_60"]
Z_COLS = [f"z{i}" for i in range(64)]
STAGE_TARGETS = {"dw7": ["heading"], "dw8": list(R.TARGETS), "dw9": list(R.TARGETS), "dw10": ["heading"]}
CKPTS = tuple(range(2, 11))


def sdir(stage):
    return ROOT / "ops" / stage.upper()


def go_flag(stage):
    return sdir(stage) / "GO.flag"


def manifest(stage):
    return sdir(stage) / "manifest_frozen.json"


# ----------------------------------------------------------------------------- stage definitions (parent side; label-blind)
def stage_extra(stage: str, parity: bool = False):
    """returns (extra DataFrame keyed by station_id, year; ordered model spec [(name, cols, flag|None, fallback|None)])"""
    base = [("M1", M1_COLS, None, None), ("M2", M2_COLS, None, None)]
    if stage == "dw8":
        if parity:
            f4 = pd.read_csv(T / "ext_DW4_features_claude.csv")
            f6 = pd.read_csv(T / "ext_DW6_features.csv")[["station_id", "year", "w6_ok"] + X_COLS]
            ex = f4.merge(f6, on=["station_id", "year"], how="left")
        else:
            ex = pd.read_csv(T / "ext_DW8_features.csv")
            ex["delta_z_missing"] = ex["delta_z_missing"].astype(bool)
        L = {c: "L_" + c for c in W_COLS + X_COLS}
        ex = ex.rename(columns=L)
        LW, LX = [L[c] for c in W_COLS], [L[c] for c in X_COLS]
        okw = ex[LW].notna().all(axis=1) & (ex["distance_km"] <= 30.0)
        if "delta_z_missing" in ex:
            okw &= ~ex["delta_z_missing"]
        ex["w8_ok"] = okw
        ex["w8x_ok"] = okw & ex[LX].notna().all(axis=1)
        ex = ex[["station_id", "year", "w8_ok", "w8x_ok"] + LW + LX]
        spec = base + [("M5L", M1_COLS + LW, "w8_ok", "M1"), ("M6L", M2_COLS + LW, "w8_ok", "M2"), ("M8L", M2_COLS + LW + LX, "w8x_ok", "M6L")]
    elif stage == "dw9":
        z = pd.read_csv(T / "ext_DW9_embeddings.csv")
        f4 = pd.read_csv(T / "ext_DW4_features_claude.csv")[["station_id", "year", "w_ok"] + W_COLS]
        ex = z.merge(f4, on=["station_id", "year"], how="left")
        ex["w_ok"] = ex["w_ok"].fillna(False).astype(bool)
        spec = base + [("M9", M1_COLS + Z_COLS + W_COLS, "w_ok", "M2"), ("M9n", M1_COLS + Z_COLS, None, None)]
    elif stage == "dw10":
        z = pd.read_csv(T / "ext_DW10_embeddings.csv")
        f4 = pd.read_csv(T / "ext_DW4_features_claude.csv")[["station_id", "year", "w_ok"] + W_COLS]
        parts, spec = [], list(base)
        for k in CKPTS:
            g = z[z["ckpt"] == k].drop(columns="ckpt").set_index(["station_id", "year"])
            g.columns = [f"c{k}_{c}" for c in g.columns]
            parts.append(g)
            spec.append((f"M9_{k}", M1_COLS + list(g.columns) + W_COLS, "w_ok", "M2"))
        ex = pd.concat(parts, axis=1).reset_index().merge(f4, on=["station_id", "year"], how="left")
        ex["w_ok"] = ex["w_ok"].fillna(False).astype(bool)
    elif stage == "dw7":
        f = pd.read_csv(T / "ext_DW7_features.csv")
        parts, spec = [], list(base)
        for tau in TAUS:
            g = f[f["tau"] == tau].copy()
            ren = {c: f"t{tau}_{c}" for c in ND_COLS + TP_COLS}
            g = g.rename(columns=ren)
            g[f"t{tau}_ok"] = g[[ren[c] for c in TP_COLS]].notna().all(axis=1)
            parts.append(g[["station_id", "year", f"t{tau}_ok"] + list(ren.values())].set_index(["station_id", "year"]))
            nd, tp = [ren[c] for c in ND_COLS], [ren[c] for c in TP_COLS]
            spec += [(f"M2_{tau}", M1_COLS + nd, None, None), (f"M5_{tau}", M1_COLS + tp, f"t{tau}_ok", "M1"), (f"M6_{tau}", M1_COLS + nd + tp, f"t{tau}_ok", f"M2_{tau}")]
        ex = pd.concat(parts, axis=1).reset_index()
    else:
        raise ValueError(stage)
    return ex, spec


# ----------------------------------------------------------------------------- freeze / gate
def verify_go(stage: str) -> None:
    gf, mf = go_flag(stage), manifest(stage)
    if not gf.exists() or not mf.exists():
        raise RuntimeError(f"{stage} execution blocked: GO.flag or manifest missing.")
    if gf.read_text(encoding="utf-8").strip() != "sha256:" + R.sha256_file(mf):
        raise RuntimeError(f"{stage} execution blocked: GO.flag not bound to the frozen manifest.")
    for rel, h in json.loads(mf.read_text(encoding="utf-8"))["files"].items():
        if R.sha256_file(ROOT / rel) != h:
            raise RuntimeError(f"{stage} execution blocked: {rel} changed since freezing.")


def freeze(stage: str) -> str:
    S = stage.upper()
    feat = {"dw7": ["results/tables/ext_DW7_features.csv", "src/ext_dw7_features.py"],
            "dw8": ["results/tables/ext_DW8_features.csv", "src/ext_dw8_features.py"],
            "dw9": ["results/tables/ext_DW9_embeddings.csv", "src/ext_dw9_embed.py", "results/models/ext_RS1_NP_followup_241001.pt", "data/external/s2/dw2_model_input.csv"],
            "dw10": ["results/tables/ext_DW10_embeddings.csv", "src/ext_dw10_embed.py", "data/external/s2/dw2_model_input.csv", "results/tables/ext_DW9_embeddings.csv", "results/tables/ext_DW9_predictions.csv"]
            + [f"results/models/ext_RS1_NP_followup_24{1000 + k}.pt" for k in range(2, 11)]}[stage]
    files = [f"ops/prereg_{S}.md", f"ops/prereg_{S}.sha"] + feat + [
        "src/ext_dw10_run.py", "src/ext_dw2_models.py", "src/ext_dw4_models.py", "src/ext_dw2c_run.py", "src/ext_dw3_eval.py", "results/tables/ext_DW4_features_claude.csv",
        "results/tables/ext_DW6_features.csv", "results/tables/ext_DW4_predictions.csv", "results/tables/ext_DW6_predictions.csv", "results/tables/ext_DW2c_predictions.csv",
        "results/tables/ext_DW4_clusters.csv"]
    files += [f"results/tables/{v}" for v in R.TABLE_NAMES["dw2"].values()]
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    files += sorted(set(str(p).replace("\\", "/") for p in coh["curve_path"]))
    payload = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "files": {f: R.sha256_file(ROOT / f) for f in files}}
    sdir(stage).mkdir(parents=True, exist_ok=True)
    mf = manifest(stage)
    tmp = mf.with_suffix(".tmp")
    with builtins.open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
    os.replace(tmp, mf)
    return R.sha256_file(mf)


# ----------------------------------------------------------------------------- worker-side fit
def fit_spec(cell_id, target_name, spec, train, test, cell_pool, pool_groups, inner_folds, near_pool, near_cohort):
    tcol = TARGET_COLS[target_name]
    for c in test.columns:
        if c.startswith("date_") or c in {"heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy", "observed"}:
            raise ValueError(f"isolation violation: {c}")
    train = train.reset_index(drop=True).copy()
    test = test.reset_index(drop=True).copy()

    def cf_base(rows, pool):
        out = []
        for r in rows.itertuples():
            sub = pool[(pool["year"] != r.year) & (~pool["station_id"].isin(near_pool.get(int(r.station_id), set()))) &
                       (~((pool["station_id"] == r.station_id) & (pool["year"] == r.year)))]
            out.append(get_climatology_prediction(sub, str(r.state), tcol)[0])
        return np.array(out)

    te_base = np.array([get_climatology_prediction(cell_pool, str(r.state), tcol)[0] for r in test.itertuples()])
    train["res"] = train[tcol].values - cf_base(train, cell_pool)
    folds = inner_folds[inner_folds["outer_cell_id"] == cell_id]
    sum_err = {m[0]: {a: 0.0 for a in RIDGE_PENALTIES} for m in spec}
    n_rows = {m[0]: {a: 0 for a in RIDGE_PENALTIES} for m in spec}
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
        cache = {}
        for name, cols, flag, _fb in spec:
            dv, dt = (dv0[dv0[flag]].copy(), dt0[dt0[flag]].copy()) if flag else (dv0.copy(), dt0.copy())
            if len(dv) == 0 or len(dt) < 5:
                continue
            key = flag or "__all__"
            if key not in cache:
                cache[key] = (np.array([get_climatology_prediction(ipool, str(r.state), tcol)[0] for r in dv.itertuples()]), cf_base(dt, ipool))
            bva, btr = cache[key]
            Xt, (Xv,) = _impute_scale(dt[cols].values.astype(float), [dv[cols].values.astype(float)])
            yt = dt[tcol].values - btr
            for a in RIDGE_PENALTIES:
                p = bva + Ridge(alpha=a, random_state=42).fit(Xt, yt).predict(Xv)
                sum_err[name][a] += float(np.abs(p - dv[tcol].values).sum())
                n_rows[name][a] += len(dv)
    best = {n: min(RIDGE_PENALTIES, key=lambda a: ((sum_err[n][a] / n_rows[n][a]) if n_rows[n][a] else np.inf, -a)) for n in sum_err}
    pred, used_fb = {}, {}
    for name, cols, flag, fb in spec:
        dt = train[train[flag]] if flag else train
        Xt, (Xe,) = _impute_scale(dt[cols].values.astype(float), [test[cols].values.astype(float)])
        p = te_base + Ridge(alpha=best[name], random_state=42).fit(Xt, dt["res"].values).predict(Xe)
        if flag:
            ok = test[flag].values.astype(bool)
            used_fb[name] = ~ok
            pred[name] = np.where(ok, p, pred[fb]) if fb else np.where(ok, p, np.nan)
        else:
            used_fb[name] = np.zeros(len(test), dtype=bool)
            pred[name] = p
    rows = []
    for i, r in enumerate(test.itertuples()):
        for name, *_ in spec:
            rows.append({"cell_id": cell_id, "station_id": int(r.station_id), "year": int(r.year), "target": target_name, "model": name, "prediction": float(pred[name][i]),
                         "baseline_value": float(te_base[i]), "fallback_used": bool(used_fb[name][i]), "selected_penalty": float(best[name])})
    return rows


def worker_main(pack_path: str, out_path: str) -> None:
    with R._REAL_OPEN(pack_path, "rb") as f:
        pack = pickle.load(f)
    h = pack["header"]
    gf = go_flag(h["stage"])
    if h["cohort"] == "dw2" and (not gf.exists() or gf.read_text(encoding="utf-8").strip() != h["go_sha"]):
        raise RuntimeError("worker: GO gate failed")
    R.install_sandbox(pack["curve_paths"])
    rows = fit_spec(h["cell_id"], h["target"], pack["spec"], pack["train_cohort"], pack["test_cohort"], pack["cell_pool"], pack["pool_groups"], pack["inner_folds"],
                    pack["near_pool"], pack["near_cohort"])
    tmp = out_path + ".tmp"
    with R._REAL_OPEN(tmp, "w", encoding="utf-8") as f:
        json.dump({"status": "OK", "predictions": rows}, f)
    os.replace(tmp, out_path)


# ----------------------------------------------------------------------------- parent
def build_pack(tables, stage, extra, spec, cell_id, target, tag):
    pack = R.build_pack(tables, cell_id, target, "dw2")
    flags = [m[2] for m in spec if m[2]]
    for k in ("train_cohort", "test_cohort"):
        pack[k] = pack[k].merge(extra, on=["station_id", "year"], how="left")
        for fl in set(flags):
            pack[k][fl] = pack[k][fl].fillna(False).astype(bool)
    pack["spec"] = spec
    gf = go_flag(stage)
    pack["header"].update({"stage": stage, "tag": tag, "go_sha": gf.read_text(encoding="utf-8").strip() if gf.exists() else ""})
    return pack


def run_pack(stage, pack, tag):
    pp, op = R.PACKS / f"{tag}.pkl", R.DW2_DIR / "worker_out" / f"{tag}.json"
    (R.DW2_DIR / "worker_out").mkdir(parents=True, exist_ok=True)
    R.PACKS.mkdir(parents=True, exist_ok=True)
    if op.exists():
        op.unlink()
    with open(pp, "wb") as f:
        pickle.dump(pack, f)
    r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw10_run.py"), stage, "--worker", str(pp), str(op)], cwd=str(ROOT), capture_output=True, text=True,
                       timeout=R.WATCHDOG_SECONDS)
    if r.returncode != 0 or not op.exists():
        return {"status": "FAILED", "error": (r.stderr or "")[-2000:]}
    return json.loads(op.read_text(encoding="utf-8"))


def out_name(stage, parity):
    return f"ext_{stage.upper()}{'_parity' if parity else ''}_predictions.csv"


def run_all(stage, parity=False, workers=3):
    verify_go(stage)
    tables = R.load_tables("dw2")
    extra, spec = stage_extra(stage, parity)
    targets = ["heading"] if parity else STAGE_TARGETS[stage]
    jobs = [(c, t) for c in tables["outer"]["cell_id"] for t in targets]
    suffix = "_par" if parity else ""

    def one(job):
        c, t = job
        t0 = time.time()
        tag = f"{stage}{suffix}_{c}_{t}"
        out = run_pack(stage, build_pack(tables, stage, extra, spec, c, t, tag), tag)
        if out.get("status") != "OK":
            raise RuntimeError(f"{stage} worker failed for {c} {t}: {out.get('error')}")
        print(c, t, f"{time.time() - t0:.1f}s", flush=True)
        return out["predictions"]

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, jobs))
    allp = [r for rows in res for r in rows]
    pd.DataFrame(allp).to_csv(T / out_name(stage, parity), index=False)
    print("saved", out_name(stage, parity), len(allp))


# ----------------------------------------------------------------------------- evaluation
def load_joined(stage, parity=False):
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    cm = dict(zip(*pd.read_csv(T / "ext_DW4_clusters.csv")[["station_id", "cluster_id"]].T.values))
    p = pd.read_csv(T / out_name(stage, parity))
    col = {"heading": "heading_doy", "yellow_ripeness": "yellow_ripeness_doy", "harvest": "harvest_doy"}
    obs = {e: {(int(r.station_id), int(r.year)): float(getattr(r, c)) for r in coh.itertuples()} for e, c in col.items()}
    p["observed"] = [obs[t][(int(s), int(y))] for t, s, y in zip(p["target"], p["station_id"], p["year"])]
    p["cluster_id"] = p["station_id"].map(cm)
    keys = set(zip(coh["station_id"].astype(int), coh["year"].astype(int)))
    assert len(p) == len(p.drop_duplicates(["station_id", "year", "target", "model"]))
    for (t, m), sub in p.groupby(["target", "model"]):
        assert set(zip(sub["station_id"].astype(int), sub["year"].astype(int))) == keys and np.isfinite(sub["prediction"]).all(), (t, m)
    return p, coh


def sealed_reference(coh):
    """sealed M1, M2 (DW2c), M5, M6 (DW4), M8 (DW6; NaN -> DW4 M6) predictions with observed and cluster columns"""
    cm = dict(zip(*pd.read_csv(T / "ext_DW4_clusters.csv")[["station_id", "cluster_id"]].T.values))
    d2 = pd.read_csv(T / "ext_DW2c_predictions.csv")
    d4 = pd.read_csv(T / "ext_DW4_predictions.csv")
    d6 = pd.read_csv(T / "ext_DW6_predictions.csv")
    m6 = d4[d4["model"] == "M6"]
    m8 = d6[d6["model"] == "M8"].merge(m6[["station_id", "year", "target", "prediction"]], on=["station_id", "year", "target"], suffixes=("", "_d4"))
    m8["prediction"] = m8["prediction"].fillna(m8["prediction_d4"])
    ref = pd.concat([d2[d2["model"].isin(["M1", "M2"])], d4[d4["model"].isin(["M5", "M6"])], m8[d6.columns]])[["station_id", "year", "target", "model", "prediction", "fallback_used"]]
    col = {"heading": "heading_doy", "yellow_ripeness": "yellow_ripeness_doy", "harvest": "harvest_doy"}
    obs = {e: {(int(r.station_id), int(r.year)): float(getattr(r, c)) for r in coh.itertuples()} for e, c in col.items()}
    ref["observed"] = [obs[t][(int(s), int(y))] for t, s, y in zip(ref["target"], ref["station_id"], ref["year"])]
    ref["cluster_id"] = ref["station_id"].map(cm)
    return ref


def contrast(df, a, b):
    d = boot(df, a, b)
    ae = df.assign(ae=(df["prediction"] - df["observed"]).abs()).groupby(["model", "year"])["ae"].mean().unstack(0)
    d["years_b_better"] = int((ae[a] - ae[b] > 0).sum())
    d["year_deltas"] = {int(y): float(v) for y, v in (ae[a] - ae[b]).items()}
    return d


def evaluate(stage, parity=False):
    verify_go(stage)
    p, coh = load_joined(stage, parity)
    ref = sealed_reference(coh)
    allp = pd.concat([p[~p["model"].isin(["M1", "M2"])][ref.columns], ref])
    out = {"stage": stage, "parity": parity, "n_rows": int(len(coh))}
    if stage == "dw8":
        pairs = [("M6", "M6L"), ("M5", "M5L"), ("M8", "M8L")]
        out["endpoints"] = {}
        for e in (["heading"] if parity else STAGE_TARGETS[stage]):
            sub = allp[allp["target"] == e]
            out["endpoints"][e] = {f"{a}_minus_{b}": contrast(sub, a, b) for a, b in pairs}
        if parity:
            # zero-correction parity: predictions and penalties of M5L/M6L/M8L equal the sealed M5/M6/M8
            pen = {}
            for a, b in pairs:
                m = p[p["model"] == b].merge(ref[ref["model"] == a][["station_id", "year", "target", "prediction"]], on=["station_id", "year", "target"], suffixes=("", "_sealed"))
                out.setdefault("parity_max_abs_diff", {})[b] = float((m["prediction"] - m["prediction_sealed"]).abs().max())
            sealed_pen = pd.read_csv(T / "ext_DW4_predictions.csv")
            for a, b in (("M5", "M5L"), ("M6", "M6L")):
                x = p[p["model"] == b][["cell_id", "target", "selected_penalty"]].drop_duplicates()
                y = sealed_pen[sealed_pen["model"] == a][["cell_id", "target", "selected_penalty"]].drop_duplicates()
                mm = x.merge(y, on=["cell_id", "target"], suffixes=("", "_sealed"))
                out.setdefault("parity_penalty_mismatches", {})[b] = int((mm["selected_penalty"] != mm["selected_penalty_sealed"]).sum())
        else:
            h = out["endpoints"]["heading"]["M6_minus_M6L"]
            out["continuation_rule_met"] = bool(h["point_delta"] >= 0.25 and h["years_b_better"] >= 4)
            out["fallback_rows"] = {m: int(p[(p["target"] == "heading") & (p["model"] == m)]["fallback_used"].sum()) for m in ("M5L", "M6L", "M8L")}
    elif stage == "dw9":
        out["endpoints"] = {}
        for e in STAGE_TARGETS[stage]:
            sub = allp[allp["target"] == e]
            out["endpoints"][e] = {"M6_minus_M9": contrast(sub, "M6", "M9"), "M6_minus_M9n": contrast(sub, "M6", "M9n"), "M2_minus_M9n": contrast(sub, "M2", "M9n")}
        h = out["endpoints"]["heading"]["M6_minus_M9"]
        out["continuation_rule_met"] = bool(h["point_delta"] >= 0.25 and h["years_b_better"] >= 4)
        out["fallback_rows"] = {m: int(p[(p["target"] == "heading") & (p["model"] == m)]["fallback_used"].sum()) for m in ("M9",)}
    elif stage == "dw10":
        sub = allp[allp["target"] == "heading"]
        names = [f"M9_{k}" for k in CKPTS]
        d9 = pd.read_csv(T / "ext_DW9_predictions.csv")
        d9 = d9[(d9["model"] == "M9") & (d9["target"] == "heading")].copy()
        d9 = d9.merge(coh[["station_id", "year"]], on=["station_id", "year"])
        piv = sub[sub["model"].isin(names)].pivot_table(index=["station_id", "year"], columns="model", values="prediction")
        base_rows = sub[sub["model"] == "M6"][["station_id", "year", "target", "observed", "cluster_id", "fallback_used"]].copy()
        for nm, cols, extra_p in (("E9", names, None), ("E10", names, d9)):
            m = piv[cols].mean(axis=1) if extra_p is None else (piv[cols].sum(axis=1) + extra_p.set_index(["station_id", "year"])["prediction"]) / (len(cols) + 1)
            e = base_rows.copy()
            e["model"] = nm
            e["prediction"] = [float(m.loc[(int(a), int(b))]) for a, b in zip(e["station_id"], e["year"])]
            e["fallback_used"] = False
            allp = pd.concat([allp, e[allp.columns]])
        sub = allp[allp["target"] == "heading"]
        out["per_checkpoint"] = {m: contrast(sub, "M6", m) for m in names}
        gains = np.array([out["per_checkpoint"][m]["point_delta"] for m in names])
        out["ensembles"] = {m: contrast(sub, "M6", m) for m in ("E9", "E10")}
        for m in ("E9", "E10"):
            s_ = sub[sub["model"] == m]
            err = (s_["prediction"] - s_["observed"]).abs()
            out["ensembles"][m].update({"rmse": float(np.sqrt(((s_["prediction"] - s_["observed"]) ** 2).mean())), "within3": float((err <= 3).mean()), "within6": float((err <= 6).mean())})
        e9 = out["ensembles"]["E9"]
        out["replication"] = {"median_gain": float(np.median(gains)), "n_positive": int((gains > 0).sum()), "e9_gain": e9["point_delta"], "e9_years_better": e9["years_b_better"],
                              "replicated": bool(np.median(gains) >= 0.15 and (gains > 0).sum() >= 7 and e9["point_delta"] >= 0.25 and e9["years_b_better"] >= 4)}
        out["fallback_rows"] = {m: int(p[(p["target"] == "heading") & (p["model"] == m)]["fallback_used"].sum()) for m in names}
    elif stage == "dw7":
        sub = allp[allp["target"] == "heading"]
        out["table"] = {}
        for tau in TAUS:
            row = {}
            for m in (f"M2_{tau}", f"M5_{tau}", f"M6_{tau}"):
                s = sub[sub["model"] == m]
                row[m] = {"mae": float((s["prediction"] - s["observed"]).abs().mean()), "fallback_rows": int(s["fallback_used"].sum())}
            row["contrasts"] = {"M1_minus_M2": contrast(sub, "M1", f"M2_{tau}"), "M1_minus_M5": contrast(sub, "M1", f"M5_{tau}"), "M5_minus_M6": contrast(sub, f"M5_{tau}", f"M6_{tau}")}
            row["share_heading_le_tau"] = float((coh["heading_doy"] <= tau).mean())
            lead = coh.set_index(["station_id", "year"])["heading_doy"] - tau
            ok = {k for k, v in lead.items() if v >= 10}
            exs = sub[[(int(s), int(y)) in ok for s, y in zip(sub["station_id"], sub["year"])]]
            row["lead_ge_10"] = {"n": len(ok), **{m: float((exs[exs["model"] == m]["prediction"] - exs[exs["model"] == m]["observed"]).abs().mean()) for m in ("M1", "M2", "M6", f"M2_{tau}", f"M5_{tau}", f"M6_{tau}")}}
            out["table"][tau] = row
        out["sealed_full_season_heading_mae"] = {m: float((sub[sub["model"] == m]["prediction"] - sub[sub["model"] == m]["observed"]).abs().mean()) for m in ("M1", "M2", "M5", "M6")}
        out["per_year_mae"] = {m: (sub[sub["model"] == m].assign(ae=lambda d: (d["prediction"] - d["observed"]).abs()).groupby("year")["ae"].mean().to_dict())
                               for m in ["M1"] + [f"{k}_{t}" for t in TAUS for k in ("M2", "M5", "M6")]}
    # consistency of the re-fitted base models with the sealed DW2c
    d2 = pd.read_csv(T / "ext_DW2c_predictions.csv")
    cons = p[p["model"].isin(["M1", "M2"])].merge(d2[["station_id", "year", "target", "model", "prediction"]], on=["station_id", "year", "target", "model"], suffixes=("", "_sealed"))
    out["consistency_M1_M2_vs_DW2c_max_abs"] = float((cons["prediction"] - cons["prediction_sealed"]).abs().max())
    name = f"verdict{'_parity' if parity else ''}.json"
    (sdir(stage) / name).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dw7", "dw8", "dw9", "dw10"])
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--worker", nargs=2)
    a = ap.parse_args()
    if a.freeze:
        print("manifest sha256:", freeze(a.stage))
    elif a.worker:
        worker_main(*a.worker)
    elif a.run:
        run_all(a.stage, a.parity)
    elif a.eval:
        print(json.dumps(evaluate(a.stage, a.parity), indent=1, default=float))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
