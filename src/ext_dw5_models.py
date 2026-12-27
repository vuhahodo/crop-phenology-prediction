"""src/ext_dw5_models.py - DW5 candidates K0-K5 and the nested-selector scores (prereg_DW5 v2 sections 2-3; Claude).
K0 = M1 (lat, elevation); K1 = M2 (+12 NDVI features); K2 = M6 (K1 + 8 weather); K3 = gradient boosting on K1+weather features;
K4 = ridge on lat/elevation + double-logistic features; K5 = K4 + weather.  All predict the M0-residual (cross-fitted baselines, amendment A2 inner folds,
pooled-MAE penalty rule over the 8 inner folds).  Fallbacks (rows stay in the denominator): K2 -> K1 and K3 -> K1 when weather is incomplete;
K4 -> K0 when no double-logistic fit; K5 -> K4 -> K0.
Selector (heading): candidate score = pooled MAE over the A2 inner LEAVE-ONE-YEAR-OUT validation rows (identical rows for all candidates, fallback predictions
substituted where a candidate lacks features); lowest score wins, ties in the order K0, K1, K3, K4, K2, K5.
"""
from __future__ import annotations

from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

from src.ext_dw2_models import M1_COLS, M2_COLS, RIDGE_PENALTIES, TARGET_COLS, get_climatology_prediction
from src.ext_dw4_models import W_COLS, _impute_scale

DL_COLS = ["t1", "t2", "c1", "c2", "a", "b", "peak_fit", "half_fit", "rmse"]
CANDS = ["K0", "K1", "K2", "K3", "K4", "K5"]
TIE_ORDER = ["K0", "K1", "K3", "K4", "K2", "K5"]
SPEC = {  # name: (columns, requires_weather, requires_dl, learner, fallback)
    "K0": (M1_COLS, False, False, "ridge", None),
    "K1": (M2_COLS, False, False, "ridge", None),
    "K2": (M2_COLS + W_COLS, True, False, "ridge", "K1"),
    "K3": (M2_COLS + W_COLS, True, False, "gbm", "K1"),
    "K4": (M1_COLS + DL_COLS, False, True, "ridge", "K0"),
    "K5": (M1_COLS + DL_COLS + W_COLS, True, True, "ridge", "K4"),
}


def _avail(df: pd.DataFrame, name: str) -> np.ndarray:
    _, rw, rd, _, _ = SPEC[name]
    m = np.ones(len(df), dtype=bool)
    if rw:
        m &= df["w_ok"].values.astype(bool)
    if rd:
        m &= df["k4_ok"].values.astype(bool)
    return m


def _fit_predict(name: str, Tm: pd.DataFrame, res: np.ndarray, Vm: pd.DataFrame, alpha: float) -> np.ndarray:
    cols, _, _, learner, _ = SPEC[name]
    Xt, (Xv,) = _impute_scale(Tm[cols].values.astype(float), [Vm[cols].values.astype(float)])
    if learner == "ridge":
        return Ridge(alpha=alpha, random_state=42).fit(Xt, res).predict(Xv)
    return GradientBoostingRegressor(max_depth=2, n_estimators=100, learning_rate=0.05, subsample=1.0, random_state=0).fit(Xt, res).predict(Xv)


def fit_cell_candidates(cell_id: str, target_name: str, train: pd.DataFrame, test: pd.DataFrame, cell_pool: pd.DataFrame, pool_groups: pd.DataFrame,
                        inner_folds: pd.DataFrame, near_pool: Dict[int, Set[int]], near_cohort: Dict[int, Set[int]]):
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
    # ---- pass 1: per inner fold predictions for every candidate and penalty
    fold_data: List[Dict[str, Any]] = []
    for f in folds.itertuples():
        hy, hg = int(f.held_out_year), int(f.held_out_group)
        if f.fold_type == "leave_year_out":
            vm = train["year"] == hy
            tm = train["year"] != hy
            ipool = cell_pool[cell_pool["year"] != hy]
        else:
            vm = train["spatial_group"] == hg
            vst = set(train[vm]["station_id"])
            bp, bc = set(), set()
            for s in vst:
                bp |= near_pool.get(s, set())
                bc |= near_cohort.get(s, set())
            gp = set(pool_groups[pool_groups["spatial_group"] == hg]["station_id"])
            ipool = cell_pool[~cell_pool["station_id"].isin(gp | bp)]
            tm = ~train["station_id"].isin(set(train[train["spatial_group"] == hg]["station_id"]) | bc)
        dv, dt = train[vm].copy(), train[tm].copy()
        if len(dv) == 0 or len(dt) < 5:
            continue
        bva = np.array([get_climatology_prediction(ipool, str(r.state), tcol)[0] for r in dv.itertuples()])
        btr = []
        for r in dt.itertuples():
            sub = ipool[(ipool["year"] != r.year) & (~ipool["station_id"].isin(near_pool.get(int(r.station_id), set()))) &
                        (~((ipool["station_id"] == r.station_id) & (ipool["year"] == r.year)))]
            btr.append(get_climatology_prediction(sub, str(r.state), tcol)[0])
        res_t = dt[tcol].values - np.array(btr)
        preds: Dict[str, Dict[float, np.ndarray]] = {}
        for name in CANDS:
            av_v, av_t = _avail(dv, name), _avail(dt, name)
            preds[name] = {}
            alphas = RIDGE_PENALTIES if SPEC[name][3] == "ridge" else [0.0]
            for a in alphas:
                p = np.full(len(dv), np.nan)
                if av_v.any() and av_t.sum() >= 5:
                    p[av_v] = bva[av_v] + _fit_predict(name, dt[av_t], res_t[av_t], dv[av_v], a)
                preds[name][a] = p
        fold_data.append({"type": f.fold_type, "obs": dv[tcol].values, "base": bva, "preds": preds, "avail": {n: _avail(dv, n) for n in CANDS}})
    # ---- penalty selection per candidate: pooled MAE over the rows the candidate itself predicts, all folds
    best_alpha: Dict[str, float] = {}
    for name in CANDS:
        alphas = RIDGE_PENALTIES if SPEC[name][3] == "ridge" else [0.0]
        score = {}
        for a in alphas:
            e = np.concatenate([np.abs(fd["preds"][name][a] - fd["obs"])[fd["avail"][name]] for fd in fold_data]) if fold_data else np.array([np.inf])
            e = e[~np.isnan(e)]
            score[a] = float(e.mean()) if len(e) else np.inf
        best_alpha[name] = min(alphas, key=lambda a: (score[a], -a))

    def full_pred(fd, name):          # prediction on every validation row, with the fallback chain
        p = fd["preds"][name][best_alpha[name]].copy()
        fb = SPEC[name][4]
        if fb is not None:
            miss = np.isnan(p)
            if miss.any():
                p[miss] = full_pred(fd, fb)[miss]
        return np.where(np.isnan(p), fd["base"], p)          # a row that no candidate can predict falls back to M0
    selector_score = {}
    for name in CANDS:
        errs = np.concatenate([np.abs(full_pred(fd, name) - fd["obs"]) for fd in fold_data if fd["type"] == "leave_year_out"])
        selector_score[name] = float(errs.mean())
    selected = min(TIE_ORDER, key=lambda n: (round(selector_score[n], 12), TIE_ORDER.index(n)))
    # ---- outer fits and predictions
    out_pred: Dict[str, np.ndarray] = {}
    out_fb: Dict[str, np.ndarray] = {}
    for name in CANDS:
        av_te, av_tr = _avail(test, name), _avail(train, name)
        p = np.full(len(test), np.nan)
        if av_te.any() and av_tr.sum() >= 5:
            p[av_te] = te_base[av_te] + _fit_predict(name, train[av_tr], train["res"].values[av_tr], test[av_te], best_alpha[name])
        out_pred[name] = p
    def resolve(name):
        p = out_pred[name].copy()
        fbn = SPEC[name][4]
        used = np.zeros(len(test), dtype=bool)
        if fbn is not None:
            miss = np.isnan(p)
            if miss.any():
                q, _ = resolve(fbn)
                p[miss] = q[miss]
                used = miss
        return np.where(np.isnan(p), te_base, p), used
    rows: List[Dict[str, Any]] = []
    for name in CANDS:
        p, used = resolve(name)
        for i, r in enumerate(test.itertuples()):
            rows.append({"cell_id": cell_id, "station_id": int(r.station_id), "year": int(r.year), "target": target_name, "model": name, "prediction": float(p[i]),
                         "baseline_value": float(te_base[i]), "fallback_used": bool(used[i]), "selected_penalty": best_alpha[name]})
    return rows, {"selector_score": selector_score, "selected": selected, "best_alpha": best_alpha}
