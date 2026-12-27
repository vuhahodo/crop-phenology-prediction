"""src/ext_dw4_models.py - DW4 weather models (M5, M6, M7) fitted inside the DW2 outer/inner design (prereg_DW4 v2; Claude).
Ridge machinery = the DW2B library logic (A2 inner folds, cross-fitted baselines, pooled-MAE penalty rule), generalised to extra feature columns.
Models: M1, M2 (re-fitted here for the fallbacks and as a consistency check against the sealed DW2 predictions), M5 = M1 + 8 weather features,
M6 = M2 + 8 weather features, M7 = simple retrospective thermal-time heuristic (heading only).
Implementation decisions fixed before any DW4 outcome was computed (documented in ops/DW4/implementation_notes.md):
 - M5/M6 are trained and penalty-scored on rows with complete weather features (w_ok); a test row without complete weather gets M1 (M5) / M2 (M6)
   (counted, row stays in the denominator);
 - M7: theta minimises the weighted MAE over the permitted pool rows (cell pool, same state if >= 10 eligible rows, else national) with weights
   1 / (number of phenology stations mapped to that row's climate station); eligible = distance <= 30 km and no missing TMK day in DOY 1..212;
   predicted DOY = first calendar day with G(d) >= theta (grid 50..1500 step 5, ties -> smaller theta); no crossing / empty pool -> M0 (counted).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.ext_dw2_models import (M1_COLS, M2_COLS, RIDGE_PENALTIES, TARGET_COLS, get_climatology_prediction)

W_COLS = ["G_60", "G_90", "G_120", "G_150", "tmk_mean_feb", "tmk_mean_mar", "tmk_mean_apr", "tmk_mean_may"]
M5_COLS = M1_COLS + W_COLS
M6_COLS = M2_COLS + W_COLS
THETA_GRID = np.arange(50, 1501, 5, dtype=float)


def _impute_scale(Xtr, Xte_list):
    mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    Xtr_i = np.where(np.isnan(Xtr), mu, Xtr)
    sc = StandardScaler().fit(Xtr_i)
    return sc.transform(Xtr_i), [sc.transform(np.where(np.isnan(X), mu, X)) for X in Xte_list]


def fit_theta(pool_rows: pd.DataFrame, g_by_key: Dict[tuple, np.ndarray], weights: Dict[tuple, float]) -> float:
    """theta minimising the weighted MAE of first-crossing-day predictions over eligible pool rows."""
    ks = [(int(s), int(y)) for s, y in zip(pool_rows["station_id"], pool_rows["year"]) if (int(s), int(y)) in g_by_key]
    if not ks:
        return np.nan
    lut = {(int(s), int(y)): float(h) for s, y, h in zip(pool_rows["station_id"], pool_rows["year"], pool_rows["heading_doy"])}
    obs = np.array([lut[k] for k in ks])
    w = np.array([weights[k] for k in ks], dtype=float)
    cross = np.stack([np.searchsorted(g_by_key[k], THETA_GRID, side="left") + 1.0 for k in ks])        # (rows, thetas), DOY of first G >= theta
    cross[np.stack([g_by_key[k][-1] < THETA_GRID for k in ks])] = np.nan                               # never reached within DOY 1..212
    err = np.abs(cross - obs[:, None])
    wmae = np.where(np.isnan(err), np.inf, err * w[:, None]).sum(axis=0) / w.sum()
    if not np.isfinite(wmae).any():
        return np.nan
    return float(THETA_GRID[int(np.argmin(wmae))])             # argmin returns the smallest theta among ties


def fit_and_predict_cell_w(cell_id: str, target_name: str, train_cohort: pd.DataFrame, test_cohort: pd.DataFrame, cell_pool: pd.DataFrame,
                           pool_groups_df: pd.DataFrame, inner_folds_df: pd.DataFrame, near_pool_for_cohort: Dict[int, Set[int]],
                           near_cohort_for_cohort: Dict[int, Set[int]], g_by_key: Dict[tuple, np.ndarray], weights: Dict[tuple, float]):
    tcol = TARGET_COLS[target_name]
    for col in test_cohort.columns:
        if col.startswith("date_") or col in {"heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy", "observed"}:
            raise ValueError(f"isolation violation: {col}")
    # --- outer baselines
    test_base = {}
    for r in test_cohort.itertuples():
        test_base[(int(r.station_id), int(r.year))] = get_climatology_prediction(cell_pool, str(r.state), tcol)[0]
    tr_base = []
    for r in train_cohort.itertuples():
        nps = near_pool_for_cohort.get(int(r.station_id), set())
        sub = cell_pool[(cell_pool["year"] != r.year) & (~cell_pool["station_id"].isin(nps)) &
                        (~((cell_pool["station_id"] == r.station_id) & (cell_pool["year"] == r.year)))]
        tr_base.append(get_climatology_prediction(sub, str(r.state), tcol)[0])
    train_cohort = train_cohort.copy()
    train_cohort["outer_baseline"] = tr_base
    train_cohort["outer_residual"] = train_cohort[tcol] - train_cohort["outer_baseline"]
    folds = inner_folds_df[inner_folds_df["outer_cell_id"] == cell_id]
    scores_log: List[Dict[str, Any]] = []

    def select_alpha(name: str, cols: List[str], need_w: bool) -> float:
        sum_err = {a: 0.0 for a in RIDGE_PENALTIES}
        n_rows = {a: 0 for a in RIDGE_PENALTIES}
        for f in folds.itertuples():
            hy, hg = int(f.held_out_year), int(f.held_out_group)
            if f.fold_type == "leave_year_out":
                vm = train_cohort["year"] == hy
                tm = train_cohort["year"] != hy
                ipool = cell_pool[cell_pool["year"] != hy]
            else:
                vm = train_cohort["spatial_group"] == hg
                vst = set(train_cohort[vm]["station_id"])
                bp, bc = set(), set()
                for s in vst:
                    bp |= near_pool_for_cohort.get(s, set())
                    bc |= near_cohort_for_cohort.get(s, set())
                gp = set(pool_groups_df[pool_groups_df["spatial_group"] == hg]["station_id"])
                ipool = cell_pool[~cell_pool["station_id"].isin(gp | bp)]
                ex = set(train_cohort[train_cohort["spatial_group"] == hg]["station_id"]) | bc
                tm = ~train_cohort["station_id"].isin(ex)
            dv, dt = train_cohort[vm].copy(), train_cohort[tm].copy()
            if need_w:
                dv, dt = dv[dv["w_ok"]], dt[dt["w_ok"]]
            if len(dv) == 0 or len(dt) < 5:
                continue
            dv["base"] = [get_climatology_prediction(ipool, str(r.state), tcol)[0] for r in dv.itertuples()]
            tb = []
            for r in dt.itertuples():
                nps = near_pool_for_cohort.get(int(r.station_id), set())
                sub = ipool[(ipool["year"] != r.year) & (~ipool["station_id"].isin(nps)) &
                            (~((ipool["station_id"] == r.station_id) & (ipool["year"] == r.year)))]
                tb.append(get_climatology_prediction(sub, str(r.state), tcol)[0])
            dt["base"] = tb
            Xt, (Xv,) = _impute_scale(dt[cols].values.astype(float), [dv[cols].values.astype(float)])
            yt = (dt[tcol] - dt["base"]).values
            for a in RIDGE_PENALTIES:
                p = dv["base"].values + Ridge(alpha=a, random_state=42).fit(Xt, yt).predict(Xv)
                e = np.abs(p - dv[tcol].values)
                sum_err[a] += float(e.sum())
                n_rows[a] += len(dv)
        score = {a: (sum_err[a] / n_rows[a] if n_rows[a] else np.inf) for a in RIDGE_PENALTIES}
        best = min(RIDGE_PENALTIES, key=lambda a: (score[a], -a))
        for a in RIDGE_PENALTIES:
            scores_log.append({"cell_id": cell_id, "target": target_name, "model": name, "penalty": a, "pooled_inner_mae": score[a], "selected": a == best})
        return best

    alphas = {"M1": select_alpha("M1", M1_COLS, False), "M2": select_alpha("M2", M2_COLS, False),
              "M5": select_alpha("M5", M5_COLS, True), "M6": select_alpha("M6", M6_COLS, True)}
    preds_res = {}
    for name, cols, need_w in (("M1", M1_COLS, False), ("M2", M2_COLS, False), ("M5", M5_COLS, True), ("M6", M6_COLS, True)):
        dt = train_cohort[train_cohort["w_ok"]] if need_w else train_cohort
        Xt, (Xe,) = _impute_scale(dt[cols].values.astype(float), [test_cohort[cols].values.astype(float)])
        preds_res[name] = Ridge(alpha=alphas[name], random_state=42).fit(Xt, dt["outer_residual"].values).predict(Xe)
    # --- M7 (heading only)
    theta_cache: Dict[str, float] = {}
    rows: List[Dict[str, Any]] = []
    for i, r in enumerate(test_cohort.reset_index(drop=True).itertuples()):
        key = (int(r.station_id), int(r.year))
        b = test_base[key]
        base_row = {"cell_id": cell_id, "station_id": key[0], "year": key[1], "target": target_name, "baseline_value": b}
        p1, p2 = b + preds_res["M1"][i], b + preds_res["M2"][i]
        rows.append({**base_row, "model": "M0", "prediction": b, "fallback_used": False, "selected_penalty": np.nan})
        rows.append({**base_row, "model": "M1", "prediction": p1, "fallback_used": False, "selected_penalty": alphas["M1"]})
        rows.append({**base_row, "model": "M2", "prediction": p2, "fallback_used": False, "selected_penalty": alphas["M2"]})
        ok = bool(r.w_ok)
        rows.append({**base_row, "model": "M5", "prediction": (b + preds_res["M5"][i]) if ok else p1, "fallback_used": not ok, "selected_penalty": alphas["M5"]})
        rows.append({**base_row, "model": "M6", "prediction": (b + preds_res["M6"][i]) if ok else p2, "fallback_used": not ok, "selected_penalty": alphas["M6"]})
        if target_name == "heading":
            p7, fb7, th = b, True, np.nan
            if key in g_by_key:
                st = str(r.state)
                pool_state = cell_pool[cell_pool["state"] == st]
                n_el = sum(1 for s, y in zip(pool_state["station_id"], pool_state["year"]) if (int(s), int(y)) in g_by_key)
                ck = st if n_el >= 10 else "__national__"
                if ck not in theta_cache:
                    theta_cache[ck] = fit_theta(pool_state if n_el >= 10 else cell_pool, g_by_key, weights)
                th = theta_cache[ck]
                if not np.isnan(th):
                    g = g_by_key[key]
                    idx = int(np.searchsorted(g, th, side="left"))
                    if idx < len(g):
                        p7, fb7 = float(idx + 1), False
            rows.append({**base_row, "model": "M7", "prediction": p7, "fallback_used": fb7, "selected_penalty": th})
    return rows, scores_log, theta_cache
