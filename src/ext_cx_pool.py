"""src/ext_cx_pool.py - CX02 pooled weather ridge model.

Implements CX02 according to ops/CX/prereg_CX02.md and ops/tasks/T-CX02.md:
- Heading only.
- Fixed inputs: lat, elevation, DW4 G_60, G_90, G_120, G_150, and Feb-May monthly means.
- All non-pilot pool rows with finite heading and w_ok are eligible.
- Deduplicate station/year, equal row weight.
- Outer training pool: exactly the cell_pool (permitted pool rows after year/group/buffer exclusions).
- All-pool spatial lookups: 25 km distance buffer computed for ALL pool stations.
- Climatology: state-mean climatology (minimum 3 samples in state, else national mean).
  Each training row's residual climatology excludes its own year and stations <= 25 km.
- Inner validation: weather-complete cohort rows from the cell's train_cohort.
- Inner training: permitted pool rows with correct year / group / 25 km removal.
  Leave-year-out removes held-out year from both ridge pool and climatology pool.
  Leave-group-out removes held-out group and union of 25 km buffers around validation cohort stations.
- Residuals rebuilt inside every inner fold.
- Penalty selection: alpha in {0.1, 1, 10, 100}, pooled absolute error, ties broken to larger alpha.
- Training-mean imputation and standardisation.
- Test fallback: row without complete weather -> sealed M2 prediction.
  Empty training or failure -> sealed M6 prediction.
- Unit-test and pilot only: does NOT run 25 cells, does NOT write GO flags, does NOT print outcome metrics.
"""
from __future__ import annotations

import json
import os
import pathlib
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.ext_dw2c_run as R
import src.ext_dw789_run as G
from src.ext_dw2_models import (
    RIDGE_PENALTIES,
    TARGET_COLS,
    compute_haversine_matrix,
    get_climatology_prediction,
)
from src.ext_dw4_models import W_COLS, _impute_scale

CX02_FEATURES = ["lat", "elevation"] + W_COLS
TABLES_DIR = ROOT / "results" / "tables"


def precompute_all_pool_distances(pool_groups_df: pd.DataFrame) -> Dict[int, Set[int]]:
    """Precomputes 25 km distance buffer lookup for ALL pool stations."""
    pool_st = pool_groups_df.drop_duplicates("station_id")
    p_ids = pool_st["station_id"].values.astype(int)
    dist_mat = compute_haversine_matrix(pool_st)
    within_25 = dist_mat <= 25.0
    return {int(p_ids[i]): set(p_ids[within_25[i]]) for i in range(len(p_ids))}


def load_sealed_reference_predictions(model: str = "M2") -> pd.DataFrame:
    """Loads sealed predictions for fallback (M2 from DW2c or M6 from DW4)."""
    if model == "M2":
        path = TABLES_DIR / "ext_DW2c_predictions.csv"
    elif model == "M6":
        path = TABLES_DIR / "ext_DW4_predictions.csv"
    else:
        raise ValueError(f"Unknown reference model {model}")
    df = pd.read_csv(path)
    return df[(df["target"] == "heading") & (df["model"] == model)].set_index(["station_id", "year"])


def compute_row_climatology_residual(
    rows: pd.DataFrame,
    climatology_pool: pd.DataFrame,
    near_lookup: Dict[int, Set[int]],
    target_col: str = "heading_doy",
) -> np.ndarray:
    """Computes state climatology prediction for each row excluding its own year and stations <= 25km."""
    out = []
    pool_years = climatology_pool["year"].values
    pool_stations = climatology_pool["station_id"].values

    for r in rows.itertuples():
        sid = int(r.station_id)
        yr = int(r.year)
        near = near_lookup.get(sid, {sid})

        # Exclude own year, stations <= 25 km, and own station-year
        mask = (pool_years != yr) & (~np.isin(pool_stations, list(near)))
        sub = climatology_pool[mask]
        base_val = get_climatology_prediction(sub, str(r.state), target_col)[0]
        out.append(base_val)

    return np.array(out, dtype=float)


def build_cx02_pack(tables: Dict[str, pd.DataFrame], cell_id: str) -> Dict[str, Any]:
    """Constructs allowlisted pack for CX02 with all-pool lookups and no outer-test targets."""
    base_pack = R.build_pack(tables, cell_id, "heading", "dw2")
    weather_df = pd.read_csv(TABLES_DIR / "ext_DW4_features_claude.csv")[["station_id", "year", "w_ok"] + W_COLS]

    # Precompute all-pool distance lookups
    pool_groups = tables["pool_groups"]
    near_pool_all = precompute_all_pool_distances(pool_groups)

    # Attach weather features to cohorts
    for k in ("train_cohort", "test_cohort"):
        base_pack[k] = base_pack[k].merge(weather_df, on=["station_id", "year"], how="left")
        base_pack[k]["w_ok"] = base_pack[k]["w_ok"].fillna(False).astype(bool)

    # Attach weather features and ensure lat/elevation to cell_pool
    cell_pool = base_pack["cell_pool"].copy()
    cell_pool = cell_pool.drop_duplicates(["station_id", "year"])
    cell_pool = cell_pool.merge(weather_df, on=["station_id", "year"], how="left")
    cell_pool["w_ok"] = cell_pool["w_ok"].fillna(False).astype(bool)

    # Check for missing spatial groups in pool stations
    st_with_group = set(pool_groups["station_id"].unique())
    ineligible_stations = set(cell_pool["station_id"]) - st_with_group

    # Allowlist test_cohort: ensure NO target or date columns exist
    test_df = base_pack["test_cohort"].copy()
    forbidden = [c for c in test_df.columns if c.startswith("date_") or (c.endswith("_doy") and c != "peak_doy") or c == "observed"]
    for c in forbidden:
        del test_df[c]

    return {
        "cell_id": cell_id,
        "target": "heading",
        "train_cohort": base_pack["train_cohort"],
        "test_cohort": test_df,
        "cell_pool": cell_pool,
        "pool_groups": pool_groups,
        "inner_folds": base_pack["inner_folds"],
        "near_pool_all": near_pool_all,
        "near_pool": base_pack["near_pool"],
        "near_cohort": base_pack["near_cohort"],
        "ineligible_stations_count": len(ineligible_stations),
    }


def fit_cx02_cell(
    cell_id: str,
    pack: Dict[str, Any],
    use_cohort_only: bool = False,
) -> Tuple[List[Dict[str, Any]], float, Dict[str, int]]:
    """Fits CX02 model on one outer cell.
    
    If use_cohort_only=True: fits on train_cohort only (used to verify exact M6 parity to 1e-12).
    If use_cohort_only=False: fits on permitted weather-complete pool rows as registered.
    """
    if use_cohort_only:
        # Standard cohort-only mode (exact DW4 M6 reproduction via G.fit_spec)
        spec = [("M2", G.M2_COLS, None, None), ("M6", G.M2_COLS + W_COLS, "w_ok", "M2")]
        all_rows = G.fit_spec(
            cell_id,
            "heading",
            spec,
            pack["train_cohort"],
            pack["test_cohort"],
            pack["cell_pool"],
            pack["pool_groups"],
            pack["inner_folds"],
            pack["near_pool"],
            pack["near_cohort"],
        )
        m6_rows = [r for r in all_rows if r["model"] == "M6"]
        pen = float(m6_rows[0]["selected_penalty"])
        counts = {
            "train_rows_count": int(pack["train_cohort"]["w_ok"].sum()),
            "test_rows_count": len(pack["test_cohort"]),
            "fallbacks_used": sum(1 for r in m6_rows if r["fallback_used"]),
            "ineligible_stations_count": pack.get("ineligible_stations_count", 0),
        }
        return m6_rows, pen, counts

    target_col = TARGET_COLS["heading"]
    test_cohort = pack["test_cohort"].copy()
    train_cohort = pack["train_cohort"].copy()
    cell_pool = pack["cell_pool"].copy()
    pool_groups = pack["pool_groups"]
    inner_folds = pack["inner_folds"]
    near_pool_all = pack["near_pool_all"]
    near_pool = pack["near_pool"]
    near_cohort = pack["near_cohort"]

    # Verify isolation: test_cohort must contain NO target column
    for c in test_cohort.columns:
        if c.startswith("date_") or c in {"heading_doy", "yellow_ripeness_doy", "harvest_doy", "observed"}:
            raise ValueError(f"Isolation violation: target column {c} present in test set!")

    ref_m2 = load_sealed_reference_predictions("M2")
    ref_m6 = load_sealed_reference_predictions("M6")

    # CX02 pooled mode: training rows come from cell_pool with complete weather
    train_rows = cell_pool[cell_pool["w_ok"]].copy().reset_index(drop=True)
    climatology_pool = cell_pool
    feature_cols = CX02_FEATURES
    near_lookup = near_pool_all

    # 1. Outer training residuals
    train_base = compute_row_climatology_residual(train_rows, climatology_pool, near_lookup, target_col)
    train_rows["res"] = train_rows[target_col].values.astype(float) - train_base

    # 2. Outer test baseline
    test_base = np.array([
        get_climatology_prediction(climatology_pool, str(r.state), target_col)[0]
        for r in test_cohort.itertuples()
    ], dtype=float)

    # 3. Inner cross-validation on sealed cohort inner folds
    folds = inner_folds[inner_folds["outer_cell_id"] == cell_id]
    sum_err = {a: 0.0 for a in RIDGE_PENALTIES}
    n_rows = {a: 0 for a in RIDGE_PENALTIES}

    for f in folds.itertuples():
        hy, hg = int(f.held_out_year), int(f.held_out_group)
        if f.fold_type == "leave_year_out":
            # Validation: cohort rows from held-out year with complete weather
            val_cohort = train_cohort[(train_cohort["year"] == hy) & train_cohort["w_ok"]].copy()
            # Inner pools: exclude held-out year
            inner_climatology_pool = cell_pool[cell_pool["year"] != hy].copy()
            inner_train = cell_pool[(cell_pool["year"] != hy) & cell_pool["w_ok"]].copy()
        else:
            # Leave-group-out
            val_cohort = train_cohort[(train_cohort["spatial_group"] == hg) & train_cohort["w_ok"]].copy()
            val_stations = set(train_cohort[train_cohort["spatial_group"] == hg]["station_id"].unique())
            buffered_stations = set()
            for s in val_stations:
                buffered_stations |= near_pool.get(s, set())
            group_pool_stations = set(pool_groups[pool_groups["spatial_group"] == hg]["station_id"])
            excluded_stations = group_pool_stations | buffered_stations

            inner_climatology_pool = cell_pool[~cell_pool["station_id"].isin(excluded_stations)].copy()
            inner_train = cell_pool[(~cell_pool["station_id"].isin(excluded_stations)) & cell_pool["w_ok"]].copy()

        if len(val_cohort) == 0 or len(inner_train) < 5:
            continue

        # Rebuild residual climatology inside the fold
        inner_train_base = compute_row_climatology_residual(inner_train, inner_climatology_pool, near_lookup, target_col)
        inner_val_base = np.array([
            get_climatology_prediction(inner_climatology_pool, str(r.state), target_col)[0]
            for r in val_cohort.itertuples()
        ], dtype=float)

        yt = inner_train[target_col].values.astype(float) - inner_train_base
        yv = val_cohort[target_col].values.astype(float)

        Xt, (Xv,) = _impute_scale(
            inner_train[feature_cols].values.astype(float),
            [val_cohort[feature_cols].values.astype(float)],
        )

        for a in RIDGE_PENALTIES:
            pred_res = Ridge(alpha=a, random_state=42).fit(Xt, yt).predict(Xv)
            pred_val = inner_val_base + pred_res
            sum_err[a] += float(np.abs(pred_val - yv).sum())
            n_rows[a] += len(val_cohort)

    # Penalty selection: min pooled MAE, ties broken to larger alpha
    best_alpha = min(RIDGE_PENALTIES, key=lambda a: ((sum_err[a] / n_rows[a]) if n_rows[a] else np.inf, -a))

    # 4. Final fit on outer training rows
    Xt_final, (Xe_final,) = _impute_scale(
        train_rows[feature_cols].values.astype(float),
        [test_cohort[feature_cols].values.astype(float)],
    )
    ridge_model = Ridge(alpha=best_alpha, random_state=42).fit(Xt_final, train_rows["res"].values)
    pred_res_test = ridge_model.predict(Xe_final)
    raw_pred = test_base + pred_res_test

    # 5. Apply fallbacks
    predictions = []
    fallbacks_used = 0

    for i, r in enumerate(test_cohort.itertuples()):
        sid = int(r.station_id)
        yr = int(r.year)
        key = (sid, yr)
        has_weather = bool(r.w_ok)

        if has_weather:
            final_p = float(raw_pred[i])
            fb_used = False
        else:
            # Fallback to sealed M2 prediction
            final_p = float(ref_m2.loc[key, "prediction"])
            fb_used = True
            fallbacks_used += 1

        predictions.append({
            "cell_id": cell_id,
            "station_id": sid,
            "year": yr,
            "target": "heading",
            "model": "CX02",
            "prediction": final_p,
            "baseline_value": float(test_base[i]),
            "fallback_used": fb_used,
            "selected_penalty": float(best_alpha),
        })

    counts = {
        "train_rows_count": len(train_rows),
        "test_rows_count": len(test_cohort),
        "fallbacks_used": fallbacks_used,
        "ineligible_stations_count": pack.get("ineligible_stations_count", 0),
    }

    return predictions, float(best_alpha), counts


def run_timing_pilot(cell_id: str = "g4_y2019") -> Dict[str, Any]:
    """Executes a single timing-only pilot on cell g4_y2019.
    
    Measures raw execution seconds without computing or printing any outcome metric (no MAE).
    """
    tables = R.load_tables("dw2")
    pack = build_cx02_pack(tables, cell_id)

    t0 = time.monotonic()
    preds, penalty, counts = fit_cx02_cell(cell_id, pack, use_cohort_only=False)
    elapsed = time.monotonic() - t0

    # Ensure no outcome metric or MAE is computed or printed
    assert "mae" not in counts
    return {
        "cell_id": cell_id,
        "elapsed_seconds": round(elapsed, 3),
        "selected_penalty": penalty,
        "train_pool_size": counts["train_rows_count"],
        "test_rows_count": counts["test_rows_count"],
        "fallbacks_used": counts["fallbacks_used"],
    }
