"""src/ext_xv1_models.py — Data preparation and worker spawner for XV1.
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import subprocess
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
XV1_DIR = ROOT_DIR / "ops" / "XV1"
WORKER_PACKS_DIR = XV1_DIR / "worker_packs"
WORKER_PACKS_DIR.mkdir(parents=True, exist_ok=True)
JOURNAL_FILE = XV1_DIR / "supervisor_journal.jsonl"
WORKER_SCRIPT = ROOT_DIR / "src" / "ext_xv1_worker.py"

RIDGE_PENALTIES = [0.1, 1.0, 10.0, 100.0]
TARGET_COLS = {
    "heading": "heading_doy",
    "yellow_ripeness": "yellow_ripeness_doy",
    "harvest": "harvest_doy",
}
NDVI_FEATURE_COLS = [
    "mean_doy_61_90", "mean_doy_91_120", "mean_doy_121_150",
    "mean_doy_151_180", "mean_doy_181_210", "mean_doy_211_240",
    "peak_doy", "peak_val", "min_val", "amp_val",
    "max_slope_pos", "max_slope_neg",
]
M1_COLS = ["lat", "elevation"]
M2_COLS = M1_COLS + NDVI_FEATURE_COLS

FORBIDDEN_COLUMNS = {
    "heading_doy", "yellow_ripeness_doy", "harvest_doy", "stem_elongation_doy",
    "date_heading", "date_yellow_ripeness", "date_harvest",
    "observed", "heading", "yellow_ripeness", "harvest", "stem_elongation",
}


def haversine_np(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return 6371.0 * c


def precompute_distance_lookups(
    cohort_df: pd.DataFrame,
    pool_groups_df: pd.DataFrame,
    threshold_km: float = 25.0,
) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]], pd.DataFrame, pd.DataFrame]:
    cohort_unique_st = cohort_df[["station_id", "lat", "lon"]].drop_duplicates("station_id").reset_index(drop=True)
    pool_unique_st = pool_groups_df[["station_id", "lat", "lon"]].drop_duplicates("station_id").reset_index(drop=True)

    c_lats = cohort_unique_st["lat"].values
    c_lons = cohort_unique_st["lon"].values
    c_ids = cohort_unique_st["station_id"].values

    p_lats = pool_unique_st["lat"].values
    p_lons = pool_unique_st["lon"].values
    p_ids = pool_unique_st["station_id"].values

    d_cohort_cohort = haversine_np(c_lats[:, None], c_lons[:, None], c_lats[None, :], c_lons[None, :])
    near_cohort_for_cohort: Dict[int, Set[int]] = {}
    for i, st_id in enumerate(c_ids):
        mask = (d_cohort_cohort[i] <= threshold_km) & (c_ids != st_id)
        near_cohort_for_cohort[int(st_id)] = set(map(int, c_ids[mask]))

    d_cohort_pool = haversine_np(c_lats[:, None], c_lons[:, None], p_lats[None, :], p_lons[None, :])
    near_pool_for_cohort: Dict[int, Set[int]] = {}
    for i, st_id in enumerate(c_ids):
        mask = d_cohort_pool[i] <= threshold_km
        near_pool_for_cohort[int(st_id)] = set(map(int, p_ids[mask]))

    return near_pool_for_cohort, near_cohort_for_cohort, cohort_unique_st, pool_unique_st


def extract_curve_features(curve_path: pathlib.Path | str) -> Dict[str, float]:
    p = pathlib.Path(curve_path)
    if not p.exists():
        raise FileNotFoundError(f"Curve file not found: {p}")
    df = pd.read_csv(p)
    df = df.dropna(subset=["doy", "ndvi"]).sort_values("doy")
    if len(df) == 0:
        return {col: np.nan for col in NDVI_FEATURE_COLS}

    doys = df["doy"].values
    ndvis = df["ndvi"].values

    feats: Dict[str, float] = {}
    windows = [
        (61, 90, "mean_doy_61_90"),
        (91, 120, "mean_doy_91_120"),
        (121, 150, "mean_doy_121_150"),
        (151, 180, "mean_doy_151_180"),
        (181, 210, "mean_doy_181_210"),
        (211, 240, "mean_doy_211_240"),
    ]
    for w_start, w_end, w_name in windows:
        w_mask = (doys >= w_start) & (doys <= w_end)
        feats[w_name] = float(np.mean(ndvis[w_mask])) if np.any(w_mask) else np.nan

    max_idx = int(np.argmax(ndvis))
    min_idx = int(np.argmin(ndvis))
    peak_doy = float(doys[max_idx])
    peak_val = float(ndvis[max_idx])
    min_val = float(ndvis[min_idx])
    amp_val = peak_val - min_val

    if len(doys) >= 2:
        d_doy = np.diff(doys)
        d_ndvi = np.diff(ndvis)
        d_doy_nonzero = np.where(d_doy == 0, 1e-6, d_doy)
        slopes = d_ndvi / d_doy_nonzero
        max_slope_pos = float(np.max(slopes))
        max_slope_neg = float(np.min(slopes))
    else:
        max_slope_pos = np.nan
        max_slope_neg = np.nan

    feats.update({
        "peak_doy": peak_doy,
        "peak_val": peak_val,
        "min_val": min_val,
        "amp_val": amp_val,
        "max_slope_pos": max_slope_pos,
        "max_slope_neg": max_slope_neg,
    })
    return feats


def extract_and_cache_cohort_features_v2(
    cohort_df: pd.DataFrame,
    cache_path: pathlib.Path | str,
) -> pd.DataFrame:
    p_cache = pathlib.Path(cache_path)
    if p_cache.exists():
        cdf = pd.read_csv(p_cache)
        merged = cohort_df.merge(cdf, on=["station_id", "year"], how="left")
        if all(c in merged.columns for c in NDVI_FEATURE_COLS):
            return merged

    # Compute
    records = []
    for _, r in cohort_df.iterrows():
        st_id = int(r["station_id"])
        yr = int(r["year"])
        if "curve_path" in r and pd.notna(r["curve_path"]) and str(r["curve_path"]).strip():
            c_path = ROOT_DIR / str(r["curve_path"])
        else:
            c_path = ROOT_DIR / "data" / "processed" / "curves" / f"{st_id}_{yr}.csv"
        feats = extract_curve_features(c_path)
        records.append({"station_id": st_id, "year": yr, **feats})

    feat_df = pd.DataFrame(records)
    return cohort_df.merge(feat_df, on=["station_id", "year"], how="left")


def fit_and_predict_cell(
    cell_id: str,
    target_name: str,
    train_cohort: pd.DataFrame,
    test_cohort: pd.DataFrame,
    cell_pool: pd.DataFrame,
    pool_groups_df: pd.DataFrame,
    inner_folds_df: pd.DataFrame,
    near_pool_for_cohort: Dict[int, Set[int]],
    near_cohort_for_cohort: Dict[int, Set[int]],
    rule: str = "pooled_inner_mae",
    cohort: str = "dw2",
) -> List[Dict[str, Any]]:
    sanitized_test = test_cohort.copy()
    for fc in FORBIDDEN_COLUMNS:
        if fc in sanitized_test.columns:
            sanitized_test = sanitized_test.drop(columns=[fc])

    def json_default(obj):
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (set, frozenset)):
            return list(obj)
        elif pd.isna(obj):
            return None
        return str(obj)

    pid = os.getpid()
    pack_data = {
        "header": {
            "cell_id": cell_id,
            "target_name": target_name,
            "rule": rule,
            "cohort": cohort,
        },
        "train_cohort": train_cohort.to_dict(orient="records"),
        "test_cohort": sanitized_test.to_dict(orient="records"),
        "cell_pool": cell_pool.to_dict(orient="records"),
        "pool_groups": pool_groups_df.to_dict(orient="records"),
        "inner_folds": inner_folds_df[inner_folds_df["outer_cell_id"] == cell_id].to_dict(orient="records"),
        "near_pool_for_cohort": {str(k): list(v) for k, v in near_pool_for_cohort.items()},
        "near_cohort_for_cohort": {str(k): list(v) for k, v in near_cohort_for_cohort.items()},
    }

    pack_file = WORKER_PACKS_DIR / f"pack_{cell_id}_{target_name}_{pid}.json"
    out_file = WORKER_PACKS_DIR / f"out_{cell_id}_{target_name}_{pid}.json"

    with open(pack_file, "w", encoding="utf-8") as f:
        json.dump(pack_data, f, default=json_default)

    cmd = [
        sys.executable,
        "-u",
        str(WORKER_SCRIPT.resolve()),
        "--pack",
        str(pack_file.resolve()),
        "--output",
        str(out_file.resolve()),
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)

    if res.returncode != 0 or not out_file.exists():
        err = res.stderr or "Worker produced no output"
        raise RuntimeError(f"Worker failed for cell {cell_id} target {target_name}:\n{err}")

    with open(out_file, "r", encoding="utf-8") as f:
        worker_out = json.load(f)

    try:
        pack_file.unlink(missing_ok=True)
        out_file.unlink(missing_ok=True)
    except Exception:
        pass

    return worker_out["predictions"]
