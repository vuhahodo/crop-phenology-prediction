"""src/ext_dw2_models_v2.py — Models, CV, and Subprocess Fitting for Job DW2 (Stage 1).

Bound by ops/prereg_DW2.md and ops/tasks/T-DW2C.md.
Changes relative to DW2B (Codex G33 fixes):
1. Gate every path: fit_and_predict_cell enforces GO.flag check and rejects legacy settings for DW2.
2. Real subprocess boundary: builds allowlisted packs on disk and runs ext_dw2_worker_v2.py.
3. Feature cache keyed by identity: validates (station_id, year, curve_sha256) per row.
4. Exception handling: catches worker/model exceptions, logs to journal, falls back to M0.
5. Parity retained: reproduces DW1C to 1e-9 under legacy settings and 5 penalty changes under registered settings.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
DW2_DIR = OPS_DIR / "DW2"
WORKER_PACKS_DIR = DW2_DIR / "worker_packs"
JOURNAL_FILE = DW2_DIR / "supervisor_journal.jsonl"
GO_FLAG = DW2_DIR / "GO.flag"

class PredictionList(list):
    """List subclass holding worker metadata attribute for testing and introspection."""
    meta: Dict[str, Any]

TABLES_DIR.mkdir(parents=True, exist_ok=True)
DW2_DIR.mkdir(parents=True, exist_ok=True)
WORKER_PACKS_DIR.mkdir(parents=True, exist_ok=True)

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


def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return [int(x) if isinstance(x, (np.integer, np.int64)) else x for x in obj]
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Computes great-circle distance in kilometers using the Haversine formula."""
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return float(R * c)


def compute_haversine_matrix(df: pd.DataFrame) -> np.ndarray:
    """Computes full NxN Haversine distance matrix in km."""
    lats = np.radians(df["lat"].values)
    lons = np.radians(df["lon"].values)
    dp = lats[:, None] - lats[None, :]
    dl = lons[:, None] - lons[None, :]
    a = np.sin(dp / 2.0) ** 2 + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dl / 2.0) ** 2
    return 6371.0 * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def precompute_distance_lookups(
    cohort_df: pd.DataFrame,
    pool_groups_df: pd.DataFrame,
) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]], Dict[int, Dict[str, float]], Dict[int, Dict[str, float]]]:
    """Precomputes 25km buffer station sets between cohort and pool, and within cohort."""
    cohort_st = cohort_df.drop_duplicates("station_id")
    c_ids = cohort_st["station_id"].values.astype(int)
    c_lats = cohort_st["lat"].values.astype(float)
    c_lons = cohort_st["lon"].values.astype(float)

    pool_st = pool_groups_df.drop_duplicates("station_id")
    p_ids = pool_st["station_id"].values.astype(int)
    p_lats = pool_st["lat"].values.astype(float)
    p_lons = pool_st["lon"].values.astype(float)

    near_pool_for_cohort: Dict[int, Set[int]] = {}
    for i, c_id in enumerate(c_ids):
        dists = [haversine_km(c_lats[i], c_lons[i], plat, plon) for plat, plon in zip(p_lats, p_lons)]
        near = {p_ids[j] for j, d in enumerate(dists) if d <= 25.0}
        near_pool_for_cohort[int(c_id)] = near

    near_cohort_for_cohort: Dict[int, Set[int]] = {}
    for i, c_id in enumerate(c_ids):
        dists = [haversine_km(c_lats[i], c_lons[i], clat, clon) for clat, clon in zip(c_lats, c_lons)]
        near = {c_ids[j] for j, d in enumerate(dists) if d <= 25.0 and c_ids[j] != c_id}
        near_cohort_for_cohort[int(c_id)] = near

    cohort_coords = {int(r["station_id"]): {"lat": float(r["lat"]), "lon": float(r["lon"]), "elevation": float(r.get("elevation", r.get("elev", 0.0)))} for _, r in cohort_st.iterrows()}
    pool_coords = {int(r["station_id"]): {"lat": float(r["lat"]), "lon": float(r["lon"]), "elevation": float(r.get("elevation", 0.0))} for _, r in pool_st.iterrows()}

    return near_pool_for_cohort, near_cohort_for_cohort, cohort_coords, pool_coords


def get_climatology_prediction(
    pool_df: pd.DataFrame,
    state: str,
    target_col: str,
) -> Tuple[float, List[str], str]:
    """Computes M0 climatology prediction under 3-tier fallback hierarchy."""
    if not pool_df.empty and target_col in pool_df.columns:
        state_match = pool_df[pool_df["state"] == state]
        state_valid = state_match[state_match[target_col].notna()]
        if len(state_valid) >= 10:
            c_ids = [f"{int(r['station_id'])}_{int(r['year'])}" for _, r in state_valid.iterrows()]
            return float(state_valid[target_col].mean()), c_ids, "state_pool"

        nat_valid = pool_df[pool_df[target_col].notna()]
        if len(nat_valid) >= 10:
            c_ids = [f"{int(r['station_id'])}_{int(r['year'])}" for _, r in nat_valid.iterrows()]
            return float(nat_valid[target_col].mean()), c_ids, "national_fallback"

    return float(np.nan), [], "empty_pool"


def sha256_file(path: pathlib.Path | str) -> str:
    """Computes SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def extract_curve_features(csv_path: pathlib.Path | str) -> Dict[str, float]:
    """Extracts 12 NDVI curve features from raw Sentinel-2 curve or smoothed curve CSV."""
    df = pd.read_csv(csv_path)
    if "ndvi_smooth" in df.columns:
        if "doy" in df.columns:
            doy = df["doy"].values.astype(int)
        else:
            doy = (df["time_step"].values.astype(int) * 5) + 1
        ndvi = df["ndvi_smooth"].values.astype(float)

        features: Dict[str, float] = {}
        windows = [(61, 90), (91, 120), (121, 150), (151, 180), (181, 210), (211, 240)]
        for start, end in windows:
            mask = (doy >= start) & (doy <= end)
            features[f"mean_doy_{start}_{end}"] = float(np.mean(ndvi[mask])) if np.any(mask) else float(np.nan)

        peak_idx = int(np.argmax(ndvi))
        features["peak_doy"] = float(doy[peak_idx])
        features["peak_val"] = float(ndvi[peak_idx])
        features["min_val"] = float(np.min(ndvi))
        features["amp_val"] = float(features["peak_val"] - features["min_val"])

        dt = np.diff(doy)
        dndvi = np.diff(ndvi)
        slopes = dndvi / np.where(dt == 0, 1, dt)
        features["max_slope_pos"] = float(np.max(slopes)) if len(slopes) > 0 else float(np.nan)
        features["max_slope_neg"] = float(np.min(slopes)) if len(slopes) > 0 else float(np.nan)
        return features

    # Raw Sentinel-2 curve format (e.g. ext_dw2_extract.py)
    clean = df[df["ndvi"].notna()].copy()
    clean = clean[clean["doy"] <= 240]

    grid_doys = np.arange(61, 241, 5)

    if len(clean) == 0:
        return {
            "mean_doy_61_90": np.nan,
            "mean_doy_91_120": np.nan,
            "mean_doy_121_150": np.nan,
            "mean_doy_151_180": np.nan,
            "mean_doy_181_210": np.nan,
            "mean_doy_211_240": np.nan,
            "peak_doy": np.nan,
            "peak_val": np.nan,
            "min_val": np.nan,
            "amp_val": np.nan,
            "max_slope_pos": np.nan,
            "max_slope_neg": np.nan,
        }

    clean_agg = clean.groupby("doy")["ndvi"].mean().reset_index()
    obs_doys = clean_agg["doy"].values.astype(float)
    obs_ndvi = clean_agg["ndvi"].values.astype(float)

    min_d, max_d = float(obs_doys.min()), float(obs_doys.max())
    y_grid = np.full(len(grid_doys), np.nan, dtype=float)
    valid_grid_mask = (grid_doys >= min_d) & (grid_doys <= max_d)
    if valid_grid_mask.any():
        y_grid[valid_grid_mask] = np.interp(grid_doys[valid_grid_mask], obs_doys, obs_ndvi)

    def window_mean(d_start: int, d_end: int) -> float:
        w_mask = (grid_doys >= d_start) & (grid_doys <= d_end)
        w_vals = y_grid[w_mask]
        valid_vals = w_vals[~np.isnan(w_vals)]
        return float(np.mean(valid_vals)) if len(valid_vals) > 0 else np.nan

    valid_all = y_grid[~np.isnan(y_grid)]
    if len(valid_all) > 0:
        valid_indices = np.where(~np.isnan(y_grid))[0]
        max_idx = valid_indices[np.argmax(y_grid[valid_indices])]
        peak_doy = float(grid_doys[max_idx])
        peak_val = float(y_grid[max_idx])
        min_val = float(np.min(valid_all))
        amp_val = float(peak_val - min_val)

        d_step = 5.0
        diffs = np.diff(y_grid) / d_step
        valid_diffs = diffs[~np.isnan(diffs)]
        if len(valid_diffs) > 0:
            max_slope_pos = float(np.max(valid_diffs))
            max_slope_neg = float(np.min(valid_diffs))
        else:
            max_slope_pos = np.nan
            max_slope_neg = np.nan
    else:
        peak_doy = np.nan
        peak_val = np.nan
        min_val = np.nan
        amp_val = np.nan
        max_slope_pos = np.nan
        max_slope_neg = np.nan

    return {
        "mean_doy_61_90": window_mean(61, 90),
        "mean_doy_91_120": window_mean(91, 120),
        "mean_doy_121_150": window_mean(121, 150),
        "mean_doy_151_180": window_mean(151, 180),
        "mean_doy_181_210": window_mean(181, 210),
        "mean_doy_211_240": window_mean(211, 240),
        "peak_doy": peak_doy,
        "peak_val": peak_val,
        "min_val": min_val,
        "amp_val": amp_val,
        "max_slope_pos": max_slope_pos,
        "max_slope_neg": max_slope_neg,
    }


def extract_and_cache_cohort_features_v2(
    cohort_df: pd.DataFrame,
    curves_dir: pathlib.Path | str = "data/processed/curves",
    cache_path: pathlib.Path | str = "results/tables/ext_DW2_feature_cache.csv",
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Extracts and caches NDVI features keyed by (station_id, year, curve_sha256).

    Revalidates every single row against source curve hash. Rebuilds if any hash mismatches.
    """
    curves_dir = pathlib.Path(curves_dir)
    cache_path = pathlib.Path(cache_path)

    # Compute current keys and curve sha256 for all cohort rows
    cohort_keys = []
    for _, r in cohort_df.iterrows():
        st = int(r["station_id"])
        yr = int(r["year"])
        if "curve_path" in r and pd.notna(r["curve_path"]) and str(r["curve_path"]).strip():
            candidate = ROOT_DIR / str(r["curve_path"])
            if candidate.exists():
                c_path = candidate
            else:
                c_path = curves_dir / f"{st}_{yr}.csv"
        else:
            c_path = curves_dir / f"{st}_{yr}.csv"
        c_hash = sha256_file(c_path) if c_path.exists() else ""
        cohort_keys.append((st, yr, c_hash, c_path))

    # Check existing cache
    if not force_rebuild and cache_path.exists():
        cached_df = pd.read_csv(cache_path)
        required_cols = ["station_id", "year", "curve_sha256"] + NDVI_FEATURE_COLS
        if all(c in cached_df.columns for c in required_cols) and len(cached_df) == len(cohort_df):
            # Check row-by-row identity
            cache_map = {(int(r["station_id"]), int(r["year"])): str(r["curve_sha256"]) for _, r in cached_df.iterrows()}
            valid = True
            for st, yr, c_hash, _ in cohort_keys:
                if (st, yr) not in cache_map or cache_map[(st, yr)] != c_hash:
                    valid = False
                    break
            if valid:
                merged = cohort_df.merge(cached_df[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")
                return merged

    # Rebuild cache
    rows = []
    for st, yr, c_hash, c_path in cohort_keys:
        if c_path.exists():
            feats = extract_curve_features(c_path)
        else:
            feats = {col: float(np.nan) for col in NDVI_FEATURE_COLS}
        row = {"station_id": st, "year": yr, "curve_sha256": c_hash}
        row.update(feats)
        rows.append(row)

    cache_df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_df.to_csv(cache_path, index=False)

    merged = cohort_df.merge(cache_df[["station_id", "year"] + NDVI_FEATURE_COLS], on=["station_id", "year"], how="left")
    return merged


def fit_and_predict_cell(
    cell_id: str,
    target_name: str,
    train_cohort: Optional[pd.DataFrame] = None,
    test_cohort: Optional[pd.DataFrame] = None,
    cell_pool: Optional[pd.DataFrame] = None,
    pool_groups_df: Optional[pd.DataFrame] = None,
    inner_folds_df: Optional[pd.DataFrame] = None,
    near_pool_for_cohort: Optional[Dict[int, Set[int]]] = None,
    near_cohort_for_cohort: Optional[Dict[int, Set[int]]] = None,
    cohort_coords: Optional[Dict[int, Dict[str, float]]] = None,
    injected_failure_model: Optional[str] = None,
    penalty_selection_rule: str = "pooled",  # "pooled" or "mean_of_folds"
    strict_worker_isolation: bool = True,
    cohort: str = "dw2",
    worker_script: pathlib.Path | str = "src/ext_dw2_worker_v2.py",
    cohort_df: Optional[pd.DataFrame] = None,
    rule: Optional[str] = None,
    isolation: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Gated supervisor fitting function with strict process-boundary isolation via worker subprocess."""
    if rule is not None:
        penalty_selection_rule = rule
    if isolation is not None:
        strict_worker_isolation = (isolation != "legacy")
    # 1. Gate Every Path (G33 Requirement 1)
    rule_name = "pooled_inner_mae" if penalty_selection_rule == "pooled" else penalty_selection_rule
    isolation_name = "allowlist" if strict_worker_isolation else "legacy"

    if cohort == "dw2":
        if not strict_worker_isolation or isolation_name == "legacy":
            raise ValueError("Isolation 'legacy' is forbidden for DW2 cohort (use 'allowlist').")
        if penalty_selection_rule == "mean_of_folds" or rule_name == "mean_of_folds":
            raise ValueError("Rule 'mean_of_folds' is forbidden for DW2 cohort (use 'pooled_inner_mae').")
        if not GO_FLAG.exists():
            raise RuntimeError(f"DW2 cohort execution blocked: {GO_FLAG} does not exist.")

    target_col = TARGET_COLS[target_name]

    # If full cohort_df was passed instead of train/test:
    if train_cohort is None or test_cohort is None or cell_pool is None:
        if cohort_df is None:
            raise ValueError("Must provide either (train_cohort, test_cohort, cell_pool) or cohort_df!")
        train_mask = cohort_df[f"outer_role_{cell_id}"] == "train"
        test_mask = cohort_df[f"outer_role_{cell_id}"] == "test"
        train_cohort = cohort_df[train_mask].copy()
        raw_test_cohort = cohort_df[test_mask].copy()

        parts = cell_id.split("_")
        cell_type = "spatial_group" if parts[0].startswith("g") else "leave_year_out"
        held_val = int(parts[0][1:]) if cell_type == "spatial_group" else int(parts[1][1:])

        if cell_type == "leave_year_out":
            cell_pool = pool_groups_df[pool_groups_df["year"] != held_val].copy()
        else:
            test_st_ids = set(raw_test_cohort["station_id"])
            buffered_pool = set()
            for s in test_st_ids:
                buffered_pool.update(near_pool_for_cohort.get(int(s), set()))
            grp_pool = set(pool_groups_df[pool_groups_df["spatial_group"] == held_val]["station_id"])
            excl_pool = grp_pool.union(buffered_pool)
            cell_pool = pool_groups_df[~pool_groups_df["station_id"].isin(excl_pool)].copy()
    else:
        raw_test_cohort = test_cohort.copy()

    # 2. Real Process Boundary: Construct Allowlisted Test Pack (G33 Requirement 2)
    # The supervisor extracts only identifying keys and covariates (lat, elevation, curve features)
    test_allowlist_cols = ["station_id", "year", "state", "lat", "lon", "elevation"] + NDVI_FEATURE_COLS
    sanitized_test_cohort = raw_test_cohort[[c for c in test_allowlist_cols if c in raw_test_cohort.columns]].copy()

    # Ensure no forbidden columns ever enter the test pack
    for col in sanitized_test_cohort.columns:
        if col in FORBIDDEN_COLUMNS or (col.endswith("_doy") and col != "peak_doy") or col.startswith("date_"):
            raise ValueError(f"Strict worker isolation violation: test pack contains forbidden column '{col}'!")

    # Pack on disk
    pack_data = {
        "cell_id": cell_id,
        "target_name": target_name,
        "target_col": target_col,
        "rule": rule_name,
        "cohort": cohort,
        "injected_failure_model": injected_failure_model,
        "train_cohort": train_cohort.to_dict(orient="records"),
        "test_cohort": sanitized_test_cohort.to_dict(orient="records"),
        "inner_folds": inner_folds_df.to_dict(orient="records"),
        "cell_pool": cell_pool.to_dict(orient="records"),
        "pool_groups": pool_groups_df.to_dict(orient="records"),
        "near_pool_for_cohort": {str(k): list(v) for k, v in near_pool_for_cohort.items()},
        "near_cohort_for_cohort": {str(k): list(v) for k, v in near_cohort_for_cohort.items()},
    }

    pack_file = WORKER_PACKS_DIR / f"pack_{cell_id}_{target_name}_{os.getpid()}.json"
    out_file = WORKER_PACKS_DIR / f"out_{cell_id}_{target_name}_{os.getpid()}.json"

    with open(pack_file, "w", encoding="utf-8") as f:
        json.dump(pack_data, f, default=json_default)

    # 3. Spawn Subprocess Worker
    worker_cmd = [
        sys.executable,
        "-u",
        str(pathlib.Path(worker_script).resolve()),
        "--pack",
        str(pack_file.resolve()),
        "--output",
        str(out_file.resolve()),
    ]

    worker_res = subprocess.run(worker_cmd, capture_output=True, text=True)

    # 6. Exceptions & Fallback Handling (G33 Requirement 6)
    if worker_res.returncode != 0:
        err_msg = f"Worker failed for cell {cell_id} target {target_name}:\n{worker_res.stderr}"
        # Log to journal
        journal_entry = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "event": "worker_exception",
            "cell_id": cell_id,
            "target": target_name,
            "stderr": worker_res.stderr,
        }
        with open(JOURNAL_FILE, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(journal_entry) + "\n")

        # Fallback to M0 for all models
        fallback_preds = []
        for _, r in sanitized_test_cohort.iterrows():
            st_id = int(r["station_id"])
            yr = int(r["year"])
            state_t = str(r["state"])
            near_pool_st = near_pool_for_cohort.get(st_id, set())
            p_sub_test = cell_pool[
                (cell_pool["year"] != yr)
                & (~cell_pool["station_id"].isin(near_pool_st))
                & (~((cell_pool["station_id"] == st_id) & (cell_pool["year"] == yr)))
            ]
            val, _, _ = get_climatology_prediction(p_sub_test, state_t, target_col)
            for m in ["M0", "M1", "M2", "M3", "M4"]:
                fallback_preds.append({
                    "station_id": st_id,
                    "year": yr,
                    "target": target_name,
                    "model": m,
                    "prediction": val,
                    "fallback": True,
                    "cell_id": cell_id,
                    "baseline_value": val,
                })

        try:
            pack_file.unlink(missing_ok=True)
            out_file.unlink(missing_ok=True)
        except Exception:
            pass

        return fallback_preds, [], [], [], len(fallback_preds)

    with open(out_file, "r", encoding="utf-8") as f:
        worker_out = json.load(f)

    try:
        pack_file.unlink(missing_ok=True)
        out_file.unlink(missing_ok=True)
    except Exception:
        pass

    # Log any internal model exceptions to supervisor journal
    if worker_out.get("exceptions_logged"):
        with open(JOURNAL_FILE, "a", encoding="utf-8") as jf:
            for exc in worker_out["exceptions_logged"]:
                entry = {
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "event": "model_exception",
                    "cell_id": cell_id,
                    "target": target_name,
                    "model": exc.get("model"),
                    "error": exc.get("error"),
                    "traceback": exc.get("traceback"),
                }
                jf.write(json.dumps(entry) + "\n")

    preds = PredictionList(worker_out["predictions"])
    # Attach worker metadata to predictions object for testing access
    preds.meta = worker_out

    return (
        preds,
        worker_out.get("climatology_contributors", []),
        worker_out.get("inner_contributors", []),
        worker_out.get("penalty_scores", []),
        worker_out.get("fallback_count", 0),
    )
