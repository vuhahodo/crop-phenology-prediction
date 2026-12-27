"""src/ext_f3_prefix.py - Strict prefix input generator and alignment gate (Job F3).

Implements Step 1D of ops/prereg_F1.md:
1. Alignment gate: Recompute two-sided preprocessing (_resample_and_smooth)
   from raw observations and compare with cached ndvi_smoothed for all 2,655 seasons.
   Maximum absolute difference must be < 1e-5.
2. Strict prefix builder:
   At step t (DOY_t = 5t + 1):
   - use only raw observations with doy <= DOY_t
   - average same-day observations
   - np.interp onto grid steps 0..t with left=first observation <= DOY_t, right=last observation
   - if no observation <= DOY_t exists: fixed fallback 0.20 (count steps)
   - Savitzky-Golay polyorder 2: window 9 if t+1 >= 9, else largest odd window <= t+1 if t+1 >= 5, else no smoothing
   - keep value at index t
3. Save data/external/f3/ext_F3_prefix_{split}.npz for train, val, test.
"""
from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import breizhcrops
from src.data.breizhcrops_loader import (
    DEFAULT_ROOT,
    DOY_GRID,
    _raw_transform,
    _resample_and_smooth,
)
from src.train import load_records

CACHE_PATH = Path("data/frh01_cache.pkl")
OUT_DIR = Path("data/external/f3")
TABLES_DIR = Path("results/tables")


def compute_prefix_series_single(
    ndvi_raw: np.ndarray, doy_raw: np.ndarray
) -> tuple[np.ndarray, int]:
    """Compute strict prefix input series for a single season.
    
    Returns (x_prefix, fallback_steps).
    """
    # Average same-day observations once
    df = (
        pd.DataFrame({"doy": doy_raw, "ndvi": ndvi_raw})
        .groupby("doy")
        .mean()
        .reset_index()
    )
    d_all = df["doy"].values
    n_all = df["ndvi"].values

    x_prefix = np.zeros(len(DOY_GRID), dtype=np.float32)
    fallback_steps = 0

    for t in range(len(DOY_GRID)):
        doy_t = DOY_GRID[t]
        mask = d_all <= doy_t
        if not np.any(mask):
            x_prefix[t] = 0.20
            fallback_steps += 1
            continue

        d_sub = d_all[mask]
        n_sub = n_all[mask]
        grid_t = DOY_GRID[: t + 1]
        interp = np.interp(grid_t, d_sub, n_sub, left=n_sub[0], right=n_sub[-1])

        L = t + 1
        if L >= 9:
            win = 9
        elif L >= 5:
            win = L if L % 2 == 1 else L - 1
        else:
            win = None

        if win is not None:
            smoothed = savgol_filter(interp, window_length=win, polyorder=2)
            x_prefix[t] = np.float32(smoothed[-1])
        else:
            x_prefix[t] = np.float32(interp[-1])

    return x_prefix, fallback_steps


def run_alignment_and_prefix_generation() -> dict[str, Any]:
    """Execute alignment gate and generate prefix datasets for all splits."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Step 1: Loading raw BreizhCrops dataset and cache...", flush=True)
    t0 = time.time()
    ds = breizhcrops.BreizhCrops(
        region="frh01",
        root=DEFAULT_ROOT,
        year=2017,
        level="L1C",
        transform=_raw_transform,
        verbose=False,
    )
    idx_df = ds.index.reset_index(drop=True)
    id_to_pos = {row["id"]: i for i, row in idx_df.iterrows()}

    with open(CACHE_PATH, "rb") as f:
        all_cached_recs = pickle.load(f)

    print(
        f"Loaded {len(all_cached_recs)} cache records and {len(idx_df)} raw records in {time.time() - t0:.2f} s.",
        flush=True,
    )

    # 1. Alignment Gate
    print("Executing Alignment Gate across all 2,655 seasons...", flush=True)
    t_align = time.time()
    max_diff_overall = 0.0
    diffs_by_split = {"train": [], "val": [], "test": []}
    
    # Load splits via official train.py load_records
    split_records = {
        "train": load_records("train"),
        "val": load_records("val"),
        "test": load_records("test"),
    }
    
    # Mapping of season_id to split
    sid_to_split = {}
    for sp, recs in split_records.items():
        for r in recs:
            sid_to_split[r.season_id] = sp

    align_records = []
    prefix_data = {"train": [], "val": [], "test": []}

    for i, rec in enumerate(all_cached_recs):
        sid = rec.season_id
        sp = sid_to_split[sid]
        fid = int(sid.split("_")[1])
        assert fid in id_to_pos, f"FID {fid} not found in raw dataset index!"
        pos = id_to_pos[fid]

        (ndvi_raw, doy_raw), y, fid_ret = ds[pos]
        assert fid_ret == fid, f"FID mismatch: {fid_ret} != {fid}"

        # Recompute two-sided preprocessing
        smoothed_recomputed, _ = _resample_and_smooth(ndvi_raw, doy_raw)
        diff = float(
            np.max(np.abs(smoothed_recomputed.astype(np.float32) - rec.ndvi_smoothed))
        )
        if diff > max_diff_overall:
            max_diff_overall = diff

        diffs_by_split[sp].append(diff)
        if diff >= 1e-5:
            # STOP and write BLOCKED
            blocked_msg = f"ALIGNMENT GATE FAILED on season {sid}: max_diff={diff:.8f} >= 1e-5"
            with open("ops/BLOCKED.md", "w", encoding="utf-8") as bf:
                bf.write(f"# BLOCKED\n\n{blocked_msg}\n")
            raise RuntimeError(blocked_msg)

        # Compute prefix series
        x_pref, fb = compute_prefix_series_single(ndvi_raw, doy_raw)
        prefix_data[sp].append(
            {
                "season_id": sid,
                "x_prefix": x_pref,
                "labels": rec.labels,
                "doy": rec.doy,
                "mask": np.ones(len(DOY_GRID), dtype=bool),
                "fallback_steps": fb,
            }
        )

        if (i + 1) % 500 == 0 or (i + 1) == len(all_cached_recs):
            print(
                f"  Processed {i + 1}/{len(all_cached_recs)} seasons (elapsed {time.time() - t_align:.1f} s, running max diff: {max_diff_overall:.8f})",
                flush=True,
            )

    print(
        f"Alignment gate PASSED on all 2,655 seasons! Maximum absolute difference = {max_diff_overall:.8e} < 1e-5.",
        flush=True,
    )

    # Save alignment table
    align_summary_rows = []
    for sp in ["train", "val", "test"]:
        d_list = diffs_by_split[sp]
        align_summary_rows.append(
            {
                "split": sp,
                "n_seasons": len(d_list),
                "max_abs_diff": float(np.max(d_list)),
                "mean_abs_diff": float(np.mean(d_list)),
                "p99_abs_diff": float(np.percentile(d_list, 99)),
                "fraction_under_1e5": float(np.mean(np.array(d_list) < 1e-5)),
                "status": "PASSED",
            }
        )
    # Total
    all_diffs = (
        diffs_by_split["train"] + diffs_by_split["val"] + diffs_by_split["test"]
    )
    align_summary_rows.append(
        {
            "split": "all",
            "n_seasons": len(all_diffs),
            "max_abs_diff": float(np.max(all_diffs)),
            "mean_abs_diff": float(np.mean(all_diffs)),
            "p99_abs_diff": float(np.percentile(all_diffs, 99)),
            "fraction_under_1e5": float(np.mean(np.array(all_diffs) < 1e-5)),
            "status": "PASSED",
        }
    )
    align_df = pd.DataFrame(align_summary_rows)
    align_path = TABLES_DIR / "ext_F3_alignment.csv"
    align_df.to_csv(align_path, index=False)
    print(f"Saved alignment report to {align_path}", flush=True)

    # Save prefix datasets
    print("Saving prefix datasets to data/external/f3/...", flush=True)
    saved_paths = {}
    for sp in ["train", "val", "test"]:
        items = prefix_data[sp]
        sids = np.array([it["season_id"] for it in items])
        x_pref = np.stack([it["x_prefix"] for it in items], axis=0)
        labels = np.stack([it["labels"] for it in items], axis=0)
        doy = np.stack([it["doy"] for it in items], axis=0)
        mask = np.stack([it["mask"] for it in items], axis=0)
        fallback = np.array([it["fallback_steps"] for it in items], dtype=np.int32)

        out_npz = OUT_DIR / f"ext_F3_prefix_{sp}.npz"
        np.savez_compressed(
            out_npz,
            season_ids=sids,
            x_prefix=x_pref,
            labels=labels,
            doy=doy,
            mask=mask,
            fallback_steps=fallback,
        )
        saved_paths[sp] = str(out_npz)
        print(
            f"  [{sp}] Saved {len(sids)} seasons to {out_npz} (x_prefix: {x_pref.shape}, mean fallback: {np.mean(fallback):.2f})",
            flush=True,
        )

    return {
        "max_diff_overall": max_diff_overall,
        "saved_paths": saved_paths,
        "alignment_df": align_df,
    }


if __name__ == "__main__":
    run_alignment_and_prefix_generation()
