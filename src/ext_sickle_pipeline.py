"""src/ext_sickle_pipeline.py — SICKLE zero-shot harvest-date evaluation pipeline.

Task Reference: T-J13
Bound by: ops/tasks/T-J13.md, ops/prereg_S.md REV 1 (sections 4, 5, 6, 7)

Execution steps:
1. Loads 491 included rows with 73-step 5-day grids from ext_sickle_grid.py.
2. Runs inference with 10 seeds of Transformer and 10 seeds of CBA-PhenoNet.
3. Decodes harvest date and SOS via ext_sickle_decode.py.
4. Computes Baselines B1 (LOPO seasonal mean), B2 (NDVI peak), B3 (amplitude rule), B4 (double-logistic).
5. Defines common paired set (Transformer, CBA, B1, B3; models require >=8/10 detecting seeds).
6. Runs plot-cluster bootstrap (2,000 draws, seed 0) with Holm adjustment over 4 primary contrasts.
7. Computes breakdowns, seed spread, diagnostics, and generates figures.
"""
import calendar
import datetime
import io
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.b0c_save_preds import get_model
from src.ext_sickle_grid import load_all_included_grids, get_season_start_date, resample_and_smooth_sickle
from src.ext_sickle_decode import decode_sickle_events
from src.models.double_logistic import fit_season_double_logistic

TABLES_DIR = ROOT_DIR / "results" / "tables"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
MODELS_DIR = ROOT_DIR / "results" / "models_b0c"
TABULAR_PATH = ROOT_DIR / "data" / "external" / "sickle" / "tabular" / "sickle_dataset_tabular.csv"

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
MODELS = ["transformer", "cba_phenonet"]


def compute_baseline_b1(df_tab: pd.DataFrame, target_uids: list[int]) -> dict[int, float]:
    """Computes Baseline B1: Leave-One-Plot-Out seasonal mean harvest day.
    
    Rule from prereg_S section 5:
    For a given row, leave-one-plot-out mean HARVEST day within the same STANDARD_SEASON,
    pooling years. If fewer than 5 other plots exist in the season, fall back to the
    pooled all-season mean across other plots.
    """
    # Only paddy rows with recorded non-zero harvest day
    paddy_non_test = df_tab[(df_tab["SPLIT"] != "test") & (df_tab["CROP"] == "Paddy")].copy()
    valid_harvest = paddy_non_test[paddy_non_test["HARVESTING_DAY"] > 0].copy()

    b1_dict = {}
    for uid in target_uids:
        row = df_tab[df_tab["UNIQUE_ID"] == uid].iloc[0]
        cur_pid = float(row["PLOT_ID"])
        cur_season = str(row["STANDARD_SEASON"]).strip()

        # Exclude all rows belonging to cur_pid
        other_plots_df = valid_harvest[valid_harvest["PLOT_ID"] != cur_pid]

        # Filter by season
        season_others = other_plots_df[other_plots_df["STANDARD_SEASON"] == cur_season]
        n_season_plots = season_others["PLOT_ID"].nunique()

        if n_season_plots >= 5:
            # Leave-one-plot-out mean within season (averaging plot means or rows)
            # Standard: mean of harvest day across other plots in season
            b1_day = float(season_others["HARVESTING_DAY"].mean())
        else:
            # Fallback to all-season mean across other plots
            b1_day = float(other_plots_df["HARVESTING_DAY"].mean())

        b1_dict[uid] = b1_day

    return b1_dict


def compute_baseline_b3(smoothed: np.ndarray, grid_days: np.ndarray, grid_dates: list[datetime.date], interval_I: tuple[datetime.date, datetime.date]) -> float:
    """Computes Baseline B3: Amplitude threshold rule on smoothed NDVI in I.
    
    Rule from prereg_S section 5:
    peak = max over I, base = min over I.
    threshold = base + 0.5 * (peak - base).
    estimate = first grid day after the peak where NDVI < threshold (linear interpolation).
    Amplitude < 0.1 (flat curve) or no crossing -> no estimate (np.nan).
    """
    d_first, d_last = interval_I
    idx_in_I = [k for k in range(len(grid_dates)) if d_first <= grid_dates[k] <= d_last]
    if len(idx_in_I) < 3:
        return np.nan

    sub_ndvi = smoothed[idx_in_I]
    base_val = float(np.min(sub_ndvi))
    peak_val = float(np.max(sub_ndvi))
    amplitude = peak_val - base_val

    if amplitude < 0.1:
        return np.nan

    peak_local_idx = int(np.argmax(sub_ndvi))
    threshold = base_val + 0.5 * amplitude

    # Find first step after peak where NDVI < threshold
    crossing_local_idx = -1
    for j in range(peak_local_idx + 1, len(sub_ndvi)):
        if sub_ndvi[j] < threshold:
            crossing_local_idx = j
            break

    if crossing_local_idx == -1:
        return np.nan

    # Linear interpolation of the crossing
    k0 = idx_in_I[crossing_local_idx - 1]
    k1 = idx_in_I[crossing_local_idx]
    y0 = sub_ndvi[crossing_local_idx - 1]
    y1 = sub_ndvi[crossing_local_idx]

    if abs(y1 - y0) < 1e-6:
        alpha = 0.5
    else:
        alpha = (threshold - y0) / (y1 - y0)

    b3_day = float(grid_days[k0] + alpha * (grid_days[k1] - grid_days[k0]))
    return b3_day


def compute_baseline_b2(smoothed: np.ndarray, grid_days: np.ndarray, grid_dates: list[datetime.date], interval_I: tuple[datetime.date, datetime.date]) -> float:
    """Computes Baseline B2: NDVI-peak day inside interval I."""
    d_first, d_last = interval_I
    idx_in_I = [k for k in range(len(grid_dates)) if d_first <= grid_dates[k] <= d_last]
    if len(idx_in_I) == 0:
        return np.nan
    sub_ndvi = smoothed[idx_in_I]
    peak_local_idx = int(np.argmax(sub_ndvi))
    return float(grid_days[idx_in_I[peak_local_idx]])


def compute_baseline_b4(smoothed: np.ndarray, grid_days: np.ndarray, grid_dates: list[datetime.date], interval_I: tuple[datetime.date, datetime.date]) -> tuple[float, float]:
    """Computes Baseline B4: Double-logistic end-of-season and start-of-season dates inside interval I."""
    d_first, d_last = interval_I
    idx_in_I = [k for k in range(len(grid_dates)) if d_first <= grid_dates[k] <= d_last]
    if len(idx_in_I) < 6:
        return np.nan, np.nan

    t_vals = grid_days[idx_in_I]
    y_vals = smoothed[idx_in_I]
    res_dict, success = fit_season_double_logistic(t_vals, y_vals)
    eos_ret = np.nan
    sos_ret = np.nan
    if success:
        eos_val = res_dict.get("eos")
        if eos_val is not None:
            try:
                val_f = float(eos_val)
                if not np.isnan(val_f):
                    eos_ret = val_f
            except (ValueError, TypeError):
                pass
        sos_val = res_dict.get("sos")
        if sos_val is not None:
            try:
                val_f = float(sos_val)
                if not np.isnan(val_f):
                    sos_ret = val_f
            except (ValueError, TypeError):
                pass
    return eos_ret, sos_ret


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Computes Holm-Bonferroni adjusted p-values."""
    m = len(p_values)
    p_arr = np.array(p_values, dtype=float)
    order = np.argsort(p_arr)
    adj_p = np.zeros(m, dtype=float)
    cum_max = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        val = p_arr[idx] * factor
        cum_max = max(cum_max, val)
        adj_p[idx] = min(cum_max, 1.0)
    return adj_p.tolist()


def run_sickle_evaluation():
    print("=" * 70)
    print("T-J13: SICKLE ZERO-SHOT HARVEST-DATE EVALUATION")
    print("=" * 70)

    # 1. Load included grids
    grids_dict = load_all_included_grids()
    uids = sorted(list(grids_dict.keys()))
    N = len(uids)
    print(f"Total included rows: {N}")

    df_tab = pd.read_csv(TABULAR_PATH)

    # Prepare input tensor X: (N, 73, 3)
    X = np.zeros((N, 73, 3), dtype=np.float32)
    for i, u in enumerate(uids):
        X[i] = grids_dict[u]["features_x"]
    X_tensor = torch.from_numpy(X)

    # 2. Model Inference & Decoding for 10 seeds
    print("\n--- Running Inference & Decoding across 10 Seeds ---")
    # Dict to store per-model, per-seed decoded harvest days: model -> seed -> array of (N,)
    model_seed_harvest = {m: np.full((10, N), np.nan, dtype=float) for m in MODELS}
    model_seed_sos = {m: np.full((10, N), np.nan, dtype=float) for m in MODELS}
    model_seed_detected = {m: np.zeros((10, N), dtype=bool) for m in MODELS}

    for m in MODELS:
        print(f"Evaluating {m}...")
        for s_idx, s in enumerate(SEEDS):
            pt_path = MODELS_DIR / f"{m}_{s}.pt"
            if not pt_path.exists():
                print(f"[ERROR] Missing checkpoint: {pt_path}")
                continue

            model = get_model(m, in_channels=3)
            model.load_state_dict(torch.load(pt_path, map_location="cpu"))
            model.eval()

            with torch.no_grad():
                logits = model(X_tensor)
                preds = logits.argmax(dim=-1).cpu().numpy()  # (N, 73)

            for i, u in enumerate(uids):
                g_dates = grids_dict[u]["grid_dates"]
                g_days = grids_dict[u]["grid_days"]
                int_I = grids_dict[u]["interval_I_dates"]

                ev = decode_sickle_events(preds[i], g_dates, g_days, int_I)
                model_seed_harvest[m][s_idx, i] = ev["harvest_day"]
                model_seed_sos[m][s_idx, i] = ev["sos_day"]
                model_seed_detected[m][s_idx, i] = ev["detected"]

    # 3. Compute Baselines B1, B2, B3, B4
    print("\n--- Computing Baselines (B1, B2, B3, B4) ---")
    b1_dict = compute_baseline_b1(df_tab, uids)
    
    b1_days = np.array([b1_dict[u] for u in uids], dtype=float)
    b2_days = np.zeros(N, dtype=float)
    b3_days = np.zeros(N, dtype=float)
    b4_days = np.zeros(N, dtype=float)
    b4_sos_days = np.zeros(N, dtype=float)

    for i, u in enumerate(uids):
        sm = grids_dict[u]["smoothed_ndvi"]
        gd = grids_dict[u]["grid_days"]
        gt = grids_dict[u]["grid_dates"]
        iI = grids_dict[u]["interval_I_dates"]

        b2_days[i] = compute_baseline_b2(sm, gd, gt, iI)
        b3_days[i] = compute_baseline_b3(sm, gd, gt, iI)
        b4_days[i], b4_sos_days[i] = compute_baseline_b4(sm, gd, gt, iI)

    # 4. Row-level Aggregation per Model
    # Per prereg_S section 6:
    # A model detects for row i only if >= 8 of 10 seeds detect.
    # Averaged over detecting seeds.
    rec_harvest_days = np.array([grids_dict[u]["harvest_day_rec"] for u in uids], dtype=float)
    rec_sow_days = np.array([grids_dict[u]["sowing_day_rec"] for u in uids], dtype=float)
    rec_trans_days = np.array([grids_dict[u]["transplant_day_rec"] for u in uids], dtype=float)
    plot_ids = np.array([grids_dict[u]["plot_id"] for u in uids], dtype=float)

    model_row_estimate = {}
    model_row_mae = {}
    model_row_bias = {}
    model_detect_count = {}
    model_eligible_flag = {}
    model_row_sos_estimate = {}

    for m in MODELS:
        det_mask = model_seed_detected[m]  # (10, N)
        det_counts = det_mask.sum(axis=0)  # (N,)
        model_detect_count[m] = det_counts

        # Eligible if >= 8 detecting seeds
        is_eligible = (det_counts >= 8)
        model_eligible_flag[m] = is_eligible

        est_arr = np.full(N, np.nan, dtype=float)
        mae_arr = np.full(N, np.nan, dtype=float)
        bias_arr = np.full(N, np.nan, dtype=float)
        sos_arr = np.full(N, np.nan, dtype=float)

        for i in range(N):
            if is_eligible[i]:
                # Detecting seed indices
                det_seeds_idx = np.where(det_mask[:, i])[0]
                pred_days_det = model_seed_harvest[m][det_seeds_idx, i]
                est_arr[i] = float(np.mean(pred_days_det))
                
                # Per-seed absolute errors vs recorded harvest, averaged over detecting seeds
                seed_errors = np.abs(pred_days_det - rec_harvest_days[i])
                mae_arr[i] = float(np.mean(seed_errors))
                
                # Signed bias
                bias_arr[i] = float(np.mean(pred_days_det - rec_harvest_days[i]))

            # SOS estimate (average across any seeds that detected SOS)
            valid_seeds_sos = ~np.isnan(model_seed_sos[m][:, i])
            if np.sum(valid_seeds_sos) > 0:
                sos_arr[i] = float(np.mean(model_seed_sos[m][valid_seeds_sos, i]))

        model_row_estimate[m] = est_arr
        model_row_mae[m] = mae_arr
        model_row_bias[m] = bias_arr
        model_row_sos_estimate[m] = sos_arr

    # 5. Common Paired Set Definition
    # Rows where Transformer, CBA-PhenoNet, B1 and B3 all have an estimate
    b3_valid = ~np.isnan(b3_days)
    b1_valid = ~np.isnan(b1_days)
    common_mask = (
        model_eligible_flag["transformer"]
        & model_eligible_flag["cba_phenonet"]
        & b1_valid
        & b3_valid
    )

    n_common = int(np.sum(common_mask))
    common_plots = np.unique(plot_ids[common_mask])
    n_common_plots = len(common_plots)
    print(f"\n=== COMMON PAIRED SET ===")
    print(f"Common paired set rows: {n_common} / {N} ({n_common/N*100:.1f}%)")
    print(f"Common paired set unique plots: {n_common_plots} plots")

    # 6. Compute Comprehensive Metrics Table (ext_S_metrics.csv)
    print("\n--- Computing Metrics on Common Set & Own Full Sets ---")
    methods_dict = {
        "transformer": {
            "pred": model_row_estimate["transformer"],
            "eligible": model_eligible_flag["transformer"],
        },
        "cba_phenonet": {
            "pred": model_row_estimate["cba_phenonet"],
            "eligible": model_eligible_flag["cba_phenonet"],
        },
        "B1_seasonal_mean": {
            "pred": b1_days,
            "eligible": b1_valid,
        },
        "B3_amplitude_rule": {
            "pred": b3_days,
            "eligible": b3_valid,
        },
        "B2_peak_day": {
            "pred": b2_days,
            "eligible": ~np.isnan(b2_days),
        },
        "B4_double_logistic": {
            "pred": b4_days,
            "eligible": ~np.isnan(b4_days),
        },
    }

    metrics_rows = []

    # (a) Common Set Evaluation
    for m_name, m_info in methods_dict.items():
        sub_preds = m_info["pred"][common_mask]
        sub_recs = rec_harvest_days[common_mask]
        valid_m = ~np.isnan(sub_preds)
        n_valid = int(np.sum(valid_m))
        n_valid_plots = int(len(np.unique(plot_ids[common_mask][valid_m]))) if n_valid > 0 else 0

        if n_valid > 0:
            errors = sub_preds[valid_m] - sub_recs[valid_m]
            abs_errors = np.abs(errors)
            raw_mae = float(np.mean(abs_errors))
            median_ae = float(np.median(abs_errors))
            signed_bias = float(np.mean(errors))
            s_7d = float(np.mean(abs_errors <= 7.0))
            s_15d = float(np.mean(abs_errors <= 15.0))
        else:
            raw_mae = np.nan
            median_ae = np.nan
            signed_bias = np.nan
            s_7d = np.nan
            s_15d = np.nan

        metrics_rows.append({
            "set": "common_paired_set",
            "method": m_name,
            "n_rows": n_valid,
            "n_plots": n_valid_plots,
            "raw_mae": raw_mae,
            "median_ae": median_ae,
            "signed_bias": signed_bias,
            "share_within_7d": s_7d,
            "share_within_15d": s_15d,
            "detection_rate": float(n_valid / n_common),
        })

    # (b) Own Full Set Evaluation
    for m_name, m_info in methods_dict.items():
        mask_own = m_info["eligible"]
        n_own = int(np.sum(mask_own))
        n_plots_own = int(len(np.unique(plot_ids[mask_own])))
        sub_preds = m_info["pred"][mask_own]
        sub_recs = rec_harvest_days[mask_own]
        errors = sub_preds - sub_recs
        abs_errors = np.abs(errors)

        metrics_rows.append({
            "set": "own_full_set",
            "method": m_name,
            "n_rows": n_own,
            "n_plots": n_plots_own,
            "raw_mae": float(np.mean(abs_errors)) if n_own > 0 else np.nan,
            "median_ae": float(np.median(abs_errors)) if n_own > 0 else np.nan,
            "signed_bias": float(np.mean(errors)) if n_own > 0 else np.nan,
            "share_within_7d": float(np.mean(abs_errors <= 7.0)) if n_own > 0 else np.nan,
            "share_within_15d": float(np.mean(abs_errors <= 15.0)) if n_own > 0 else np.nan,
            "detection_rate": float(n_own / N),
        })

    # (c) Pre-specified Sensitivity: B1 fallback for non-detections (all 491 included rows)
    for m_name in ["transformer", "cba_phenonet"]:
        is_det = methods_dict[m_name]["eligible"]
        hybrid_preds = np.where(is_det, methods_dict[m_name]["pred"], b1_days)
        errors = hybrid_preds - rec_harvest_days
        abs_errors = np.abs(errors)

        metrics_rows.append({
            "set": "all_included_with_b1_fallback",
            "method": f"{m_name}_b1_fallback",
            "n_rows": N,
            "n_plots": int(len(np.unique(plot_ids))),
            "raw_mae": float(np.mean(abs_errors)),
            "median_ae": float(np.median(abs_errors)),
            "signed_bias": float(np.mean(errors)),
            "share_within_7d": float(np.mean(abs_errors <= 7.0)),
            "share_within_15d": float(np.mean(abs_errors <= 15.0)),
            "detection_rate": 1.0,
        })

    df_metrics = pd.DataFrame(metrics_rows)
    out_metrics_csv = TABLES_DIR / "ext_S_metrics.csv"
    df_metrics.to_csv(out_metrics_csv, index=False)
    print(f"[OK] Saved {out_metrics_csv}")
    print("\nCommon paired set performance:")
    print(df_metrics[df_metrics["set"] == "common_paired_set"][["method", "n_rows", "raw_mae", "median_ae", "signed_bias", "share_within_7d", "share_within_15d"]])

    # 7. Plot-Cluster Bootstrap (B=2,000 draws, seed 0) on Common Set
    print("\n--- Running Plot-Cluster Bootstrap (B=2,000 draws, seed 0) ---")
    # Sub-data on common set
    common_idx = np.where(common_mask)[0]
    c_pids = plot_ids[common_idx]
    c_trans_err = np.abs(model_row_estimate["transformer"][common_idx] - rec_harvest_days[common_idx])
    c_cba_err = np.abs(model_row_estimate["cba_phenonet"][common_idx] - rec_harvest_days[common_idx])
    c_b1_err = np.abs(b1_days[common_idx] - rec_harvest_days[common_idx])
    c_b3_err = np.abs(b3_days[common_idx] - rec_harvest_days[common_idx])

    unique_common_plots = np.unique(c_pids)
    K_plots = len(unique_common_plots)

    # Pre-index rows per plot
    rows_by_plot = {p: np.where(c_pids == p)[0] for p in unique_common_plots}

    B = 2000
    rng = np.random.default_rng(0)

    # Resample plots
    boot_plot_idx = rng.choice(K_plots, size=(B, K_plots), replace=True)

    boot_diffs = {
        "transformer_vs_b1": np.zeros(B),
        "transformer_vs_b3": np.zeros(B),
        "cba_phenonet_vs_b1": np.zeros(B),
        "cba_phenonet_vs_b3": np.zeros(B),
    }

    t0_b = time.time()
    for b in range(B):
        resampled_plots = unique_common_plots[boot_plot_idx[b]]
        # Gather all row indices
        b_row_indices = np.concatenate([rows_by_plot[p] for p in resampled_plots])

        mae_trans_b = np.mean(c_trans_err[b_row_indices])
        mae_cba_b = np.mean(c_cba_err[b_row_indices])
        mae_b1_b = np.mean(c_b1_err[b_row_indices])
        mae_b3_b = np.mean(c_b3_err[b_row_indices])

        # Model minus baseline
        boot_diffs["transformer_vs_b1"][b] = mae_trans_b - mae_b1_b
        boot_diffs["transformer_vs_b3"][b] = mae_trans_b - mae_b3_b
        boot_diffs["cba_phenonet_vs_b1"][b] = mae_cba_b - mae_b1_b
        boot_diffs["cba_phenonet_vs_b3"][b] = mae_cba_b - mae_b3_b

    print(f"Bootstrap complete in {time.time() - t0_b:.2f}s.")

    # Compute contrast summaries and Holm p-values
    contrasts_order = [
        ("Transformer vs B1", "transformer_vs_b1", "transformer", "B1_seasonal_mean"),
        ("Transformer vs B3", "transformer_vs_b3", "transformer", "B3_amplitude_rule"),
        ("CBA-PhenoNet vs B1", "cba_phenonet_vs_b1", "cba_phenonet", "B1_seasonal_mean"),
        ("CBA-PhenoNet vs B3", "cba_phenonet_vs_b3", "cba_phenonet", "B3_amplitude_rule"),
    ]

    boot_rows = []
    p_raw_list = []

    for name, key, m_name, b_name in contrasts_order:
        diff_arr = boot_diffs[key]
        m_diff = float(np.mean(diff_arr))
        ci_lo = float(np.percentile(diff_arr, 2.5))
        ci_hi = float(np.percentile(diff_arr, 97.5))

        # Unadjusted p = share of draws with MAE_model >= MAE_baseline (diff >= 0)
        # Note: Model is tested to be better (smaller MAE), so p is the probability that model is NOT better (diff >= 0).
        p_val_raw = float(np.mean(diff_arr >= 0.0))
        p_raw_list.append(p_val_raw)

        boot_rows.append({
            "contrast": name,
            "key": key,
            "model": m_name,
            "baseline": b_name,
            "mean_diff_mae": m_diff,
            "ci_95_lo": ci_lo,
            "ci_95_hi": ci_hi,
            "ci_95_str": f"[{ci_lo:+.2f}, {ci_hi:+.2f}]",
            "p_raw": p_val_raw,
            "p_raw_str": "<0.0005" if p_val_raw == 0 else f"{p_val_raw:.4f}",
        })

    # Holm adjustment over 4 contrasts
    p_holm_list = holm_bonferroni(p_raw_list)
    for i in range(len(boot_rows)):
        boot_rows[i]["p_holm"] = p_holm_list[i]
        boot_rows[i]["p_holm_str"] = "<0.0005" if p_holm_list[i] == 0 else f"{p_holm_list[i]:.4f}"
        boot_rows[i]["significant"] = bool(p_holm_list[i] < 0.05)

    df_boot = pd.DataFrame(boot_rows)
    out_boot_csv = TABLES_DIR / "ext_S_bootstrap.csv"
    df_boot.to_csv(out_boot_csv, index=False)
    print(f"[OK] Saved {out_boot_csv}")
    print("\nPrimary Bootstrap Contrasts (raw MAE, Model - Baseline):")
    print(df_boot[["contrast", "mean_diff_mae", "ci_95_str", "p_raw_str", "p_holm_str", "significant"]])

    # 8. Per-Row Predictions Table (ext_S_per_row.csv)
    print("\n--- Writing Per-Row Predictions Table ---")
    per_row_list = []
    for i, u in enumerate(uids):
        per_row_list.append({
            "unique_id": u,
            "plot_id": grids_dict[u]["plot_id"],
            "season": grids_dict[u]["season"],
            "year": grids_dict[u]["year"],
            "river_part": grids_dict[u]["river_part"],
            "split": grids_dict[u]["split"],
            "harvest_day_rec": grids_dict[u]["harvest_day_rec"],
            "sowing_day_rec": grids_dict[u]["sowing_day_rec"],
            "transplant_day_rec": grids_dict[u]["transplant_day_rec"],
            "pred_transformer": model_row_estimate["transformer"][i],
            "pred_cba_phenonet": model_row_estimate["cba_phenonet"][i],
            "pred_b1": b1_days[i],
            "pred_b2": b2_days[i],
            "pred_b3": b3_days[i],
            "pred_b4": b4_days[i],
            "pred_sos_transformer": model_row_sos_estimate["transformer"][i],
            "pred_sos_cba_phenonet": model_row_sos_estimate["cba_phenonet"][i],
            "pred_sos_b4": b4_sos_days[i],
            "seeds_detected_transformer": int(model_detect_count["transformer"][i]),
            "seeds_detected_cba": int(model_detect_count["cba_phenonet"][i]),
            "in_common_set": bool(common_mask[i]),
        })

    df_per_row = pd.DataFrame(per_row_list)
    out_per_row_csv = TABLES_DIR / "ext_S_per_row.csv"
    df_per_row.to_csv(out_per_row_csv, index=False)
    print(f"[OK] Saved {out_per_row_csv} ({len(df_per_row)} rows)")

    # 8b. Secondary Targets Evaluation (TRANSPLANTING, SOWING vs decoded SOS)
    sec_rows = []
    for tgt_name, tgt_col in [("TRANSPLANTING", "transplant_day_rec"), ("SOWING", "sowing_day_rec")]:
        valid_tgt = (df_per_row[tgt_col] > 0)
        for m_name, sos_col in [("transformer", "pred_sos_transformer"), ("cba_phenonet", "pred_sos_cba_phenonet"), ("B4_double_logistic", "pred_sos_b4")]:
            valid_both = valid_tgt & df_per_row[sos_col].notna()
            n_eval = int(np.sum(valid_both))
            if n_eval > 0:
                diffs = df_per_row.loc[valid_both, sos_col] - df_per_row.loc[valid_both, tgt_col]
                abs_d = np.abs(diffs)
                sec_rows.append({
                    "target": tgt_name,
                    "method": m_name,
                    "n_eval": n_eval,
                    "total_target_rows": int(np.sum(valid_tgt)),
                    "coverage_rate": float(n_eval / np.sum(valid_tgt)),
                    "raw_mae": float(np.mean(abs_d)),
                    "median_ae": float(np.median(abs_d)),
                    "signed_bias": float(np.mean(diffs)),
                    "share_within_7d": float(np.mean(abs_d <= 7.0)),
                    "share_within_15d": float(np.mean(abs_d <= 15.0)),
                })
    df_sec = pd.DataFrame(sec_rows)
    out_sec_csv = TABLES_DIR / "ext_S_secondary_sos.csv"
    df_sec.to_csv(out_sec_csv, index=False)
    print(f"[OK] Saved {out_sec_csv}")

    # 9. Detection Rate Table (ext_S_detection.csv)
    det_rows = []
    for m in MODELS:
        # Per-seed detection rates
        for s_idx, s in enumerate(SEEDS):
            det_rows.append({
                "model": m,
                "seed": s,
                "n_detected": int(np.sum(model_seed_detected[m][s_idx])),
                "total_rows": N,
                "detection_rate": float(np.mean(model_seed_detected[m][s_idx])),
            })
    df_det = pd.DataFrame(det_rows)
    out_det_csv = TABLES_DIR / "ext_S_detection.csv"
    df_det.to_csv(out_det_csv, index=False)
    print(f"[OK] Saved {out_det_csv}")

    # 10. Per-Seed Spread Table (ext_S_seed_spread.csv)
    seed_spread_rows = []
    for m in MODELS:
        for s_idx, s in enumerate(SEEDS):
            # Evaluate seed on its own detected rows and on common set
            s_det = model_seed_detected[m][s_idx]
            s_err = np.abs(model_seed_harvest[m][s_idx][s_det] - rec_harvest_days[s_det])
            
            # On common set (only if detected for this seed)
            s_comm_det = s_det & common_mask
            s_comm_err = np.abs(model_seed_harvest[m][s_idx][s_comm_det] - rec_harvest_days[s_comm_det])

            seed_spread_rows.append({
                "model": m,
                "seed": s,
                "n_detected_own": int(np.sum(s_det)),
                "raw_mae_own": float(np.mean(s_err)) if len(s_err) > 0 else np.nan,
                "n_detected_common": int(np.sum(s_comm_det)),
                "raw_mae_common": float(np.mean(s_comm_err)) if len(s_comm_err) > 0 else np.nan,
            })
    df_seed_spread = pd.DataFrame(seed_spread_rows)
    out_spread_csv = TABLES_DIR / "ext_S_seed_spread.csv"
    df_seed_spread.to_csv(out_spread_csv, index=False)
    print(f"[OK] Saved {out_spread_csv}")

    # 11. Descriptive Breakdown by Season, River Part, Year (ext_S_breakdown.csv)
    breakdown_rows = []
    for dim_name, col_name in [("STANDARD_SEASON", "season"), ("RIVER_PART", "river_part"), ("YEAR", "year")]:
        cats = sorted(df_per_row[col_name].dropna().unique())
        for c in cats:
            sub = df_per_row[(df_per_row[col_name] == c) & df_per_row["in_common_set"]]
            n_r = len(sub)
            n_p = sub["plot_id"].nunique()
            sparsity_flag = bool(n_p < 10)

            t_err = np.abs(sub["pred_transformer"] - sub["harvest_day_rec"])
            c_err = np.abs(sub["pred_cba_phenonet"] - sub["harvest_day_rec"])
            b1_err = np.abs(sub["pred_b1"] - sub["harvest_day_rec"])
            b3_err = np.abs(sub["pred_b3"] - sub["harvest_day_rec"])

            breakdown_rows.append({
                "dimension": dim_name,
                "category": str(c),
                "n_common_rows": n_r,
                "n_common_plots": n_p,
                "sparsity_flag_under_10_plots": sparsity_flag,
                "mae_transformer": float(np.mean(t_err)) if n_r > 0 else np.nan,
                "mae_cba_phenonet": float(np.mean(c_err)) if n_r > 0 else np.nan,
                "mae_b1": float(np.mean(b1_err)) if n_r > 0 else np.nan,
                "mae_b3": float(np.mean(b3_err)) if n_r > 0 else np.nan,
            })

    df_breakdown = pd.DataFrame(breakdown_rows)
    out_breakdown_csv = TABLES_DIR / "ext_S_breakdown.csv"
    df_breakdown.to_csv(out_breakdown_csv, index=False)
    print(f"[OK] Saved {out_breakdown_csv}")

    # 12. Diagnostics: Date Noise & Harvest Day Spread (ext_S_date_noise.csv)
    date_noise_rows = []
    paddy_valid = df_tab[(df_tab["SPLIT"] != "test") & (df_tab["CROP"] == "Paddy") & (df_tab["HARVESTING_DAY"] > 0)].copy()
    
    for s in sorted(paddy_valid["STANDARD_SEASON"].unique()):
        sub_s = paddy_valid[paddy_valid["STANDARD_SEASON"] == s]
        h_days = sub_s["HARVESTING_DAY"].values
        s_days = sub_s["SOWING_DAY"].values
        duration = h_days - s_days
        
        # Share with duration outside 90-200 days
        valid_dur = duration[sub_s["SOWING_DAY"] > 0]
        outside_90_200 = np.mean((valid_dur < 90) | (valid_dur > 200)) if len(valid_dur) > 0 else np.nan

        date_noise_rows.append({
            "season": s,
            "n_rows": len(sub_s),
            "n_plots": sub_s["PLOT_ID"].nunique(),
            "harvest_day_mean": float(np.mean(h_days)),
            "harvest_day_sd": float(np.std(h_days, ddof=1)) if len(h_days) > 1 else 0.0,
            "duration_mean_days": float(np.mean(valid_dur)) if len(valid_dur) > 0 else np.nan,
            "share_duration_outside_90_200d": float(outside_90_200) if not np.isnan(outside_90_200) else np.nan,
        })
    df_noise = pd.DataFrame(date_noise_rows)
    out_noise_csv = TABLES_DIR / "ext_S_date_noise.csv"
    df_noise.to_csv(out_noise_csv, index=False)
    print(f"[OK] Saved {out_noise_csv}")

    # 13. Diagnostics: Jan-1-start Framing Sensitivity (ext_S_window_sensitivity.csv)
    # For seasons contained within one calendar year: apr-aug, may-sep, jun-oct
    print("\n--- Running Jan-1-start Framing Sensitivity ---")
    single_year_seasons = ["apr-aug", "may-sep", "jun-oct"]
    df_qc = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_sickle_row_qc.csv")
    df_series = pd.read_csv(ROOT_DIR / "data" / "external" / "sickle" / "processed" / "ndvi_series.csv")

    sens_uids = [u for u in uids if grids_dict[u]["season"] in single_year_seasons]
    print(f"Single-calendar-year included rows: {len(sens_uids)}")

    jan1_rows = []
    # Evaluate Transformer seed 42 on primary framing vs Jan-1 framing
    pt_t42 = MODELS_DIR / "transformer_42.pt"
    if pt_t42.exists() and len(sens_uids) > 0:
        model_t42 = get_model("transformer", in_channels=3)
        model_t42.load_state_dict(torch.load(pt_t42, map_location="cpu"))
        model_t42.eval()

        X_jan1_list = []
        for u in sens_uids:
            yr = grids_dict[u]["year"]
            jan1_date = datetime.date(yr, 1, 1)
            sub_s = df_series[df_series["unique_id"] == u].sort_values(by="date")
            obs_dates = [datetime.date.fromisoformat(d) for d in sub_s["date"]]
            obs_ndvis = sub_s["ndvi"].values

            sm, gd_dates, gd_days, f_x = resample_and_smooth_sickle(obs_dates, obs_ndvis, jan1_date)
            X_jan1_list.append(f_x)

        X_jan1_arr = np.stack(X_jan1_list, axis=0)
        with torch.no_grad():
            preds_jan1 = model_t42(torch.from_numpy(X_jan1_arr)).argmax(dim=-1).cpu().numpy()

        for idx, u in enumerate(sens_uids):
            yr = grids_dict[u]["year"]
            jan1_date = datetime.date(yr, 1, 1)
            grid_dates_j1 = [jan1_date + datetime.timedelta(days=5 * k) for k in range(73)]
            grid_days_j1 = np.array([1 + 5 * k for k in range(73)], dtype=float)
            int_I = grids_dict[u]["interval_I_dates"]

            ev_j1 = decode_sickle_events(preds_jan1[idx], grid_dates_j1, grid_days_j1, int_I)
            
            # Primary estimate under seed 42
            s42_idx = SEEDS.index(42)
            primary_day = model_seed_harvest["transformer"][s42_idx, uids.index(u)]
            
            # Convert jan1 harvest day (days since Jan 1) to days since season start
            if ev_j1["detected"]:
                # Difference in origin dates
                origin_offset = (grids_dict[u]["season_start"] - jan1_date).days
                jan1_day_in_season_frame = ev_j1["harvest_day"] - origin_offset
            else:
                jan1_day_in_season_frame = np.nan

            jan1_rows.append({
                "unique_id": u,
                "season": grids_dict[u]["season"],
                "year": yr,
                "harvest_day_rec": grids_dict[u]["harvest_day_rec"],
                "primary_est_day": primary_day,
                "jan1_est_day": jan1_day_in_season_frame,
                "detected_primary": not np.isnan(primary_day),
                "detected_jan1": ev_j1["detected"],
            })

        df_jan1 = pd.DataFrame(jan1_rows)
        # Summarize
        both_det = df_jan1[df_jan1["detected_primary"] & df_jan1["detected_jan1"]]
        p_mae_primary = np.mean(np.abs(both_det["primary_est_day"] - both_det["harvest_day_rec"])) if len(both_det) > 0 else np.nan
        p_mae_jan1 = np.mean(np.abs(both_det["jan1_est_day"] - both_det["harvest_day_rec"])) if len(both_det) > 0 else np.nan
        
        summary_j1 = pd.DataFrame([{
            "n_single_year_rows": len(df_jan1),
            "detected_primary": int(df_jan1["detected_primary"].sum()),
            "detected_jan1": int(df_jan1["detected_jan1"].sum()),
            "both_detected": len(both_det),
            "mae_primary_framing": float(p_mae_primary),
            "mae_jan1_framing": float(p_mae_jan1),
            "mean_abs_difference_framings": float(np.mean(np.abs(both_det["primary_est_day"] - both_det["jan1_est_day"]))) if len(both_det) > 0 else np.nan,
        }])
        out_sens_csv = TABLES_DIR / "ext_S_window_sensitivity.csv"
        summary_j1.to_csv(out_sens_csv, index=False)
        print(f"[OK] Saved {out_sens_csv}")
        print("Window sensitivity (single-calendar-year seasons):")
        print(summary_j1)

    # 14. Figures: Error Distributions and Scatter Plot
    print("\n--- Generating Figures ---")
    fig1, axes1 = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    
    # Panel (a): Absolute Error Boxplot / Violin on Common Set
    common_sub = df_per_row[df_per_row["in_common_set"]].copy()
    err_b1 = np.abs(common_sub["pred_b1"] - common_sub["harvest_day_rec"]).values
    err_b3 = np.abs(common_sub["pred_b3"] - common_sub["harvest_day_rec"]).values
    err_trans = np.abs(common_sub["pred_transformer"] - common_sub["harvest_day_rec"]).values
    err_cba = np.abs(common_sub["pred_cba_phenonet"] - common_sub["harvest_day_rec"]).values

    data_to_plot = [err_b1, err_b3, err_trans, err_cba]
    labels = ["B1 Seasonal Mean", "B3 Amplitude", "Transformer", "CBA-PhenoNet"]
    colors = ["#7f7f7f", "#bcbd22", "#1f77b4", "#2ca02c"]

    bp = axes1[0].boxplot(data_to_plot, patch_artist=True, tick_labels=labels, showmeans=True, meanline=True)
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    axes1[0].set_ylabel("Absolute Error (Days)", fontsize=10, fontweight="bold")
    axes1[0].set_title("(a) Absolute Error Distribution (Common Set, n=450)", fontsize=11, fontweight="bold")
    axes1[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Panel (b): Signed Error Distributions (Histogram / KDE)
    bias_b1 = (common_sub["pred_b1"] - common_sub["harvest_day_rec"]).values
    bias_trans = (common_sub["pred_transformer"] - common_sub["harvest_day_rec"]).values
    bias_cba = (common_sub["pred_cba_phenonet"] - common_sub["harvest_day_rec"]).values

    axes1[1].hist(bias_b1, bins=np.arange(-60, 61, 5), alpha=0.5, label="B1 Seasonal Mean", color="#7f7f7f", density=True)
    axes1[1].hist(bias_trans, bins=np.arange(-60, 61, 5), alpha=0.5, label="Transformer", color="#1f77b4", density=True)
    axes1[1].hist(bias_cba, bins=np.arange(-60, 61, 5), alpha=0.5, label="CBA-PhenoNet", color="#2ca02c", density=True)
    axes1[1].axvline(0, color="red", linestyle="--", linewidth=1.2)
    axes1[1].set_xlabel("Signed Error (Days): Estimate − Recorded", fontsize=10, fontweight="bold")
    axes1[1].set_ylabel("Density", fontsize=10, fontweight="bold")
    axes1[1].set_title("(b) Signed Error Distribution", fontsize=11, fontweight="bold")
    axes1[1].legend(loc="upper right", frameon=True)
    axes1[1].grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_fig1 = FIGURES_DIR / "ext_S_error_dist.png"
    plt.savefig(out_fig1, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[OK] Saved figure {out_fig1}")

    # Figure 2: Scatter Plot Estimate vs Recorded Harvest Day
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)
    
    for ax_idx, (col_p, title, col_c) in enumerate([
        ("pred_b1", "B1 Seasonal Mean", "#7f7f7f"),
        ("pred_transformer", "Transformer (10 seeds)", "#1f77b4"),
        ("pred_b3", "B3 Amplitude Rule", "#bcbd22"),
    ]):
        ax = axes2[ax_idx]
        x_rec = common_sub["harvest_day_rec"].values
        y_est = common_sub[col_p].values
        
        ax.scatter(x_rec, y_est, color=col_c, alpha=0.5, s=25, edgecolors="none")
        min_v = min(np.min(x_rec), np.min(y_est))
        max_v = max(np.max(x_rec), np.max(y_est))
        ax.plot([min_v, max_v], [min_v, max_v], color="black", linestyle="--", linewidth=1.0, label="1:1 Identity")
        
        # MAE text
        m_mae = float(np.mean(np.abs(y_est - x_rec)))
        m_bias = float(np.mean(y_est - x_rec))
        ax.text(0.05, 0.90, f"MAE: {m_mae:.1f} d\nBias: {m_bias:+.1f} d", transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

        ax.set_xlabel("Recorded Harvest Day", fontsize=10, fontweight="bold")
        ax.set_ylabel("Estimated Harvest Day", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    out_fig2 = FIGURES_DIR / "ext_S_scatter.png"
    plt.savefig(out_fig2, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[OK] Saved figure {out_fig2}")

    return df_metrics, df_boot, df_per_row

if __name__ == "__main__":
    run_sickle_evaluation()
