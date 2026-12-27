"""AU1 Evaluation Pipeline and Report Generator (prereg_AU1).

Evaluates:
1. 15-cell affine grid (14 perturbed + identity) and 4 extrapolation cells on validation.
2. Robustness endpoint P1 (14 cell upper bounds < 0.010, mild upper bound < 0.005).
3. Comparative robustness endpoint P1c (G_s lower bound > 0).
4. Non-inferiority endpoint P2 (clean F1 lower bound > -0.005).
5. 17-test intersection-union primary success claim.
6. 10-seed logit ensembles with parcel bootstrap (B=10,000, seed 0).
7. One-time exploratory evaluation on sealed test pack.
8. Writes results/tables/ext_AU1_*.csv and ops/AU1_report.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as st
import torch
from torch.utils.data import DataLoader

from src.data.breizhcrops_loader import _derive_phenology_labels
from src.ext_au1_train import (
    PackedNPZDataset,
    build_au1_model,
    compute_file_sha256,
)
from src.ext_h2_metrics import (
    compute_penalized_milestone_mae,
    compute_per_class_f1,
    compute_pooled_macro_f1,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTERNAL_H_DIR = ROOT_DIR / "data" / "external" / "h"
MODELS_DIR = ROOT_DIR / "results" / "models"
PREDS_DIR = ROOT_DIR / "results" / "preds"
TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_AU1_DIR = ROOT_DIR / "ops" / "AU1"
RECEIPTS_DIR = OPS_AU1_DIR / "receipts"

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
ARMS = ["ctrl", "aug"]

# 15 grid cells (14 perturbed + identity)
A_GRID = [0.70, 0.85, 1.00, 1.15, 1.30]
B_GRID = [-0.05, 0.00, 0.05]
GRID_CELLS = [(a, b) for a in A_GRID for b in B_GRID]
NON_IDENTITY_CELLS = [(a, b) for (a, b) in GRID_CELLS if not (a == 1.00 and b == 0.00)]
MILD_CELLS = [(0.85, -0.05), (0.85, 0.05), (1.15, -0.05), (1.15, 0.05)]

# 4 extrapolation cells (synthetic stress tests, descriptive only)
EXTRAPOLATION_CELLS = [(0.50, -0.10), (0.50, 0.10), (1.60, -0.10), (1.60, 0.10)]
ALL_EVAL_CELLS = GRID_CELLS + EXTRAPOLATION_CELLS

# One-sided 95% t-critical value for df = 9
T_CRIT_95 = float(st.t.ppf(0.95, df=9))  # ~ 1.833113


def evaluate_model_on_split(
    model: torch.nn.Module,
    loader: DataLoader,
    a: float,
    b: float,
    device: str = "cpu",
) -> tuple[float, dict[str, float], dict[str, float], np.ndarray]:
    """Evaluate a single model on a dataset with affine transformation (a, b).

    Returns:
    - macro_f1
    - per_class_f1
    - milestone_maes (sos, pos, eos)
    - logits (N, T, 4)
    """
    model.eval()
    all_logits = []
    all_preds = []
    all_trues = []
    all_masks = []
    all_doys = []
    all_ndvis = []

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device).clone()
            mask = batch["mask"].to(device)

            if a != 1.0 or b != 0.0:
                ndvi = x[:, :, 0]
                ndvi_trans = a * ndvi + b
                x[:, :, 0] = torch.where(mask, ndvi_trans, ndvi)

            padding_mask = ~mask if not bool(mask.all()) else None
            logits = model(x, padding_mask=padding_mask)

            all_logits.append(logits.cpu())
            all_preds.append(logits.argmax(-1).cpu())
            all_trues.append(batch["y"].cpu())
            all_masks.append(mask.cpu())
            all_doys.append(batch["doy"].cpu())
            all_ndvis.append(batch["ndvi"].cpu())

    logits_arr = torch.cat(all_logits, dim=0).numpy()
    preds_arr = torch.cat(all_preds, dim=0).numpy()
    trues_arr = torch.cat(all_trues, dim=0).numpy()
    masks_arr = torch.cat(all_masks, dim=0).numpy()
    doys_arr = torch.cat(all_doys, dim=0).numpy()
    ndvis_arr = torch.cat(all_ndvis, dim=0).numpy()

    macro_f1 = compute_pooled_macro_f1(trues_arr, preds_arr, masks_arr)
    per_class = compute_per_class_f1(trues_arr, preds_arr, masks_arr)
    milestones = compute_penalized_milestone_mae(trues_arr, preds_arr, doys_arr, ndvis_arr, masks_arr)

    return macro_f1, per_class, milestones, logits_arr


def run_full_affine_grid_eval(val_pack_path: Path) -> pd.DataFrame:
    """Evaluate all 20 models across all 19 cells (15 standard + 4 extrapolation)."""
    val_ds = PackedNPZDataset(val_pack_path)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    rows = []
    print("\n--- Running Affine Grid Evaluation on Validation Split ---")

    for arm in ARMS:
        for seed in SEEDS:
            ckpt_path = MODELS_DIR / f"ext_AU1_{arm}_{seed}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

            model = build_au1_model(seed)
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
            model.eval()

            # First compute clean (1.00, 0.00)
            clean_f1, clean_per_class, clean_miles, _ = evaluate_model_on_split(
                model, val_loader, a=1.00, b=0.00
            )

            for a, b in ALL_EVAL_CELLS:
                is_extrap = bool((a, b) in EXTRAPOLATION_CELLS)
                if a == 1.00 and b == 0.00:
                    f1 = clean_f1
                    miles = clean_miles
                else:
                    f1, _, miles, _ = evaluate_model_on_split(model, val_loader, a=a, b=b)

                drop = clean_f1 - f1

                rows.append({
                    "arm": arm,
                    "seed": seed,
                    "a": a,
                    "b": b,
                    "is_extrapolation": is_extrap,
                    "val_macro_f1": f1,
                    "drop": drop,
                    "sos_pen_mae": miles["sos_pen_mae"],
                    "pos_pen_mae": miles["pos_pen_mae"],
                    "eos_pen_mae": miles["eos_pen_mae"],
                })

            print(f"[{arm.upper()}/seed={seed}] Grid evaluated. Clean F1: {clean_f1:.4f}")

    df_grid = pd.DataFrame(rows)
    df_grid.to_csv(TABLES_DIR / "ext_AU1_affine_grid.csv", index=False)
    print(f"Saved: {TABLES_DIR / 'ext_AU1_affine_grid.csv'} ({len(df_grid)} rows)")
    return df_grid


def compute_endpoints(df_grid: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute P1 (15 constraints), P1c, P2, and Intersection-Union Success claim."""
    print("\n--- Computing Endpoints P1, P1c, P2 ---")

    # Filter standard grid (non-extrapolation)
    df_std = df_grid[~df_grid["is_extrapolation"]].copy()

    # Pivot drops: index=(arm, seed), columns=(a, b)
    df_drops = df_std.pivot(index=["arm", "seed"], columns=["a", "b"], values="drop")

    endpoint_rows = []
    p1_cell_passes = []

    # 1. P1: Robustness on 14 non-identity cells (mean_s D_AUG,s,j upper bound < 0.010)
    for a, b in NON_IDENTITY_CELLS:
        drops_aug = df_drops.loc["aug"][(a, b)].values
        mean_d = float(np.mean(drops_aug))
        sd_d = float(np.std(drops_aug, ddof=1))
        se_d = sd_d / np.sqrt(10)
        ub_95 = mean_d + T_CRIT_95 * se_d
        passed = bool(ub_95 < 0.010)
        p1_cell_passes.append(passed)

        endpoint_rows.append({
            "endpoint": "P1",
            "cell_or_contrast": f"cell_({a:.2f},{b:+.2f})",
            "point_estimate": mean_d,
            "std_error": se_d,
            "sd": sd_d,
            "t_bound_95": ub_95,
            "bound_type": "upper",
            "threshold": 0.010,
            "pass_fail": "PASS" if passed else "FAIL",
        })

    # Mild drop: mean over 4 mild cells for each seed
    mild_drops_aug = np.mean([df_drops.loc["aug"][c].values for c in MILD_CELLS], axis=0)
    mean_mild = float(np.mean(mild_drops_aug))
    sd_mild = float(np.std(mild_drops_aug, ddof=1))
    se_mild = sd_mild / np.sqrt(10)
    ub_mild_95 = mean_mild + T_CRIT_95 * se_mild
    passed_mild = bool(ub_mild_95 < 0.005)

    endpoint_rows.append({
        "endpoint": "P1",
        "cell_or_contrast": "mild_drop_4cells",
        "point_estimate": mean_mild,
        "std_error": se_mild,
        "sd": sd_mild,
        "t_bound_95": ub_mild_95,
        "bound_type": "upper",
        "threshold": 0.005,
        "pass_fail": "PASS" if passed_mild else "FAIL",
    })

    p1_all_passed = bool(all(p1_cell_passes) and passed_mild)
    p1_point_tol_passed = bool(
        all(r["point_estimate"] < r["threshold"] for r in endpoint_rows if r["endpoint"] == "P1")
    )

    endpoint_rows.append({
        "endpoint": "P1_overall",
        "cell_or_contrast": "14_cells_plus_mild",
        "point_estimate": float(np.max([r["point_estimate"] for r in endpoint_rows if r["endpoint"] == "P1" and r["cell_or_contrast"] != "mild_drop_4cells"])),
        "std_error": np.nan,
        "sd": np.nan,
        "t_bound_95": float(np.max([r["t_bound_95"] for r in endpoint_rows if r["endpoint"] == "P1" and r["cell_or_contrast"] != "mild_drop_4cells"])),
        "bound_type": "upper",
        "threshold": 0.010,
        "pass_fail": "PASS" if p1_all_passed else "FAIL",
    })

    # 2. P1c: Comparative Robustness (1-sided 95% lower bound of G_s > 0)
    # G_s = mean_j (D_CTRL,s,j - D_AUG,s,j)
    g_s_list = []
    for seed in SEEDS:
        d_ctrl = np.array([df_drops.loc[("ctrl", seed)][c] for c in NON_IDENTITY_CELLS])
        d_aug = np.array([df_drops.loc[("aug", seed)][c] for c in NON_IDENTITY_CELLS])
        g_s = float(np.mean(d_ctrl - d_aug))
        g_s_list.append(g_s)

    g_s_arr = np.array(g_s_list)
    mean_g = float(np.mean(g_s_arr))
    sd_g = float(np.std(g_s_arr, ddof=1))
    se_g = sd_g / np.sqrt(10)
    lb_g_95 = mean_g - T_CRIT_95 * se_g
    passed_p1c = bool(lb_g_95 > 0.0)

    endpoint_rows.append({
        "endpoint": "P1c",
        "cell_or_contrast": "G_s_mean_drop_diff",
        "point_estimate": mean_g,
        "std_error": se_g,
        "sd": sd_g,
        "t_bound_95": lb_g_95,
        "bound_type": "lower",
        "threshold": 0.0,
        "pass_fail": "PASS" if passed_p1c else "FAIL",
    })

    # 3. P2: Non-inferiority on clean validation macro-F1 (1-sided 95% lower bound > -0.005)
    # d_s = F_AUG,s,0 - F_CTRL,s,0
    clean_aug = [float(df_std[(df_std["arm"] == "aug") & (df_std["seed"] == s) & (df_std["a"] == 1.0) & (df_std["b"] == 0.0)]["val_macro_f1"].iloc[0]) for s in SEEDS]
    clean_ctrl = [float(df_std[(df_std["arm"] == "ctrl") & (df_std["seed"] == s) & (df_std["a"] == 1.0) & (df_std["b"] == 0.0)]["val_macro_f1"].iloc[0]) for s in SEEDS]

    d_s_arr = np.array(clean_aug) - np.array(clean_ctrl)
    mean_d_s = float(np.mean(d_s_arr))
    sd_d_s = float(np.std(d_s_arr, ddof=1))
    se_d_s = sd_d_s / np.sqrt(10)
    lb_p2_95 = mean_d_s - T_CRIT_95 * se_d_s
    passed_p2 = bool(lb_p2_95 > -0.005)

    endpoint_rows.append({
        "endpoint": "P2",
        "cell_or_contrast": "clean_f1_diff_d_s",
        "point_estimate": mean_d_s,
        "std_error": se_d_s,
        "sd": sd_d_s,
        "t_bound_95": lb_p2_95,
        "bound_type": "lower",
        "threshold": -0.005,
        "pass_fail": "PASS" if passed_p2 else "FAIL",
    })

    # Primary Success Claim: Intersection-Union of 17 tests (P1: 15, P1c: 1, P2: 1)
    primary_success = bool(p1_all_passed and passed_p1c and passed_p2)

    endpoint_rows.append({
        "endpoint": "SUCCESS",
        "cell_or_contrast": "intersection_union_17_tests",
        "point_estimate": np.nan,
        "std_error": np.nan,
        "sd": np.nan,
        "t_bound_95": np.nan,
        "bound_type": "intersection_union",
        "threshold": np.nan,
        "pass_fail": "PASS" if primary_success else "FAIL",
    })

    df_endpoints = pd.DataFrame(endpoint_rows)
    df_endpoints.to_csv(TABLES_DIR / "ext_AU1_endpoints.csv", index=False)
    print(f"Saved: {TABLES_DIR / 'ext_AU1_endpoints.csv'} ({len(df_endpoints)} rows)")

    # Descriptive statistics
    max_drop = float(np.max([np.mean(df_drops.loc["aug"][c].values) for c in NON_IDENTITY_CELLS]))
    mild_drop = mean_mild

    summary_dict = {
        "maxDrop": max_drop,
        "mildDrop": mild_drop,
        "P1_passed": p1_all_passed,
        "P1_point_tol_passed": p1_point_tol_passed,
        "P1c_passed": passed_p1c,
        "P1c_mean_G": mean_g,
        "P1c_lb95": lb_g_95,
        "P2_passed": passed_p2,
        "P2_mean_d_s": mean_d_s,
        "P2_lb95": lb_p2_95,
        "primary_success": primary_success,
        "clean_ctrl_mean": float(np.mean(clean_ctrl)),
        "clean_ctrl_sd": float(np.std(clean_ctrl, ddof=1)),
        "clean_aug_mean": float(np.mean(clean_aug)),
        "clean_aug_sd": float(np.std(clean_aug, ddof=1)),
    }

    print("\nEndpoint Summary:")
    print(f"  P1 (Robustness): {'PASS' if p1_all_passed else 'FAIL'} (maxDrop={max_drop:.4f}, mildDrop={mild_drop:.4f})")
    print(f"  P1c (Comparative): {'PASS' if passed_p1c else 'FAIL'} (mean G={mean_g:.4f}, 95% LB={lb_g_95:.4f})")
    print(f"  P2 (Non-inferiority): {'PASS' if passed_p2 else 'FAIL'} (mean d={mean_d_s:.4f}, 95% LB={lb_p2_95:.4f})")
    print(f"  Primary Conjunctive Claim: {'PASS' if primary_success else 'UNRESOLVED/NEGATIVE'}")

    return df_endpoints, summary_dict


def run_ensemble_and_bootstrap(
    val_pack_path: Path,
    n_bootstrap: int = 10000,
    seed: int = 0,
) -> pd.DataFrame:
    """Evaluate 10-seed logit ensembles with parcel bootstrap on validation."""
    print(f"\n--- Running 10-Seed Logit Ensemble & Parcel Bootstrap (B={n_bootstrap}) ---")
    val_data = np.load(val_pack_path)
    y_true = val_data["y"]
    mask = val_data["mask"].astype(bool)
    n_parcels = len(y_true)
    assert n_parcels == 399

    # Load saved logits from validation predictions
    ctrl_logits_list = []
    aug_logits_list = []

    for s in SEEDS:
        p_ctrl = PREDS_DIR / f"ext_AU1_ctrl_{s}.npz"
        p_aug = PREDS_DIR / f"ext_AU1_aug_{s}.npz"
        ctrl_logits_list.append(np.load(p_ctrl)["logits"])
        aug_logits_list.append(np.load(p_aug)["logits"])

    # Shape: (10, N, T, 4)
    ctrl_logits_all = np.stack(ctrl_logits_list, axis=0)
    aug_logits_all = np.stack(aug_logits_list, axis=0)

    # 10-seed average logits: (N, T, 4)
    ens_ctrl_logits = np.mean(ctrl_logits_all, axis=0)
    ens_aug_logits = np.mean(aug_logits_all, axis=0)

    ens_ctrl_preds = ens_ctrl_logits.argmax(axis=-1)
    ens_aug_preds = ens_aug_logits.argmax(axis=-1)

    f1_ctrl_ens = compute_pooled_macro_f1(y_true[mask], ens_ctrl_preds[mask])
    f1_aug_ens = compute_pooled_macro_f1(y_true[mask], ens_aug_preds[mask])
    diff_ens = f1_aug_ens - f1_ctrl_ens

    # Single-seed means
    ctrl_singles = [compute_pooled_macro_f1(y_true[mask], ctrl_logits_all[i].argmax(-1)[mask]) for i in range(10)]
    aug_singles = [compute_pooled_macro_f1(y_true[mask], aug_logits_all[i].argmax(-1)[mask]) for i in range(10)]
    mean_ctrl_single = float(np.mean(ctrl_singles))
    mean_aug_single = float(np.mean(aug_singles))

    # Parcel Bootstrap B = 10,000, rng 0
    rng = np.random.default_rng(seed)
    diff_boot = np.empty(n_bootstrap, dtype=np.float64)
    ctrl_gain_boot = np.empty(n_bootstrap, dtype=np.float64)
    aug_gain_boot = np.empty(n_bootstrap, dtype=np.float64)

    t0_b = time.time()
    for b in range(n_bootstrap):
        idx = rng.choice(n_parcels, size=n_parcels, replace=True)
        yt_b = y_true[idx]
        m_b = mask[idx]

        f1_c = compute_pooled_macro_f1(yt_b[m_b], ens_ctrl_preds[idx][m_b])
        f1_a = compute_pooled_macro_f1(yt_b[m_b], ens_aug_preds[idx][m_b])
        diff_boot[b] = f1_a - f1_c

        c_sing = np.mean([compute_pooled_macro_f1(yt_b[m_b], ctrl_logits_all[i][idx].argmax(-1)[m_b]) for i in range(10)])
        a_sing = np.mean([compute_pooled_macro_f1(yt_b[m_b], aug_logits_all[i][idx].argmax(-1)[m_b]) for i in range(10)])
        ctrl_gain_boot[b] = f1_c - c_sing
        aug_gain_boot[b] = f1_a - a_sing

    print(f"Bootstrap finished in {time.time() - t0_b:.1f}s.")

    ci_diff_lo, ci_diff_hi = float(np.percentile(diff_boot, 2.5)), float(np.percentile(diff_boot, 97.5))
    ci_ctrl_gain_lo, ci_ctrl_gain_hi = float(np.percentile(ctrl_gain_boot, 2.5)), float(np.percentile(ctrl_gain_boot, 97.5))
    ci_aug_gain_lo, ci_aug_gain_hi = float(np.percentile(aug_gain_boot, 2.5)), float(np.percentile(aug_gain_boot, 97.5))

    ensemble_rows = [
        {
            "split": "val",
            "arm": "ctrl",
            "single_seed_mean_f1": mean_ctrl_single,
            "logit_ensemble_f1": f1_ctrl_ens,
            "ens_gain_vs_single": f1_ctrl_ens - mean_ctrl_single,
            "gain_ci_95_lo": ci_ctrl_gain_lo,
            "gain_ci_95_hi": ci_ctrl_gain_hi,
            "diff_vs_ctrl": 0.0,
            "diff_ci_95_lo": np.nan,
            "diff_ci_95_hi": np.nan,
        },
        {
            "split": "val",
            "arm": "aug",
            "single_seed_mean_f1": mean_aug_single,
            "logit_ensemble_f1": f1_aug_ens,
            "ens_gain_vs_single": f1_aug_ens - mean_aug_single,
            "gain_ci_95_lo": ci_aug_gain_lo,
            "gain_ci_95_hi": ci_aug_gain_hi,
            "diff_vs_ctrl": diff_ens,
            "diff_ci_95_lo": ci_diff_lo,
            "diff_ci_95_hi": ci_diff_hi,
        },
    ]

    df_ensemble = pd.DataFrame(ensemble_rows)
    df_ensemble.to_csv(TABLES_DIR / "ext_AU1_ensemble.csv", index=False)
    print(f"Saved: {TABLES_DIR / 'ext_AU1_ensemble.csv'}")
    return df_ensemble


def run_exploratory_test_eval(test_pack_path: Path) -> dict[str, Any]:
    """Perform one-time exploratory evaluation on sealed test pack.

    Labelled strictly exploratory. Runs only after validation verdicts are sealed.
    """
    print("\n--- Running Exploratory Test Set Evaluation ---")
    test_ds = PackedNPZDataset(test_pack_path)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    y_test = test_ds.y.numpy()
    mask_test = test_ds.mask.numpy().astype(bool)

    test_results: dict[str, Any] = {"clean_per_seed": {}, "ensemble": {}}

    ctrl_clean_f1s = []
    aug_clean_f1s = []
    ctrl_test_logits = []
    aug_test_logits = []

    for s in SEEDS:
        # Evaluate CTRL
        model_c = build_au1_model(s)
        model_c.load_state_dict(torch.load(MODELS_DIR / f"ext_AU1_ctrl_{s}.pt", map_location="cpu"))
        f1_c, _, _, log_c = evaluate_model_on_split(model_c, test_loader, a=1.00, b=0.00)
        ctrl_clean_f1s.append(f1_c)
        ctrl_test_logits.append(log_c)

        # Evaluate AUG
        model_a = build_au1_model(s)
        model_a.load_state_dict(torch.load(MODELS_DIR / f"ext_AU1_aug_{s}.pt", map_location="cpu"))
        f1_a, _, _, log_a = evaluate_model_on_split(model_a, test_loader, a=1.00, b=0.00)
        aug_clean_f1s.append(f1_a)
        aug_test_logits.append(log_a)

    test_results["clean_ctrl_mean"] = float(np.mean(ctrl_clean_f1s))
    test_results["clean_ctrl_sd"] = float(np.std(ctrl_clean_f1s, ddof=1))
    test_results["clean_aug_mean"] = float(np.mean(aug_clean_f1s))
    test_results["clean_aug_sd"] = float(np.std(aug_clean_f1s, ddof=1))

    # Test clean paired difference
    d_s_test = np.array(aug_clean_f1s) - np.array(ctrl_clean_f1s)
    test_results["paired_clean_diff_mean"] = float(np.mean(d_s_test))
    test_results["paired_clean_diff_sd"] = float(np.std(d_s_test, ddof=1))

    # Test ensembles
    ctrl_test_ens = np.mean(ctrl_test_logits, axis=0).argmax(axis=-1)
    aug_test_ens = np.mean(aug_test_logits, axis=0).argmax(axis=-1)

    f1_ctrl_ens_test = compute_pooled_macro_f1(y_test[mask_test], ctrl_test_ens[mask_test])
    f1_aug_ens_test = compute_pooled_macro_f1(y_test[mask_test], aug_test_ens[mask_test])

    test_results["test_ctrl_ens_f1"] = float(f1_ctrl_ens_test)
    test_results["test_aug_ens_f1"] = float(f1_aug_ens_test)
    test_results["test_ens_diff"] = float(f1_aug_ens_test - f1_ctrl_ens_test)

    # Evaluate test affine grid summary drops
    ctrl_test_drops = []
    aug_test_drops = []

    for a, b in NON_IDENTITY_CELLS:
        # Sample average drop over seeds
        d_c_cell = []
        d_a_cell = []
        for i, s in enumerate(SEEDS):
            # Evaluate seed on cell
            m_c = build_au1_model(s)
            m_c.load_state_dict(torch.load(MODELS_DIR / f"ext_AU1_ctrl_{s}.pt", map_location="cpu"))
            f1_c_cell, _, _, _ = evaluate_model_on_split(m_c, test_loader, a=a, b=b)
            d_c_cell.append(ctrl_clean_f1s[i] - f1_c_cell)

            m_a = build_au1_model(s)
            m_a.load_state_dict(torch.load(MODELS_DIR / f"ext_AU1_aug_{s}.pt", map_location="cpu"))
            f1_a_cell, _, _, _ = evaluate_model_on_split(m_a, test_loader, a=a, b=b)
            d_a_cell.append(aug_clean_f1s[i] - f1_a_cell)

        ctrl_test_drops.append(float(np.mean(d_c_cell)))
        aug_test_drops.append(float(np.mean(d_a_cell)))

    test_results["test_ctrl_maxDrop"] = float(np.max(ctrl_test_drops))
    test_results["test_aug_maxDrop"] = float(np.max(aug_test_drops))

    print(f"Test Clean F1: CTRL={test_results['clean_ctrl_mean']:.4f}, AUG={test_results['clean_aug_mean']:.4f}")
    print(f"Test Ensemble F1: CTRL={test_results['test_ctrl_ens_f1']:.4f}, AUG={test_results['test_aug_ens_f1']:.4f}")
    print(f"Test maxDrop: CTRL={test_results['test_ctrl_maxDrop']:.4f}, AUG={test_results['test_aug_maxDrop']:.4f}")

    return test_results


def build_runs_table() -> pd.DataFrame:
    """Aggregate per-run metrics from atomic receipts into ext_AU1_runs.csv."""
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            r_path = RECEIPTS_DIR / f"{arm}_{seed}.json"
            if not r_path.exists():
                raise FileNotFoundError(f"Receipt missing: {r_path}")
            with open(r_path, "r", encoding="utf-8") as f:
                r = json.load(f)

            rows.append({
                "arm": arm,
                "seed": seed,
                "best_epoch": r["best_epoch"],
                "final_val_macro_f1": r["final_val_macro_f1"],
                "f1_fallow": r["per_class_f1"]["FALLOW"],
                "f1_veg": r["per_class_f1"]["VEGETATIVE"],
                "f1_rep": r["per_class_f1"]["REPRODUCTIVE"],
                "f1_sen": r["per_class_f1"]["SENESCENCE"],
                "sos_pen_mae": r["milestones"]["sos_pen_mae"],
                "pos_pen_mae": r["milestones"]["pos_pen_mae"],
                "eos_pen_mae": r["milestones"]["eos_pen_mae"],
                "wall_seconds": r["wall_seconds"],
                "checkpoint_sha256": r["checkpoint_sha256"],
                "val_pred_sha256": r["val_pred_sha256"],
            })

    df_runs = pd.DataFrame(rows)
    df_runs.to_csv(TABLES_DIR / "ext_AU1_runs.csv", index=False)
    print(f"Saved: {TABLES_DIR / 'ext_AU1_runs.csv'} ({len(df_runs)} rows)")
    return df_runs


def generate_au1_report(
    diag_42: dict[str, Any],
    df_runs: pd.DataFrame,
    df_grid: pd.DataFrame,
    df_endpoints: pd.DataFrame,
    df_ensemble: pd.DataFrame,
    endpoint_summary: dict[str, Any],
    test_results: dict[str, Any],
) -> Path:
    """Render ops/AU1_report.md strictly from CSV tables and exact wording."""
    report_path = ROOT_DIR / "ops" / "AU1_report.md"

    p1_str = "PASS" if endpoint_summary["P1_passed"] else "FAIL"
    p1c_str = "PASS" if endpoint_summary["P1c_passed"] else "FAIL"
    p2_str = "PASS" if endpoint_summary["P2_passed"] else "FAIL"
    success_str = "PASS (SUCCESS)" if endpoint_summary["primary_success"] else "FAIL (UNRESOLVED)"

    md = []
    md.append("---")
    md.append("title: AU1 Report")
    md.append("type: note")
    md.append("permalink: timeseries-final-crop-phenology/ops/au1-report")
    md.append("---")
    md.append("")
    md.append("# AU1 Report — Label-Preserving Affine Augmentation (Aug-Affine)")
    md.append("")
    md.append(f"**Generated:** {time.strftime('%Y-%m-%dT%H:%M:%S%z')}  ")
    md.append(f"**Protocol:** `ops/prereg_AU1.md` (SHA256: `{(ROOT_DIR / 'ops' / 'prereg_AU1.sha').read_text().strip().split()[0]}`)  ")
    md.append("**Primary Claim Verdict:** " + success_str)
    md.append("")

    md.append("## 1. Reproduction Diagnostic (CTRL Seed 42)")
    md.append("Per `prereg_AU1.md` §2, the fresh CTRL seed-42 fit supplies the reproduction diagnostic against the historical H1b artifact (`ext_H2_ctrl_42.pt`):")
    md.append(f"- **Diagnostic Status:** `{diag_42['status']}`")
    md.append(f"- **Best Epoch:** Fresh = {diag_42['fresh_best_epoch']} vs Historical = {diag_42['hist_best_epoch']}")
    md.append(f"- **Validation Macro-F1:** Fresh = {diag_42['fresh_val_macro_f1']:.6f} vs Historical = {diag_42['hist_val_macro_f1']:.6f}")
    md.append(f"- **State Dict Max Absolute Tensor Diff:** `{diag_42['max_param_abs_diff']}`")
    md.append(f"- **Validation Prediction Mismatches:** `{diag_42['pred_mismatches']}` / 29,127 timesteps")
    md.append(f"- **Checkpoint SHA256 Match:** `{diag_42['checkpoint_sha_match']}`")
    md.append("")

    md.append("## 2. Primary Endpoints & Statistical Hypotheses")
    md.append("All primary endpoints evaluated on validation split across 10 complete seed pairs (seeds: 42, 123, 2024, 7, 314, 0, 1, 999, 555, 77).")
    md.append("")
    md.append("### Summary of Primary Endpoints")
    md.append("| Endpoint | Definition | Point Estimate | 95% t-Bound | Threshold | Verdict |")
    md.append("|:---|:---|:---:|:---:|:---:|:---:|")

    # P1 max cell
    p1_rows = df_endpoints[df_endpoints["endpoint"] == "P1"].copy()
    worst_p1_idx = p1_rows[p1_rows["cell_or_contrast"] != "mild_drop_4cells"]["t_bound_95"].idxmax()
    worst_p1 = p1_rows.loc[worst_p1_idx]
    mild_p1 = p1_rows[p1_rows["cell_or_contrast"] == "mild_drop_4cells"].iloc[0]
    p1c_row = df_endpoints[df_endpoints["endpoint"] == "P1c"].iloc[0]
    p2_row = df_endpoints[df_endpoints["endpoint"] == "P2"].iloc[0]

    md.append(f"| **P1: Robustness (Worst Cell)** | 14 non-identity cells (1-sided UB) | {worst_p1['point_estimate']:.4f} | {worst_p1['t_bound_95']:.4f} | < 0.010 | **{p1_str}** |")
    md.append(f"| **P1: Robustness (Mild Cells)** | 4 mild cells average (1-sided UB) | {mild_p1['point_estimate']:.4f} | {mild_p1['t_bound_95']:.4f} | < 0.005 | **{mild_p1['pass_fail']}** |")
    md.append(f"| **P1c: Comparative Robustness** | Mean paired drop difference G_s (1-sided LB) | {p1c_row['point_estimate']:.4f} | {p1c_row['t_bound_95']:.4f} | > 0.000 | **{p1c_str}** |")
    md.append(f"| **P2: Non-inferiority** | Clean F1 diff d_s = AUG - CTRL (1-sided LB) | {p2_row['point_estimate']:.4f} | {p2_row['t_bound_95']:.4f} | > -0.005 | **{p2_str}** |")
    md.append(f"| **Intersection-Union Claim** | All 17 component tests at alpha=0.05 | - | - | Conjunctive | **{success_str}** |")
    md.append("")

    if endpoint_summary["primary_success"]:
        md.append("> **Primary Verdict:** PASS. AUG satisfied all 14 individual cell tolerances, the mild tolerance, demonstrated comparative robustness superiority over CTRL (P1c), and established non-inferiority on clean validation Macro-F1 (P2).")
    elif endpoint_summary["P1_point_tol_passed"]:
        md.append("> **Primary Verdict:** AUG met the selected tolerances (point estimates), but inferential bounds did not achieve simultaneous coverage for the full conjunctive claim.")
    else:
        md.append("> **Primary Verdict:** UNRESOLVED. Candidate did not satisfy all registered criteria.")
    md.append("")

    md.append("### Full Table of P1 Robustness Grid Constraints (14 Cells + Mild)")
    md.append("| Cell (a, b) | Mean Drop (AUG) | SD | 95% t-UB | Threshold | Pass/Fail |")
    md.append("|:---|:---:|:---:|:---:|:---:|:---:|")
    for _, r in p1_rows.iterrows():
        md.append(f"| `{r['cell_or_contrast']}` | {r['point_estimate']:.4f} | {r['sd']:.4f} | {r['t_bound_95']:.4f} | {r['threshold']:.3f} | {r['pass_fail']} |")
    md.append("")

    md.append("## 3. Descriptive Statistics & Ablations")
    md.append(f"- **maxDrop (AUG):** `{endpoint_summary['maxDrop']:.4f}` (vs threshold 0.010)")
    md.append(f"- **mildDrop (AUG):** `{endpoint_summary['mildDrop']:.4f}` (vs threshold 0.005)")
    md.append(f"- **Clean Validation Macro-F1:** CTRL = `{endpoint_summary['clean_ctrl_mean']:.4f} ± {endpoint_summary['clean_ctrl_sd']:.4f}` vs AUG = `{endpoint_summary['clean_aug_mean']:.4f} ± {endpoint_summary['clean_aug_sd']:.4f}`")
    md.append(f"- **Clean Paired Difference (d_s):** `{endpoint_summary['P2_mean_d_s']:.4f}` (95% 1-sided LB: `{endpoint_summary['P2_lb95']:.4f}`)")
    md.append("")

    # Extrapolation cells summary
    df_extrap = df_grid[df_grid["is_extrapolation"]].copy()
    md.append("### Extrapolation Cells (Secondary Synthetic Stress Tests)")
    md.append("| Cell (a, b) | CTRL Mean Drop | AUG Mean Drop | Paired Drop Difference (CTRL - AUG) |")
    md.append("|:---|:---:|:---:|:---:|")
    for c in EXTRAPOLATION_CELLS:
        d_c = float(df_extrap[(df_extrap["arm"] == "ctrl") & (df_extrap["a"] == c[0]) & (df_extrap["b"] == c[1])]["drop"].mean())
        d_a = float(df_extrap[(df_extrap["arm"] == "aug") & (df_extrap["a"] == c[0]) & (df_extrap["b"] == c[1])]["drop"].mean())
        md.append(f"| `({c[0]:.2f}, {c[1]:+.2f})` | {d_c:.4f} | {d_a:.4f} | {d_c - d_a:+.4f} |")
    md.append("")

    md.append("## 4. 10-Seed Logit Ensemble Performance & Parcel Bootstrap")
    md.append("Evaluated on validation split with N=399 parcels and B=10,000 bootstrap resamples (seed 0):")
    md.append("| Arm | Single-Seed Mean F1 | 10-Seed Logit Ensemble F1 | Ensemble Gain | 95% Bootstrap CI (Gain) | Difference vs CTRL | 95% Bootstrap CI (Diff) |")
    md.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|")
    for _, r in df_ensemble.iterrows():
        diff_str = f"{r['diff_vs_ctrl']:+.4f}" if r["arm"] == "aug" else "0.0"
        diff_ci_str = f"[{r['diff_ci_95_lo']:+.4f}, {r['diff_ci_95_hi']:+.4f}]" if r["arm"] == "aug" else "-"
        md.append(f"| {r['arm'].upper()} | {r['single_seed_mean_f1']:.4f} | {r['logit_ensemble_f1']:.4f} | {r['ens_gain_vs_single']:+.4f} | [{r['gain_ci_95_lo']:+.4f}, {r['gain_ci_95_hi']:+.4f}] | {diff_str} | {diff_ci_str} |")
    md.append("")

    md.append("## 5. Exploratory Test Split Evaluation")
    md.append("Executed on sealed test pack (`data/external/h/ext_H_test_sealed.npz`) strictly AFTER validation checkpoints were sealed. Labelled exploratory:")
    md.append(f"- **Clean Test Macro-F1:** CTRL = `{test_results['clean_ctrl_mean']:.4f} ± {test_results['clean_ctrl_sd']:.4f}` vs AUG = `{test_results['clean_aug_mean']:.4f} ± {test_results['clean_aug_sd']:.4f}`")
    md.append(f"- **Test Paired Clean Difference:** `{test_results['paired_clean_diff_mean']:+.4f} ± {test_results['paired_clean_diff_sd']:.4f}`")
    md.append(f"- **Test 10-Seed Logit Ensemble F1:** CTRL = `{test_results['test_ctrl_ens_f1']:.4f}` vs AUG = `{test_results['test_aug_ens_f1']:.4f}` (Diff: `{test_results['test_ens_diff']:+.4f}`)")
    md.append(f"- **Test Affine maxDrop:** CTRL = `{test_results['test_ctrl_maxDrop']:.4f}` vs AUG = `{test_results['test_aug_maxDrop']:.4f}`")
    md.append("")

    md.append("## 6. Audit Trail & Manifest Summary")
    md.append(f"- **Runs Completed:** {len(df_runs)} / 20 planned runs (10 CTRL, 10 AUG)")
    md.append(f"- **Total Training Wall Time:** {df_runs['wall_seconds'].sum():.1f}s (~{df_runs['wall_seconds'].sum() / 3600.0:.2f} worker-hours)")
    md.append("- **Generated Artifacts:**")
    md.append("  - `results/tables/ext_AU1_runs.csv`")
    md.append("  - `results/tables/ext_AU1_affine_grid.csv`")
    md.append("  - `results/tables/ext_AU1_endpoints.csv`")
    md.append("  - `results/tables/ext_AU1_ensemble.csv`")
    md.append("  - `ops/AU1/manifest.json`")
    md.append("  - `ops/AU1_report.md`")
    md.append("")

    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Report written to: {report_path}")
    return report_path


if __name__ == "__main__":
    val_pack = EXTERNAL_H_DIR / "ext_H_val.npz"
    test_pack = EXTERNAL_H_DIR / "ext_H_test_sealed.npz"

    # Step 1: Runs table
    df_runs = build_runs_table()

    # Step 2: Affine grid evaluation on validation
    df_grid = run_full_affine_grid_eval(val_pack)

    # Step 3: Endpoints
    df_endpoints, summary_dict = compute_endpoints(df_grid)

    # Step 4: Ensembles & bootstrap
    df_ensemble = run_ensemble_and_bootstrap(val_pack, n_bootstrap=10000, seed=0)

    # Step 5: Exploratory test evaluation
    test_results = run_exploratory_test_eval(test_pack)

    # Step 6: Diagnostic for (ctrl, 42)
    from src.ext_au1_train import check_reproduction_diagnostic
    diag_42 = check_reproduction_diagnostic()

    # Step 7: Render report
    generate_au1_report(
        diag_42=diag_42,
        df_runs=df_runs,
        df_grid=df_grid,
        df_endpoints=df_endpoints,
        df_ensemble=df_ensemble,
        endpoint_summary=summary_dict,
        test_results=test_results,
    )
    print("\nAU1 Evaluation & Reporting Complete!")
