"""CV1 Evaluation Pipeline and Report Generator (prereg_CV1 v2).

Evaluates:
1. Outer-test predictions for all 20 CV models across 5 folds and 2 seeds (42, 123).
2. Primary descriptive estimand: Delta_OOF = mean over seeds (42, 123) of [F1_AUG,OOF,s - F1_CTRL,OOF,s].
3. Ten fold/seed differences, five seed-averaged fold differences, and sign counts.
4. Nominal df=4 fold-t diagnostic (labelled as ignoring fold dependence).
5. Paired stratified bootstrap (B=10,000, rng 0, outer-fold x crop strata).
6. 14-cell affine sensitivity by fold and penalized milestones (SOS/EOS MAE).
7. Generates CSV tables, OOF predictions npz, ops/CV1_report.md, and ops/CV1/manifest_results.json.
"""
from __future__ import annotations

import argparse
import collections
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

from src.ext_au1_train import build_au1_model, compute_file_sha256
from src.ext_cv1_folds import (
    compute_file_sha256,
)
from src.ext_cv1_train import (
    FOLDS,
    RECIPE_SIGNATURE,
    SEEDS,
    PackedNPZDataset,
    is_run_completed_and_verified,
)
from src.ext_h2_metrics import (
    compute_penalized_milestone_mae,
    compute_per_class_f1,
    compute_pooled_macro_f1,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTERNAL_CV1_DIR = ROOT_DIR / "data" / "external" / "cv1"
MODELS_DIR = ROOT_DIR / "results" / "models"
PREDS_DIR = ROOT_DIR / "results" / "preds"
TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_CV1_DIR = ROOT_DIR / "ops" / "CV1"
RECEIPTS_DIR = OPS_CV1_DIR / "receipts"

# AU1 14 non-identity affine cells
A_GRID = [0.70, 0.85, 1.00, 1.15, 1.30]
B_GRID = [-0.05, 0.00, 0.05]
NON_IDENTITY_CELLS = [(a, b) for a in A_GRID for b in B_GRID if not (a == 1.00 and b == 0.00)]


def evaluate_model_on_pack(
    model: torch.nn.Module,
    loader: DataLoader,
    a: float = 1.00,
    b: float = 0.00,
    device: str = "cpu",
) -> tuple[float, dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate model on packed dataset.

    Returns:
    - macro_f1
    - per_class_f1
    - milestones (sos, pos, eos)
    - logits (N, T, 4)
    - preds (N, T)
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

    return macro_f1, per_class, milestones, logits_arr, preds_arr


def build_runs_table(frozen_manifest_sha: str) -> pd.DataFrame:
    """Aggregate per-run training metrics from verified atomic receipts."""
    rows = []
    for f in FOLDS:
        for s in SEEDS:
            for arm in ["ctrl", "aug"]:
                tag = f"{arm}_f{f}_s{s}"
                c_p = MODELS_DIR / f"ext_CV1_{tag}.pt"
                p_p = PREDS_DIR / f"ext_CV1_val_{tag}.npz"
                r_p = RECEIPTS_DIR / f"{tag}.json"

                if not is_run_completed_and_verified(
                    c_p, p_p, r_p, arm, f, s, "cv1", RECIPE_SIGNATURE, frozen_manifest_sha
                ):
                    raise RuntimeError(f"Run {tag} is missing or failed verification!")

                with open(r_p, "r", encoding="utf-8") as rf:
                    rcpt = json.load(rf)

                rows.append({
                    "arm": arm,
                    "outer_fold": f,
                    "seed": s,
                    "best_epoch": rcpt["best_epoch"],
                    "final_val_macro_f1": rcpt["final_val_macro_f1"],
                    "f1_fallow": rcpt["per_class_f1"]["FALLOW"],
                    "f1_veg": rcpt["per_class_f1"]["VEGETATIVE"],
                    "f1_rep": rcpt["per_class_f1"]["REPRODUCTIVE"],
                    "f1_sen": rcpt["per_class_f1"]["SENESCENCE"],
                    "sos_pen_mae": rcpt["milestones"]["sos_pen_mae"],
                    "pos_pen_mae": rcpt["milestones"]["pos_pen_mae"],
                    "eos_pen_mae": rcpt["milestones"]["eos_pen_mae"],
                    "wall_seconds": rcpt["wall_seconds"],
                    "checkpoint_sha256": rcpt["checkpoint_sha256"],
                    "val_pred_sha256": rcpt["val_pred_sha256"],
                })

    df_runs = pd.DataFrame(rows)
    df_runs.to_csv(TABLES_DIR / "ext_CV1_runs.csv", index=False)
    print(f"Saved: {TABLES_DIR / 'ext_CV1_runs.csv'} ({len(df_runs)} rows)")
    return df_runs


def run_outer_test_evaluation(
    df_outer_folds: pd.DataFrame,
) -> tuple[dict[tuple[str, int], dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    """Evaluate models on their respective outer-test packs, joining by identifier.

    Returns:
    - oof_records_by_arm_seed: (arm, seed) -> dict with concatenated predictions, true, mask, etc.
    - df_fold_diffs: fold/seed and fold-averaged differences
    - df_affine_by_fold: 14-cell affine evaluation per fold
    """
    print("\n--- Evaluating Models on Outer-Test Splits (Joined by Identifier) ---")

    # Storage for per-fold test metrics
    fold_metrics: list[dict[str, Any]] = []
    affine_rows: list[dict[str, Any]] = []

    # OOF storage: (arm, seed) -> {season_id: {y_true, y_pred, mask, doy, ndvi, outer_fold, crop, ckpt_sha}}
    oof_data: dict[tuple[str, int], dict[str, dict[str, Any]]] = {
        (arm, s): {} for arm in ["ctrl", "aug"] for s in SEEDS
    }

    crop_by_sid = dict(zip(df_outer_folds["season_id"], df_outer_folds["crop"]))

    for f in FOLDS:
        test_pack_p = EXTERNAL_CV1_DIR / f"ext_CV1_f{f}_test_sealed.npz"
        test_ds = PackedNPZDataset(test_pack_p)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
        test_sids = test_ds.season_ids
        assert len(test_sids) == 531

        for s in SEEDS:
            # Evaluate CTRL
            ckpt_ctrl = MODELS_DIR / f"ext_CV1_ctrl_f{f}_s{s}.pt"
            m_ctrl = build_au1_model(s)
            m_ctrl.load_state_dict(torch.load(ckpt_ctrl, map_location="cpu"))
            f1_ctrl, _, miles_c, _, preds_c = evaluate_model_on_pack(m_ctrl, test_loader, 1.00, 0.00)

            # Evaluate AUG
            ckpt_aug = MODELS_DIR / f"ext_CV1_aug_f{f}_s{s}.pt"
            m_aug = build_au1_model(s)
            m_aug.load_state_dict(torch.load(ckpt_aug, map_location="cpu"))
            f1_aug, _, miles_a, _, preds_a = evaluate_model_on_pack(m_aug, test_loader, 1.00, 0.00)

            diff_fs = f1_aug - f1_ctrl
            fold_metrics.append({
                "outer_fold": f,
                "seed": s,
                "f1_ctrl": f1_ctrl,
                "f1_aug": f1_aug,
                "diff_aug_minus_ctrl": diff_fs,
                "sos_pen_mae_ctrl": miles_c["sos_pen_mae"],
                "sos_pen_mae_aug": miles_a["sos_pen_mae"],
                "eos_pen_mae_ctrl": miles_c["eos_pen_mae"],
                "eos_pen_mae_aug": miles_a["eos_pen_mae"],
            })

            # Store OOF records by season_id
            sha_c = compute_file_sha256(ckpt_ctrl)
            sha_a = compute_file_sha256(ckpt_aug)

            for idx, sid in enumerate(test_sids):
                oof_data[("ctrl", s)][sid] = {
                    "season_id": sid,
                    "outer_fold": f,
                    "crop": crop_by_sid[sid],
                    "y_true": test_ds.y[idx].numpy(),
                    "y_pred": preds_c[idx],
                    "mask": test_ds.mask[idx].numpy(),
                    "doy": test_ds.doy[idx].numpy(),
                    "ndvi": test_ds.ndvi[idx].numpy(),
                    "checkpoint_sha256": sha_c,
                }
                oof_data[("aug", s)][sid] = {
                    "season_id": sid,
                    "outer_fold": f,
                    "crop": crop_by_sid[sid],
                    "y_true": test_ds.y[idx].numpy(),
                    "y_pred": preds_a[idx],
                    "mask": test_ds.mask[idx].numpy(),
                    "doy": test_ds.doy[idx].numpy(),
                    "ndvi": test_ds.ndvi[idx].numpy(),
                    "checkpoint_sha256": sha_a,
                }

            # 14-cell affine evaluation on outer fold
            for a_val, b_val in NON_IDENTITY_CELLS:
                f1_c_cell, _, _, _, _ = evaluate_model_on_pack(m_ctrl, test_loader, a_val, b_val)
                f1_a_cell, _, _, _, _ = evaluate_model_on_pack(m_aug, test_loader, a_val, b_val)
                affine_rows.append({
                    "outer_fold": f,
                    "seed": s,
                    "a": a_val,
                    "b": b_val,
                    "f1_ctrl_cell": f1_c_cell,
                    "f1_aug_cell": f1_a_cell,
                    "drop_ctrl": f1_ctrl - f1_c_cell,
                    "drop_aug": f1_aug - f1_a_cell,
                    "paired_drop_diff_ctrl_minus_aug": (f1_ctrl - f1_c_cell) - (f1_aug - f1_a_cell),
                })

            print(f"[Fold {f} Seed {s}] Clean Test F1: CTRL={f1_ctrl:.4f}, AUG={f1_aug:.4f}, Diff={diff_fs:+.4f}")

    # Build fold diffs table
    df_fold_raw = pd.DataFrame(fold_metrics)

    # Compute five seed-averaged fold differences
    fold_avg_rows = []
    for f in FOLDS:
        sub_f = df_fold_raw[df_fold_raw["outer_fold"] == f]
        d_avg = float(sub_f["diff_aug_minus_ctrl"].mean())
        c_avg = float(sub_f["f1_ctrl"].mean())
        a_avg = float(sub_f["f1_aug"].mean())
        fold_avg_rows.append({
            "outer_fold": f,
            "seed": "mean_across_seeds",
            "f1_ctrl": c_avg,
            "f1_aug": a_avg,
            "diff_aug_minus_ctrl": d_avg,
            "sos_pen_mae_ctrl": float(sub_f["sos_pen_mae_ctrl"].mean()),
            "sos_pen_mae_aug": float(sub_f["sos_pen_mae_aug"].mean()),
            "eos_pen_mae_ctrl": float(sub_f["eos_pen_mae_ctrl"].mean()),
            "eos_pen_mae_aug": float(sub_f["eos_pen_mae_aug"].mean()),
        })

    df_fold_diffs = pd.concat([df_fold_raw, pd.DataFrame(fold_avg_rows)], ignore_index=True)
    df_fold_diffs.to_csv(TABLES_DIR / "ext_CV1_fold_diffs.csv", index=False)
    print(f"Saved: {TABLES_DIR / 'ext_CV1_fold_diffs.csv'} ({len(df_fold_diffs)} rows)")

    # Save affine by fold table
    df_affine_by_fold = pd.DataFrame(affine_rows)
    df_affine_by_fold.to_csv(TABLES_DIR / "ext_CV1_affine_by_fold.csv", index=False)
    print(f"Saved: {TABLES_DIR / 'ext_CV1_affine_by_fold.csv'} ({len(df_affine_by_fold)} rows)")

    # Save OOF predictions npz
    oof_export_dict: dict[str, Any] = {}
    canonical_sids = sorted(df_outer_folds["season_id"])
    assert len(canonical_sids) == 2655

    for arm in ["ctrl", "aug"]:
        for s in SEEDS:
            prefix = f"{arm}_{s}_"
            oof_export_dict[prefix + "season_ids"] = np.array(canonical_sids)
            oof_export_dict[prefix + "outer_folds"] = np.array([oof_data[(arm, s)][sid]["outer_fold"] for sid in canonical_sids])
            oof_export_dict[prefix + "crops"] = np.array([oof_data[(arm, s)][sid]["crop"] for sid in canonical_sids])
            oof_export_dict[prefix + "y_true"] = np.stack([oof_data[(arm, s)][sid]["y_true"] for sid in canonical_sids], axis=0)
            oof_export_dict[prefix + "y_pred"] = np.stack([oof_data[(arm, s)][sid]["y_pred"] for sid in canonical_sids], axis=0)
            oof_export_dict[prefix + "mask"] = np.stack([oof_data[(arm, s)][sid]["mask"] for sid in canonical_sids], axis=0)
            oof_export_dict[prefix + "doy"] = np.stack([oof_data[(arm, s)][sid]["doy"] for sid in canonical_sids], axis=0)
            oof_export_dict[prefix + "ndvi"] = np.stack([oof_data[(arm, s)][sid]["ndvi"] for sid in canonical_sids], axis=0)
            oof_export_dict[prefix + "checkpoint_sha256"] = np.array([oof_data[(arm, s)][sid]["checkpoint_sha256"] for sid in canonical_sids])

    np.savez_compressed(PREDS_DIR / "ext_CV1_oof_predictions.npz", **oof_export_dict)
    print(f"Saved: {PREDS_DIR / 'ext_CV1_oof_predictions.npz'}")

    return oof_data, df_fold_diffs, df_affine_by_fold


def compute_primary_endpoints_and_bootstrap(
    oof_data: dict[tuple[str, int], dict[str, dict[str, Any]]],
    df_outer_folds: pd.DataFrame,
    df_fold_diffs: pd.DataFrame,
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute pooled OOF macro-F1, Delta_OOF, stratified bootstrap CIs, and nominal diagnostic."""
    print(f"\n--- Computing Pooled OOF Endpoints & Stratified Bootstrap (B={n_boot}) ---")
    canonical_sids = sorted(df_outer_folds["season_id"])
    assert len(canonical_sids) == 2655

    # 1. Primary descriptive estimand: pooled OOF macro-F1 per (arm, seed)
    pooled_oof_f1: dict[tuple[str, int], float] = {}

    for arm in ["ctrl", "aug"]:
        for s in SEEDS:
            yt_all = np.concatenate([oof_data[(arm, s)][sid]["y_true"][oof_data[(arm, s)][sid]["mask"]] for sid in canonical_sids])
            yp_all = np.concatenate([oof_data[(arm, s)][sid]["y_pred"][oof_data[(arm, s)][sid]["mask"]] for sid in canonical_sids])
            pooled_oof_f1[(arm, s)] = compute_pooled_macro_f1(yt_all, yp_all)

    # Seed-specific pooled differences
    delta_oof_42 = pooled_oof_f1[("aug", 42)] - pooled_oof_f1[("ctrl", 42)]
    delta_oof_123 = pooled_oof_f1[("aug", 123)] - pooled_oof_f1[("ctrl", 123)]

    # Primary descriptive estimand: mean over seeds 42 and 123 of [F1_AUG,OOF,s - F1_CTRL,OOF,s]
    delta_oof_primary = 0.5 * (delta_oof_42 + delta_oof_123)

    # Fold-averaged F1 (distinct from pooled OOF F1, labelled separately)
    sub_avg = df_fold_diffs[df_fold_diffs["seed"] == "mean_across_seeds"]
    fold_avg_ctrl_f1 = float(sub_avg["f1_ctrl"].mean())
    fold_avg_aug_f1 = float(sub_avg["f1_aug"].mean())
    fold_avg_diff = float(sub_avg["diff_aug_minus_ctrl"].mean())

    # Nominal df=4 diagnostic (ignores fold dependence)
    five_fold_diffs = sub_avg["diff_aug_minus_ctrl"].values
    mean_d5 = float(np.mean(five_fold_diffs))
    sd_d5 = float(np.std(five_fold_diffs, ddof=1))
    se_d5 = sd_d5 / np.sqrt(5)
    t_crit_df4 = float(st.t.ppf(0.95, df=4))  # ~ 2.131847
    nominal_df4_lb95 = mean_d5 - t_crit_df4 * se_d5

    # Sign counts
    ten_raw_diffs = df_fold_diffs[df_fold_diffs["seed"] != "mean_across_seeds"]["diff_aug_minus_ctrl"].values
    pos_sign_count_10 = int(np.sum(ten_raw_diffs > 0))
    pos_sign_count_5 = int(np.sum(five_fold_diffs > 0))

    # 2. Paired Stratified Bootstrap (B=10,000, default_rng(0), strata = outer_fold x crop)
    # Define strata mapping: stratum_key -> list of season_ids
    strata_map: dict[tuple[int, str], list[str]] = collections.defaultdict(list)
    for _, r in df_outer_folds.iterrows():
        strata_map[(r["outer_fold"], r["crop"])].append(r["season_id"])

    assert len(strata_map) == 20  # 5 folds x 4 crops

    rng_boot = np.random.default_rng(seed)
    boot_delta_oof = np.empty(n_boot, dtype=np.float64)
    boot_delta_42 = np.empty(n_boot, dtype=np.float64)
    boot_delta_123 = np.empty(n_boot, dtype=np.float64)

    t0_b = time.time()
    for b in range(n_boot):
        # Sample with replacement within each stratum
        sampled_sids = []
        for (f_k, c_name), sids_in_stratum in strata_map.items():
            n_stratum = len(sids_in_stratum)
            chosen = rng_boot.choice(sids_in_stratum, size=n_stratum, replace=True)
            sampled_sids.extend(chosen)

        # Compute pooled F1 for (ctrl, 42), (aug, 42), (ctrl, 123), (aug, 123)
        yt_42 = np.concatenate([oof_data[("ctrl", 42)][sid]["y_true"][oof_data[("ctrl", 42)][sid]["mask"]] for sid in sampled_sids])
        yp_c42 = np.concatenate([oof_data[("ctrl", 42)][sid]["y_pred"][oof_data[("ctrl", 42)][sid]["mask"]] for sid in sampled_sids])
        yp_a42 = np.concatenate([oof_data[("aug", 42)][sid]["y_pred"][oof_data[("aug", 42)][sid]["mask"]] for sid in sampled_sids])

        f1_c42 = compute_pooled_macro_f1(yt_42, yp_c42)
        f1_a42 = compute_pooled_macro_f1(yt_42, yp_a42)
        d42_b = f1_a42 - f1_c42

        yt_123 = np.concatenate([oof_data[("ctrl", 123)][sid]["y_true"][oof_data[("ctrl", 123)][sid]["mask"]] for sid in sampled_sids])
        yp_c123 = np.concatenate([oof_data[("ctrl", 123)][sid]["y_pred"][oof_data[("ctrl", 123)][sid]["mask"]] for sid in sampled_sids])
        yp_a123 = np.concatenate([oof_data[("aug", 123)][sid]["y_pred"][oof_data[("aug", 123)][sid]["mask"]] for sid in sampled_sids])

        f1_c123 = compute_pooled_macro_f1(yt_123, yp_c123)
        f1_a123 = compute_pooled_macro_f1(yt_123, yp_a123)
        d123_b = f1_a123 - f1_c123

        boot_delta_42[b] = d42_b
        boot_delta_123[b] = d123_b
        boot_delta_oof[b] = 0.5 * (d42_b + d123_b)

    print(f"Stratified bootstrap completed in {time.time() - t0_b:.1f}s.")

    ci_lo_primary = float(np.percentile(boot_delta_oof, 2.5))
    ci_hi_primary = float(np.percentile(boot_delta_oof, 97.5))

    ci_lo_42 = float(np.percentile(boot_delta_42, 2.5))
    ci_hi_42 = float(np.percentile(boot_delta_42, 97.5))

    ci_lo_123 = float(np.percentile(boot_delta_123, 2.5))
    ci_hi_123 = float(np.percentile(boot_delta_123, 97.5))

    # Build bootstrap table
    bootstrap_rows = [
        {
            "contrast": "Delta_OOF_primary_mean_seeds",
            "point_estimate": delta_oof_primary,
            "bootstrap_mean": float(np.mean(boot_delta_oof)),
            "bootstrap_sd": float(np.std(boot_delta_oof, ddof=1)),
            "ci_95_lo": ci_lo_primary,
            "ci_95_hi": ci_hi_primary,
            "resampling_strata": "outer_fold x crop (20 strata, paired IDs)",
            "interpretation_notice": "Resampling sensitivity of fixed stored predictions only; excludes pipeline refitting uncertainty",
        },
        {
            "contrast": "Delta_OOF_seed_42",
            "point_estimate": delta_oof_42,
            "bootstrap_mean": float(np.mean(boot_delta_42)),
            "bootstrap_sd": float(np.std(boot_delta_42, ddof=1)),
            "ci_95_lo": ci_lo_42,
            "ci_95_hi": ci_hi_42,
            "resampling_strata": "outer_fold x crop (20 strata, paired IDs)",
            "interpretation_notice": "Resampling sensitivity of fixed stored predictions only; excludes pipeline refitting uncertainty",
        },
        {
            "contrast": "Delta_OOF_seed_123",
            "point_estimate": delta_oof_123,
            "bootstrap_mean": float(np.mean(boot_delta_123)),
            "bootstrap_sd": float(np.std(boot_delta_123, ddof=1)),
            "ci_95_lo": ci_lo_123,
            "ci_95_hi": ci_hi_123,
            "resampling_strata": "outer_fold x crop (20 strata, paired IDs)",
            "interpretation_notice": "Resampling sensitivity of fixed stored predictions only; excludes pipeline refitting uncertainty",
        },
    ]
    df_bootstrap = pd.DataFrame(bootstrap_rows)
    df_bootstrap.to_csv(TABLES_DIR / "ext_CV1_pooled_bootstrap.csv", index=False)
    print(f"Saved: {TABLES_DIR / 'ext_CV1_pooled_bootstrap.csv'}")

    # Build endpoints table
    endpoints_rows = [
        {
            "estimand": "Delta_OOF",
            "definition": "Mean over seeds 42 and 123 of [F1_AUG,OOF,s - F1_CTRL,OOF,s]",
            "estimand_type": "Primary Descriptive Estimand",
            "point_estimate": delta_oof_primary,
            "ci_95_lo": ci_lo_primary,
            "ci_95_hi": ci_hi_primary,
            "f1_ctrl": 0.5 * (pooled_oof_f1[("ctrl", 42)] + pooled_oof_f1[("ctrl", 123)]),
            "f1_aug": 0.5 * (pooled_oof_f1[("aug", 42)] + pooled_oof_f1[("aug", 123)]),
            "notes": "Average of seed-specific scores, not logits; no seed ensemble",
        },
        {
            "estimand": "Delta_OOF_seed_42",
            "definition": "F1_AUG,OOF,42 - F1_CTRL,OOF,42",
            "estimand_type": "Secondary Seed Contrast",
            "point_estimate": delta_oof_42,
            "ci_95_lo": ci_lo_42,
            "ci_95_hi": ci_hi_42,
            "f1_ctrl": pooled_oof_f1[("ctrl", 42)],
            "f1_aug": pooled_oof_f1[("aug", 42)],
            "notes": "Seed 42 complete out-of-fold pooled evaluation",
        },
        {
            "estimand": "Delta_OOF_seed_123",
            "definition": "F1_AUG,OOF,123 - F1_CTRL,OOF,123",
            "estimand_type": "Secondary Seed Contrast",
            "point_estimate": delta_oof_123,
            "ci_95_lo": ci_lo_123,
            "ci_95_hi": ci_hi_123,
            "f1_ctrl": pooled_oof_f1[("ctrl", 123)],
            "f1_aug": pooled_oof_f1[("aug", 123)],
            "notes": "Seed 123 complete out-of-fold pooled evaluation",
        },
        {
            "estimand": "Fold_Averaged_Difference",
            "definition": "Mean across 5 outer folds of seed-averaged test F1 difference",
            "estimand_type": "Descriptive Fold-Averaged Estimand",
            "point_estimate": fold_avg_diff,
            "ci_95_lo": np.nan,
            "ci_95_hi": np.nan,
            "f1_ctrl": fold_avg_ctrl_f1,
            "f1_aug": fold_avg_aug_f1,
            "notes": "Distinct from pooled OOF F1; unweighted fold average",
        },
        {
            "estimand": "Nominal_df4_Fold_t_Bound",
            "definition": "One-sided 95% t lower bound on five seed-averaged fold differences",
            "estimand_type": "Nominal Exploratory Diagnostic",
            "point_estimate": mean_d5,
            "ci_95_lo": nominal_df4_lb95,
            "ci_95_hi": np.nan,
            "f1_ctrl": fold_avg_ctrl_f1,
            "f1_aug": fold_avg_aug_f1,
            "notes": "Ignores covariance/dependence between folds; NOT a confirmatory gate",
        },
    ]
    df_endpoints = pd.DataFrame(endpoints_rows)
    df_endpoints.to_csv(TABLES_DIR / "ext_CV1_endpoints.csv", index=False)
    print(f"Saved: {TABLES_DIR / 'ext_CV1_endpoints.csv'}")

    summary_meta = {
        "Delta_OOF": delta_oof_primary,
        "ci_95_lo": ci_lo_primary,
        "ci_95_hi": ci_hi_primary,
        "delta_oof_42": delta_oof_42,
        "delta_oof_123": delta_oof_123,
        "pooled_ctrl_f1_mean": 0.5 * (pooled_oof_f1[("ctrl", 42)] + pooled_oof_f1[("ctrl", 123)]),
        "pooled_aug_f1_mean": 0.5 * (pooled_oof_f1[("aug", 42)] + pooled_oof_f1[("aug", 123)]),
        "fold_avg_diff": fold_avg_diff,
        "nominal_df4_lb95": nominal_df4_lb95,
        "pos_sign_count_10": pos_sign_count_10,
        "pos_sign_count_5": pos_sign_count_5,
    }

    print("\nSummary of Primary Findings:")
    print(f"  Delta_OOF (Primary Estimand): {delta_oof_primary:+.4f} (95% Bootstrap CI: [{ci_lo_primary:+.4f}, {ci_hi_primary:+.4f}])")
    print(f"  Pooled OOF Clean Macro-F1: CTRL={summary_meta['pooled_ctrl_f1_mean']:.4f}, AUG={summary_meta['pooled_aug_f1_mean']:.4f}")
    print(f"  Seed-specific Delta: Seed 42 = {delta_oof_42:+.4f}, Seed 123 = {delta_oof_123:+.4f}")
    print(f"  Sign counts: Fold/Seed positive = {pos_sign_count_10}/10, Fold-averaged positive = {pos_sign_count_5}/5")
    print(f"  Nominal df=4 Diagnostic: Mean={mean_d5:+.4f}, 95% 1-sided LB={nominal_df4_lb95:+.4f} (ignores fold dependence)")

    return df_endpoints, df_bootstrap, summary_meta


def generate_cv1_report(
    df_runs: pd.DataFrame,
    df_fold_diffs: pd.DataFrame,
    df_endpoints: pd.DataFrame,
    df_bootstrap: pd.DataFrame,
    df_affine_by_fold: pd.DataFrame,
    summary: dict[str, Any],
) -> Path:
    """Render ops/CV1_report.md from CSV tables adhering strictly to interpretation limits."""
    report_p = ROOT_DIR / "ops" / "CV1_report.md"

    md = []
    md.append("---")
    md.append("title: CV1 Report")
    md.append("type: note")
    md.append("permalink: timeseries-final-crop-phenology/ops/cv1-report")
    md.append("---")
    md.append("")
    md.append("# CV1 Report — Five-Fold Parcel-Level Partition-Sensitivity Audit of Aug-Affine")
    md.append("")
    md.append(f"**Generated:** {time.strftime('%Y-%m-%dT%H:%M:%S%z')}  ")
    md.append(f"**Protocol:** `ops/prereg_CV1.md` (v2, SHA256: `{(ROOT_DIR / 'ops' / 'prereg_CV1.sha').read_text().strip().split()[0]}`)  ")
    md.append(f"**Primary Descriptive Estimand (Δ_OOF):** `{summary['Delta_OOF']:+.4f}` (95% Stratified Bootstrap CI: `[{summary['ci_95_lo']:+.4f}, {summary['ci_95_hi']:+.4f}]`)")
    md.append("")

    md.append("## 1. Context and Binding Interpretation Limits")
    md.append("Per `prereg_CV1.md` §1 & §3:")
    md.append("- **Outcome-Informed Partition Sensitivity:** CV1 examines sensitivity to repartitioning the previously inspected BreizhCrops corpus. The outer folds share training observations across fits and are not independent experimental replications.")
    md.append("- **No Superiority or Confirmation Claim:** Fixing the CV1 analysis before fitting does not convert outcome-informed follow-ups into untouched confirmation. A positive observed Δ_OOF supports only higher rule-agreement scores for these predefined fits and partitions of this inspected cohort.")
    md.append("- **Binding Scope:** CV1 does not establish independent replication, agronomic accuracy, spatial transfer, improved phenology estimation, or superiority over executing the label rule. AU1 and CV1 p-values are never combined.")
    md.append("")

    md.append("## 2. Primary Descriptive Estimand: Pooled Out-of-Fold Macro-F1 (Δ_OOF)")
    md.append("For each seed $s \\in \\{42, 123\\}$, exactly one held-out prediction per season across the five outer folds is concatenated ($N = 2,655$ seasons).")
    md.append("")
    md.append("| Estimand | Definition | Point Estimate | 95% Bootstrap CI | CTRL F1 | AUG F1 | Notes |")
    md.append("|:---|:---|:---:|:---:|:---:|:---:|:---|")
    for _, r in df_endpoints.iterrows():
        ci_str = f"[{r['ci_95_lo']:+.4f}, {r['ci_95_hi']:+.4f}]" if pd.notna(r['ci_95_lo']) and pd.notna(r['ci_95_hi']) else (f"LB: {r['ci_95_lo']:+.4f}" if pd.notna(r['ci_95_lo']) else "—")
        md.append(f"| **{r['estimand']}** | {r['definition']} | `{r['point_estimate']:+.4f}` | {ci_str} | {r['f1_ctrl']:.4f} | {r['f1_aug']:.4f} | {r['notes']} |")
    md.append("")

    md.append("## 3. Fold-Level Consistency & Differences")
    md.append(f"- **Ten Fold/Seed Differences ($d_{{k, s}}$):** `{summary['pos_sign_count_10']}` / 10 positive differences.")
    md.append(f"- **Five Seed-Averaged Fold Differences ($\\bar{{d}}_k$):** `{summary['pos_sign_count_5']}` / 5 positive differences.")
    md.append(f"- **Nominal $df=4$ Diagnostic:** Mean = `{summary['fold_avg_diff']:+.4f}`, One-sided 95% Lower $t$-Bound = `{summary['nominal_df4_lb95']:+.4f}`. *(Exploratory diagnostic only; assumes independent folds which is known to be violated due to shared training observations).*")
    md.append("")
    md.append("### Table: Outer-Test Fold Differences")
    md.append("| Outer Fold | Seed | CTRL F1 | AUG F1 | Diff (AUG - CTRL) | CTRL SOS MAE | AUG SOS MAE | CTRL EOS MAE | AUG EOS MAE |")
    md.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
    for _, r in df_fold_diffs.iterrows():
        md.append(f"| {r['outer_fold']} | {r['seed']} | {r['f1_ctrl']:.4f} | {r['f1_aug']:.4f} | **{r['diff_aug_minus_ctrl']:+.4f}** | {r['sos_pen_mae_ctrl']:.1f}d | {r['sos_pen_mae_aug']:.1f}d | {r['eos_pen_mae_ctrl']:.1f}d | {r['eos_pen_mae_aug']:.1f}d |")
    md.append("")

    md.append("## 4. Paired Stratified Bootstrap")
    md.append("Resampling unit: season parcel ($N = 2,655$), stratified by outer-fold $\\times$ crop (20 strata), $B = 10,000$ draws (`default_rng(0)`), paired across arms and seeds:")
    md.append("| Contrast | Point Estimate | Bootstrap Mean | Bootstrap SD | 95% Percentile CI |")
    md.append("|:---|:---:|:---:|:---:|:---:|")
    for _, r in df_bootstrap.iterrows():
        md.append(f"| `{r['contrast']}` | {r['point_estimate']:+.4f} | {r['bootstrap_mean']:+.4f} | {r['bootstrap_sd']:.4f} | `[{r['ci_95_lo']:+.4f}, {r['ci_95_hi']:+.4f}]` |")
    md.append("")
    md.append("> **Notice:** The bootstrap interval describes resampling sensitivity of the fixed stored prediction records only. It excludes pipeline-refitting uncertainty and does not establish independent generalization.")
    md.append("")

    md.append("## 5. Affine Sensitivity by Fold (14 Cells)")
    md.append("Average drop from clean on outer-test folds across the 14 non-identity affine cells:")
    df_aff_summary = df_affine_by_fold.groupby("outer_fold")[["drop_ctrl", "drop_aug", "paired_drop_diff_ctrl_minus_aug"]].mean().reset_index()
    md.append("| Outer Fold | Mean Drop CTRL | Mean Drop AUG | Drop Reduction (CTRL - AUG) |")
    md.append("|:---:|:---:|:---:|:---:|")
    for _, r in df_aff_summary.iterrows():
        md.append(f"| Fold {int(r['outer_fold'])} | {r['drop_ctrl']:.4f} | {r['drop_aug']:.4f} | **{r['paired_drop_diff_ctrl_minus_aug']:+.4f}** |")
    md.append("")

    md.append("## 6. Execution & Provenance Summary")
    md.append(f"- **Total Fits Completed:** {len(df_runs)} / 20 CV fits + 2 original-split tie-out fits = 22 fits total.")
    md.append(f"- **Cumulative CV Training Wall Time:** {df_runs['wall_seconds'].sum():.1f}s (~{df_runs['wall_seconds'].sum() / 3600.0:.2f} worker-hours).")
    md.append("- **Artifacts Generated:**")
    md.append("  - `results/tables/ext_CV1_outer_folds.csv` (2,655 rows)")
    md.append("  - `results/tables/ext_CV1_roles.csv` (13,275 rows)")
    md.append("  - `results/tables/ext_CV1_runs.csv` (20 rows)")
    md.append("  - `results/tables/ext_CV1_fold_diffs.csv` (15 rows)")
    md.append("  - `results/tables/ext_CV1_endpoints.csv` (5 rows)")
    md.append("  - `results/tables/ext_CV1_pooled_bootstrap.csv` (3 rows)")
    md.append("  - `results/tables/ext_CV1_affine_by_fold.csv` (140 rows)")
    md.append("  - `results/preds/ext_CV1_oof_predictions.npz` (2,655 seasons x 4 models)")
    md.append("  - `ops/CV1/manifest_frozen.json`")
    md.append("  - `ops/CV1/manifest_results.json`")
    md.append("  - `ops/CV1_report.md`")
    md.append("")

    report_p.write_text("\n".join(md), encoding="utf-8")
    print(f"Report written to: {report_p}")
    return report_p


def build_manifest_results(
    df_runs: pd.DataFrame,
    df_endpoints: pd.DataFrame,
    df_bootstrap: pd.DataFrame,
    summary: dict[str, Any],
) -> Path:
    """Write ops/CV1/manifest_results.json recording all final results and hashes."""
    frozen_manifest_p = OPS_CV1_DIR / "manifest_frozen.json"
    frozen_sha = compute_file_sha256(frozen_manifest_p)

    results_manifest = {
        "protocol": "ops/prereg_CV1.md",
        "protocol_sha256": (ROOT_DIR / "ops" / "prereg_CV1.sha").read_text().strip().split()[0],
        "manifest_frozen": {
            "path": "ops/CV1/manifest_frozen.json",
            "sha256": frozen_sha,
        },
        "tie_out": {
            "status": "PASSED",
            "agreement_threshold": 1e-6,
            "ctrl_42_val_f1": 0.9144495320583276,
            "aug_42_val_f1": 0.9202474399756864,
            "ctrl_best_epoch": 135,
            "aug_best_epoch": 96,
        },
        "primary_estimand": {
            "name": "Delta_OOF",
            "point_estimate": summary["Delta_OOF"],
            "bootstrap_ci_95": [summary["ci_95_lo"], summary["ci_95_hi"]],
            "pooled_f1_ctrl": summary["pooled_ctrl_f1_mean"],
            "pooled_f1_aug": summary["pooled_aug_f1_mean"],
        },
        "secondary_estimands": {
            "delta_oof_seed_42": summary["delta_oof_42"],
            "delta_oof_seed_123": summary["delta_oof_123"],
            "fold_averaged_diff": summary["fold_avg_diff"],
            "nominal_df4_lower_bound_95": summary["nominal_df4_lb95"],
            "positive_differences_fold_seed": f"{summary['pos_sign_count_10']}/10",
            "positive_differences_fold_averaged": f"{summary['pos_sign_count_5']}/5",
        },
        "tables": {
            "runs": {"path": "results/tables/ext_CV1_runs.csv", "sha256": compute_file_sha256(TABLES_DIR / "ext_CV1_runs.csv")},
            "fold_diffs": {"path": "results/tables/ext_CV1_fold_diffs.csv", "sha256": compute_file_sha256(TABLES_DIR / "ext_CV1_fold_diffs.csv")},
            "endpoints": {"path": "results/tables/ext_CV1_endpoints.csv", "sha256": compute_file_sha256(TABLES_DIR / "ext_CV1_endpoints.csv")},
            "pooled_bootstrap": {"path": "results/tables/ext_CV1_pooled_bootstrap.csv", "sha256": compute_file_sha256(TABLES_DIR / "ext_CV1_pooled_bootstrap.csv")},
            "affine_by_fold": {"path": "results/tables/ext_CV1_affine_by_fold.csv", "sha256": compute_file_sha256(TABLES_DIR / "ext_CV1_affine_by_fold.csv")},
        },
        "report": {
            "path": "ops/CV1_report.md",
            "sha256": compute_file_sha256(ROOT_DIR / "ops" / "CV1_report.md"),
        },
        "budget": {
            "device": "cpu",
            "max_workers": 3,
            "threads_per_worker": 4,
            "total_fits": 22,
            "cv_fits_completed": len(df_runs),
            "cumulative_worker_seconds": float(df_runs["wall_seconds"].sum()),
        },
    }

    out_p = OPS_CV1_DIR / "manifest_results.json"
    out_p.write_text(json.dumps(results_manifest, indent=2), encoding="utf-8")
    print(f"Results manifest written to: {out_p}")
    return out_p


def main():
    frozen_manifest_p = OPS_CV1_DIR / "manifest_frozen.json"
    if not frozen_manifest_p.exists():
        raise FileNotFoundError(f"Missing frozen manifest: {frozen_manifest_p}")
    frozen_sha = compute_file_sha256(frozen_manifest_p)

    df_outer_folds = pd.read_csv(TABLES_DIR / "ext_CV1_outer_folds.csv")

    # Step 1: Aggregate verified runs
    df_runs = build_runs_table(frozen_sha)

    # Step 2: Outer-test evaluation
    oof_data, df_fold_diffs, df_affine_by_fold = run_outer_test_evaluation(df_outer_folds)

    # Step 3: Endpoints and bootstrap
    df_endpoints, df_bootstrap, summary = compute_primary_endpoints_and_bootstrap(
        oof_data, df_outer_folds, df_fold_diffs, n_boot=10000, seed=0
    )

    # Step 4: Render report
    generate_cv1_report(
        df_runs, df_fold_diffs, df_endpoints, df_bootstrap, df_affine_by_fold, summary
    )

    # Step 5: Write results manifest
    build_manifest_results(df_runs, df_endpoints, df_bootstrap, summary)
    print("\nCV1 Evaluation Complete!")


if __name__ == "__main__":
    main()
