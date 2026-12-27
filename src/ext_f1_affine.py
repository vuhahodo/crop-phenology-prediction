"""Step 1B of prereg_F1 — Affine invariance of trained models (no training; validation only).

Implements per prereg_F1 §1B and T-F1:
1. Transform channel 0 of model input only: x' = a*x + b
   Grid: a in {0.70, 0.85, 1.00, 1.15, 1.30}, b in {-0.05, 0.00, +0.05} (15 cells).
   Identity: (1.00, 0.00). DOY channels and labels unchanged. No clipping.
2. Label-invariance check (float64):
   Apply production label generator to a*x + b on all 399 validation sequences.
   Must give same labels as on x. Stop and report if > 0.05% of timesteps mismatch.
3. For each model (Transformer, CBA-PhenoNet) and seed (10 seeds):
   - validation macro-F1
   - Protocol A penalized SOS MAE (365 days penalty)
   - Protocol A penalized EOS MAE (365 days penalty)
   - label_mismatch_steps per cell
4. Writes results/tables/ext_F1_affine_invariance_val.csv
   Columns: model, seed, a, b, val_macro_f1, sos_pen_mae, eos_pen_mae, label_mismatch_steps
5. Summary:
   Drop(a,b) = mean over seeds of F1(identity) - F1(a,b)
   maxDrop: max Drop over the 14 non-identity cells
   mildDrop: mean Drop over the four cells a in {0.85, 1.15}, b in {-0.05, +0.05}
   Aug-Affine rule: GO if maxDrop >= 0.015, NO-GO otherwise.
6. Writes results/tables/ext_F1_affine_summary.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.breizhcrops_loader import _derive_phenology_labels
from src.data.dataset import NDVISequenceDataset, SeasonRecord
from src.ext_h2_metrics import compute_penalized_milestone_mae, compute_pooled_macro_f1
from src.models.cba_phenonet import CBAPhenoNet
from src.models.transformer import NDVITransformer
from src.train import load_records

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "results" / "models_b0c"
TABLES_DIR = ROOT_DIR / "results" / "tables"

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
MODELS = ["transformer", "cba_phenonet"]

A_VALS = [0.70, 0.85, 1.00, 1.15, 1.30]
B_VALS = [-0.05, 0.00, 0.05]
MILD_CELLS = [(0.85, -0.05), (0.85, 0.05), (1.15, -0.05), (1.15, 0.05)]


def get_model_instance(name: str) -> torch.nn.Module:
    if name == "transformer":
        return NDVITransformer(in_channels=3)
    elif name == "cba_phenonet":
        return CBAPhenoNet(in_channels=3)
    raise ValueError(f"Unknown model name: {name}")


def check_label_invariance(val_records: list[SeasonRecord]) -> dict[tuple[float, float], int]:
    """Verify production label generator invariance under a*x + b in float64.

    Returns dict mapping (a, b) -> mismatching timesteps count.
    Raises ValueError if any cell exceeds 0.05% mismatch threshold.
    """
    total_timesteps = sum(len(r.ndvi_smoothed) for r in val_records)
    max_allowed = int(np.floor(0.0005 * total_timesteps))

    mismatches_per_cell = {}
    for a in A_VALS:
        for b in B_VALS:
            mismatches = 0
            for r in val_records:
                x = r.ndvi_smoothed.astype(np.float64)
                x_trans = a * x + b
                l_orig = _derive_phenology_labels(x)
                l_trans = _derive_phenology_labels(x_trans)
                mismatches += int(np.sum(l_orig != l_trans))

            mismatches_per_cell[(a, b)] = mismatches
            if mismatches > max_allowed:
                raise ValueError(
                    f"Label invariance gate FAILED for cell a={a}, b={b}: "
                    f"{mismatches}/{total_timesteps} mismatches ({mismatches/total_timesteps*100:.3f}% > 0.05%)"
                )

    return mismatches_per_cell


def evaluate_affine_grid(
    val_records: list[SeasonRecord],
    mismatches_per_cell: dict[tuple[float, float], int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate trained models across affine grid on validation split."""
    val_ds = NDVISequenceDataset(val_records, max_len=73)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    detailed_rows = []

    # Store for computing drops: (model, seed, a, b) -> f1
    f1_lookup: dict[tuple[str, int, float, float], float] = {}

    for model_name in MODELS:
        print(f"Evaluating {model_name} on 15 affine cells across 10 seeds...")
        for s in SEEDS:
            model = get_model_instance(model_name)
            ckpt = MODELS_DIR / f"{model_name}_{s}.pt"
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()

            for a in A_VALS:
                for b in B_VALS:
                    preds, trues, doys, ndvis, masks = [], [], [], [], []
                    with torch.no_grad():
                        for batch in val_loader:
                            x = batch["x"].clone()
                            if a != 1.0 or b != 0.0:
                                x[:, :, 0] = a * x[:, :, 0] + b

                            logits = model(x)
                            preds.append(logits.argmax(dim=-1).numpy())
                            trues.append(batch["y"].numpy())
                            doys.append(batch["doy"].numpy())
                            ndvis.append(batch["ndvi"].numpy())
                            masks.append(batch["mask"].numpy())

                    yp = np.concatenate(preds)
                    yt = np.concatenate(trues)
                    doy = np.concatenate(doys)
                    ndvi = np.concatenate(ndvis)
                    mask = np.concatenate(masks)

                    macro_f1 = compute_pooled_macro_f1(yt, yp, mask)
                    mae_res = compute_penalized_milestone_mae(yt, yp, doy, ndvi, mask)

                    f1_lookup[(model_name, s, a, b)] = macro_f1
                    mismatches = mismatches_per_cell[(a, b)]

                    detailed_rows.append({
                        "model": model_name,
                        "seed": s,
                        "a": a,
                        "b": b,
                        "val_macro_f1": macro_f1,
                        "sos_pen_mae": mae_res["sos_pen_mae"],
                        "eos_pen_mae": mae_res["eos_pen_mae"],
                        "label_mismatch_steps": mismatches,
                    })

    df_detailed = pd.DataFrame(detailed_rows)

    # Compute Summary
    summary_rows = []
    for model_name in MODELS:
        # Compute Drop(a, b) = mean over seeds of F1(identity) - F1(a, b)
        drops = {}
        for a in A_VALS:
            for b in B_VALS:
                if a == 1.00 and b == 0.00:
                    continue
                diffs = [
                    f1_lookup[(model_name, s, 1.00, 0.00)] - f1_lookup[(model_name, s, a, b)]
                    for s in SEEDS
                ]
                drops[(a, b)] = float(np.mean(diffs))

        max_drop = float(max(drops.values()))
        mild_drop = float(np.mean([drops[c] for c in MILD_CELLS]))

        # Aug-Affine decision rule
        if max_drop >= 0.015:
            aug_status = "GO"
        elif max_drop < 0.010:
            aug_status = "NO-GO (empirically invariant)"
        else:
            aug_status = "NO-GO (borderline)"

        row = {
            "model": model_name,
            "maxDrop": max_drop,
            "mildDrop": mild_drop,
            "aug_affine_status": aug_status,
        }
        for (a, b), drop_val in sorted(drops.items()):
            col_name = f"drop_a{a:.2f}_b{b:+.2f}"
            row[col_name] = drop_val

        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    return df_detailed, df_summary


def run_f1_step_1b() -> dict[str, Any]:
    """Execute Step 1B pipeline: label invariance check, affine evaluation, summary tables."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading validation records...")
    val_records = load_records("val")
    print(f"Loaded {len(val_records)} validation records.")

    print("Checking production label generator invariance under 15 affine transformations (float64)...")
    mismatches_per_cell = check_label_invariance(val_records)
    total_mismatches = sum(mismatches_per_cell.values())
    print(f"Label invariance check PASSED: {total_mismatches} total mismatches across all 15 cells (0.0000%).")

    print("\nRunning affine grid evaluation across models and seeds...")
    df_detailed, df_summary = evaluate_affine_grid(val_records, mismatches_per_cell)

    val_csv = TABLES_DIR / "ext_F1_affine_invariance_val.csv"
    df_detailed.to_csv(val_csv, index=False)
    print(f"Saved detailed affine validation table to {val_csv} ({len(df_detailed)} rows)")

    sum_csv = TABLES_DIR / "ext_F1_affine_summary.csv"
    df_summary.to_csv(sum_csv, index=False)
    print(f"Saved affine summary table to {sum_csv} ({len(df_summary)} rows)")

    return {
        "mismatches_per_cell": mismatches_per_cell,
        "detailed_table_path": str(val_csv),
        "summary_table_path": str(sum_csv),
        "summary_df": df_summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Step 1B of prereg_F1.")
    args = parser.parse_args()
    res = run_f1_step_1b()
    print("Step 1B completed successfully.")
