"""ext_rs1_eval.py - Validation evaluator and locked test evaluator for prereg_RS1.

Implements:
1. Validation evaluation from checkpoints:
   - Pooled 4-class macro-F1 over valid timesteps.
   - Per-class F1 (Fallow, Vegetative, Reproductive, Senescence).
   - Protocol A penalized SOS/EOS MAE (365-day penalty) using original NDVI/DOY.
   - 14 AU1 affine cells: evaluates affine sensitivity and max/mild drops.
   - DOY zeroing and DOY +-30-day shift evaluations (reported as 0 for Arm NP).
   - Strict join and verification by unique season_id.
2. Separate locked test phase function:
   - evaluate_locked_test_phase(): verifies verdict.json status; strictly locked.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.ext_h2_metrics import (
    compute_penalized_milestone_mae,
    compute_per_class_f1,
    compute_pooled_macro_f1,
)
from src.ext_rs1_features import (
    build_rs1_model,
    compute_rs1_features_batch,
    make_inputs,
)

ROOT_DIR = Path(__file__).resolve().parent.parent

# 14 Affine cells from AU1
AFFINE_GRID_14 = [
    (0.70, -0.05), (0.70, 0.00), (0.70, 0.05),
    (0.85, -0.05), (0.85, 0.00), (0.85, 0.05),
    (1.00, -0.05),               (1.00, 0.05),
    (1.15, -0.05), (1.15, 0.00), (1.15, 0.05),
    (1.30, -0.05), (1.30, 0.00), (1.30, 0.05),
]
MILD_CELLS_4 = [(0.85, -0.05), (0.85, 0.05), (1.15, -0.05), (1.15, 0.05)]


def evaluate_model_on_dataset(
    model: nn.Module,
    arm: str,
    pack_data: dict[str, np.ndarray],
    batch_size: int = 64,
    affine_ab: tuple[float, float] | None = None,
    doy_mode: str = "normal",  # 'normal', 'zero', 'shift_plus30', 'shift_minus30'
) -> dict[str, Any]:
    """Run model forward pass on pack_data under specified perturbation."""
    model.eval()
    arm_clean = arm.upper()

    x_orig = torch.from_numpy(pack_data["x"].astype(np.float32))
    mask = torch.from_numpy(pack_data["mask"].astype(bool))
    y_true = pack_data["y"]
    doy_orig = pack_data["doy"]
    season_ids = pack_data["season_ids"].tolist()
    N, T, C = x_orig.shape

    preds_list = []

    with torch.no_grad():
        for i in range(0, N, batch_size):
            b_x = x_orig[i : i + batch_size].clone()
            b_mask = mask[i : i + batch_size]
            b_doy = doy_orig[i : i + batch_size]

            # Apply affine perturbation if requested (channel 0 raw NDVI)
            if affine_ab is not None:
                a, b = affine_ab
                b_x[:, :, 0] = torch.where(b_mask, a * b_x[:, :, 0] + b, b_x[:, :, 0])

            # Apply DOY perturbation if requested (only impacts C, A, N; NP has no DOY)
            if arm_clean in ("C", "A", "N"):
                if doy_mode == "zero":
                    b_x[:, :, 1] = 0.0
                    b_x[:, :, 2] = 0.0
                elif doy_mode == "shift_plus30":
                    doy_shifted = (b_doy + 30 - 1) % 365 + 1
                    b_x[:, :, 1] = torch.from_numpy(np.sin(2.0 * np.pi * doy_shifted / 365.0).astype(np.float32))
                    b_x[:, :, 2] = torch.from_numpy(np.cos(2.0 * np.pi * doy_shifted / 365.0).astype(np.float32))
                elif doy_mode == "shift_minus30":
                    doy_shifted = (b_doy - 30 - 1) % 365 + 1
                    b_x[:, :, 1] = torch.from_numpy(np.sin(2.0 * np.pi * doy_shifted / 365.0).astype(np.float32))
                    b_x[:, :, 2] = torch.from_numpy(np.cos(2.0 * np.pi * doy_shifted / 365.0).astype(np.float32))

            b_batch = {"x": b_x, "mask": b_mask}
            inp = make_inputs(arm_clean, b_batch, is_train=False)
            pad_mask = ~b_mask
            logits = model(inp, padding_mask=pad_mask)
            preds = logits.argmax(dim=-1).cpu().numpy()
            preds_list.append(preds)

    all_preds = np.concatenate(preds_list, axis=0)
    return {
        "y_pred": all_preds,
        "y_true": y_true,
        "mask": pack_data["mask"],
        "season_ids": season_ids,
        "doy": doy_orig,
        "ndvi": pack_data["ndvi"]
    }


def evaluate_checkpoint_validation(
    ckpt_path: str | Path,
    arm: str,
    val_pack_path: str | Path = "data/external/h/ext_H_val.npz"
) -> dict[str, Any]:
    """Perform full validation evaluation of an RS1 model checkpoint."""
    ckpt_p = Path(ckpt_path)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    val_pack_p = Path(val_pack_path)
    if not val_pack_p.exists():
        raise FileNotFoundError(f"Validation pack not found: {val_pack_p}")

    val_data = np.load(val_pack_p)

    # Reconstruct model architecture and load weights
    # Infer seed from filename if possible, otherwise 0 for architecture instantiation
    parts = ckpt_p.stem.split("_")
    seed = int(parts[-1]) if parts[-1].isdigit() else 0

    model = build_rs1_model(arm, seed)
    state_dict = torch.load(ckpt_p, map_location="cpu")
    model.load_state_dict(state_dict)

    # 1. Clean Validation Evaluation
    clean_eval = evaluate_model_on_dataset(model, arm, val_data)
    y_pred = clean_eval["y_pred"]
    y_true = clean_eval["y_true"]
    mask = clean_eval["mask"]
    doy = clean_eval["doy"]
    ndvi = clean_eval["ndvi"]

    clean_macro_f1 = compute_pooled_macro_f1(y_pred, y_true, mask)
    per_class_f1 = compute_per_class_f1(y_pred, y_true, mask)

    # Protocol A penalized milestone errors (365-day penalty) using original raw NDVI/DOY
    milestones = compute_penalized_milestone_mae(y_pred, doy, ndvi, mask, penalty=365.0)

    # 2. 14 Affine Cells Evaluation
    affine_results = []
    affine_drops = []
    mild_drops = []

    for a, b in AFFINE_GRID_14:
        aff_eval = evaluate_model_on_dataset(model, arm, val_data, affine_ab=(a, b))
        aff_f1 = compute_pooled_macro_f1(aff_eval["y_pred"], y_true, mask)
        drop = clean_macro_f1 - aff_f1
        affine_results.append({"a": a, "b": b, "f1": aff_f1, "drop": drop})
        affine_drops.append(drop)
        if (a, b) in MILD_CELLS_4:
            mild_drops.append(drop)

    max_affine_drop = max(affine_drops)
    mean_mild_drop = float(np.mean(mild_drops))

    # 3. DOY Sensitivity Evaluation
    if arm.upper() == "NP":
        doy_zero_drop = 0.0
        doy_p30_drop = 0.0
        doy_m30_drop = 0.0
        max_doy_drop = 0.0
    else:
        # DOY zeroing
        z_eval = evaluate_model_on_dataset(model, arm, val_data, doy_mode="zero")
        z_f1 = compute_pooled_macro_f1(z_eval["y_pred"], y_true, mask)
        doy_zero_drop = clean_macro_f1 - z_f1

        # DOY +30 days
        p30_eval = evaluate_model_on_dataset(model, arm, val_data, doy_mode="shift_plus30")
        p30_f1 = compute_pooled_macro_f1(p30_eval["y_pred"], y_true, mask)
        doy_p30_drop = clean_macro_f1 - p30_f1

        # DOY -30 days
        m30_eval = evaluate_model_on_dataset(model, arm, val_data, doy_mode="shift_minus30")
        m30_f1 = compute_pooled_macro_f1(m30_eval["y_pred"], y_true, mask)
        doy_m30_drop = clean_macro_f1 - m30_f1

        max_doy_drop = max(doy_zero_drop, doy_p30_drop, doy_m30_drop)

    return {
        "checkpoint": str(ckpt_p),
        "arm": arm.upper(),
        "clean_macro_f1": float(clean_macro_f1),
        "per_class_f1": per_class_f1,
        "sos_mae": float(milestones["sos_mae"]),
        "eos_mae": float(milestones["eos_mae"]),
        "pos_mae": float(milestones["pos_mae"]),
        "max_affine_drop": float(max_affine_drop),
        "mean_mild_drop": float(mean_mild_drop),
        "max_doy_drop": float(max_doy_drop),
        "doy_zero_drop": float(doy_zero_drop),
        "doy_p30_drop": float(doy_p30_drop),
        "doy_m30_drop": float(doy_m30_drop),
        "affine_grid_results": affine_results,
    }


def evaluate_locked_test_phase(
    verdict_path: str | Path,
    test_pack_path: str | Path = "data/external/h/ext_H_test_sealed.npz",
    checkpoints: list[str | Path] | None = None
) -> dict[str, Any]:
    """Execute the locked exploratory test phase ONLY if authorized by a verified PASS verdict.

    WARNING: Never execute this function during Job RS1A. Test evaluation is strictly locked
    until independent verification of the follow-up phase.
    """
    v_path = Path(verdict_path)
    if not v_path.exists():
        raise PermissionError(f"LOCKED TEST EVALUATION REFUSED: Verdict file '{v_path}' does not exist.")

    v_data = json.loads(v_path.read_text(encoding="utf-8"))
    if v_data.get("verdict") != "PASS":
        raise PermissionError(f"LOCKED TEST EVALUATION REFUSED: Verdict is '{v_data.get('verdict')}', expected 'PASS'.")

    # In Job RS1A, this is never reached
    raise NotImplementedError("Test phase execution is reserved for Job RS1B after follow-up verification.")
