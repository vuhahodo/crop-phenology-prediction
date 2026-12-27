"""src/ext_h_metrics.py — Exact evaluation metrics for Job H1 (Bounded Hybrid Search).

Standards from T-H1 §4:
1. Macro-F1:
   - Concatenate valid timesteps over the entire split (mask == True).
   - Compute F1 for fixed classes [0, 1, 2, 3] with zero_division=0.
   - Arithmetic mean over the 4 class F1 values (never average per-season F1).
   - On real splits, assert agreement with segmentation_metrics.
2. Protocol A Milestones (via src.evaluation.metrics.derive_dates_from_labels):
   - SOS: first 0 -> {1, 2, 3}
   - POS: NDVI argmax within predicted classes {1, 2}
   - EOS: first 3 -> 0
   - Fixed true-defined set: exclude true-undefined rows.
   - Penalized MAE: assign 365 days error if prediction is absent; arithmetic mean
     over the fixed true-defined set.
   - Detected-only MAE: arithmetic mean over paired detections (reported descriptively).
   - Coverage: paired detections divided by true-defined count.

This module is strictly import-safe.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from src.evaluation.metrics import derive_dates_from_labels, segmentation_metrics


def compute_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    assert_agreement: bool = True,
) -> float:
    """Compute 4-class pooled macro-F1 over valid timesteps."""
    yt_valid = y_true[mask]
    yp_valid = y_pred[mask]

    per_class = f1_score(
        yt_valid, yp_valid, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    macro_f1 = float(np.mean(per_class))

    if assert_agreement:
        # Check against standard segmentation_metrics
        sm = segmentation_metrics(y_true, y_pred, mask)
        std_f1 = float(sm["macro_f1"])
        assert (
            abs(macro_f1 - std_f1) < 1e-7
        ), f"Macro-F1 mismatch: explicit mean = {macro_f1}, helper = {std_f1}"

    return macro_f1


def compute_protocol_a_milestones(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    doy: np.ndarray,
    ndvi: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Compute Protocol A penalized and detected-only milestones on a split."""
    N = len(y_true)
    true_dates = []
    pred_dates = []

    for i in range(N):
        L = int(mask[i].sum())
        t_d = derive_dates_from_labels(y_true[i, :L], doy[i, :L], ndvi[i, :L])
        p_d = derive_dates_from_labels(y_pred[i, :L], doy[i, :L], ndvi[i, :L])
        true_dates.append(t_d)
        pred_dates.append(p_d)

    out = {}
    for ms in ["sos", "pos", "eos"]:
        # 1. Identify true-defined set
        true_valid_idx = [i for i in range(N) if true_dates[i][ms] is not None]
        n_true = len(true_valid_idx)
        out[f"{ms}_n_true"] = n_true

        if n_true == 0:
            out[f"{ms}_n_detected"] = 0
            out[f"{ms}_pen_mae"] = float("nan")
            out[f"{ms}_detected_mae"] = float("nan")
            out[f"{ms}_coverage"] = 0.0
            continue

        detected_errs = []
        penalized_errs = []

        for i in true_valid_idx:
            t_val = true_dates[i][ms]
            p_val = pred_dates[i][ms]
            if p_val is not None:
                err = abs(float(t_val - p_val))
                detected_errs.append(err)
                penalized_errs.append(err)
            else:
                penalized_errs.append(365.0)

        n_detected = len(detected_errs)
        out[f"{ms}_n_detected"] = n_detected
        out[f"{ms}_coverage"] = n_detected / n_true
        out[f"{ms}_pen_mae"] = float(np.mean(penalized_errs))
        out[f"{ms}_detected_mae"] = (
            float(np.mean(detected_errs)) if detected_errs else float("nan")
        )

    return out


def evaluate_split_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    doy: np.ndarray,
    ndvi: np.ndarray,
    mask: np.ndarray,
    assert_agreement: bool = True,
) -> dict[str, Any]:
    """Compute full suite of metrics for a split."""
    f1 = compute_macro_f1(y_true, y_pred, mask, assert_agreement=assert_agreement)
    ms_metrics = compute_protocol_a_milestones(y_true, y_pred, doy, ndvi, mask)
    res = {"macro_f1": f1}
    res.update(ms_metrics)
    return res
