"""Shared metric evaluation utilities for Job H1b.

Fixes from Codex review G13:
- Finding 12: Exact expected macro-F1 37/60 on hand case.
- Finding 12: Explicit EOS and SOS penalty handling (365 days on missing event).
- Strict 4-class unweighted macro averaging across pooled valid timesteps.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.evaluation.metrics import LABEL_NAMES, NUM_CLASSES, derive_dates_from_labels


def compute_pooled_macro_f1(
    y_true: np.ndarray | torch.Tensor,
    y_pred: np.ndarray | torch.Tensor,
    mask: np.ndarray | torch.Tensor | None = None,
) -> float:
    """Compute explicit 4-class pooled Macro-F1 across valid timesteps.

    Averages all four class F1 values explicitly:
    macro_f1 = sum(f1_c for c in 0..3) / 4.0
    zero_division=0 guarantees unused classes receive 0.0.
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()

    if mask is not None:
        yt = y_true[mask.astype(bool)]
        yp = y_pred[mask.astype(bool)]
    else:
        yt = y_true.ravel()
        yp = y_pred.ravel()

    per_class = f1_score(
        yt,
        yp,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    )
    return float(np.mean(per_class))


def compute_per_class_f1(
    y_true: np.ndarray | torch.Tensor,
    y_pred: np.ndarray | torch.Tensor,
    mask: np.ndarray | torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute per-class F1 for all four phenology classes."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()

    if mask is not None:
        yt = y_true[mask.astype(bool)]
        yp = y_pred[mask.astype(bool)]
    else:
        yt = y_true.ravel()
        yp = y_pred.ravel()

    per_class = f1_score(
        yt,
        yp,
        labels=list(range(NUM_CLASSES)),
        average=None,
        zero_division=0,
    )
    return {LABEL_NAMES[i]: float(per_class[i]) for i in range(NUM_CLASSES)}


def compute_penalized_milestone_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    doy: np.ndarray,
    ndvi: np.ndarray,
    mask: np.ndarray | None = None,
    penalty_days: float = 365.0,
) -> dict[str, float]:
    """Compute Protocol A penalized MAE for SOS, POS, and EOS.

    Penalty rule per prereg_H §2:
    - If true date is defined and pred date is None (or outside 1..365), error is 365.0 days.
    - If both defined: error is |true_date - pred_date|.
    - If true date is None: row is excluded from denominator for that milestone.
    """
    N = len(y_true)
    errors = {"sos": [], "pos": [], "eos": []}

    for i in range(N):
        if mask is not None:
            m = mask[i].astype(bool)
            seq_true = y_true[i][m]
            seq_pred = y_pred[i][m]
            seq_doy = doy[i][m]
            seq_ndvi = ndvi[i][m]
        else:
            seq_true = y_true[i]
            seq_pred = y_pred[i]
            seq_doy = doy[i]
            seq_ndvi = ndvi[i]

        t_dates = derive_dates_from_labels(seq_true, seq_doy, seq_ndvi)
        p_dates = derive_dates_from_labels(seq_pred, seq_doy, seq_ndvi)

        for ep in ["sos", "pos", "eos"]:
            t_val = t_dates[ep]
            p_val = p_dates[ep]

            # Only evaluate when ground truth date is defined
            if t_val is not None:
                if p_val is not None and (1 <= p_val <= 365):
                    err = abs(float(t_val) - float(p_val))
                else:
                    # G13 Finding 12: Missing or invalid predicted event penalized at 365.0 days
                    err = float(penalty_days)
                errors[ep].append(err)

    results = {}
    for ep in ["sos", "pos", "eos"]:
        err_list = errors[ep]
        results[f"{ep}_pen_mae"] = float(np.mean(err_list)) if len(err_list) > 0 else 0.0
        results[f"{ep}_n_true_defined"] = len(err_list)

    return results
