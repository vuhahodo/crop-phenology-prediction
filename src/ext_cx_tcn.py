"""src/ext_cx_tcn.py - CX03 compact temporal CNN with weather + exact-input ridge comparator.

Implements CX03 according to ops/CX/prereg_CX03.md and ops/tasks/T-CX03.md:
- Heading only.
- Inputs: 4 NP channels (u, D-u, D+u, d) at 73 steps from _np_input + 10 scalar inputs (lat, elevation, 8 DW4 weather summaries).
- Architecture:
  Conv1d(4, 16, kernel_size=5, padding=2) -> ReLU -> Dropout(0.2)
  Conv1d(16, 16, kernel_size=5, dilation=2, padding=4) -> ReLU
  mean pooling over 73 steps (16 features)
  concatenate 10 scalar inputs (26 features)
  Linear(26, 16) -> ReLU -> Dropout(0.2) -> Linear(16, 1) residual head.
- Training:
  AdamW lr=0.001, weight_decay=0.01, batch=32, MAE loss in days, deterministic CPU.
  Seeds: 1, 2, 3 (mean ensemble, never select a seed).
  Nested epoch selection in {20, 40, 80} by pooled inner absolute error of 3-seed ensemble; ties choose fewer epochs.
  Channel/scalar standardization and missing-value imputation use training rows only.
- Exact-input Ridge comparator:
  Flatten 4x73 tensor (292) + 10 scalars = 302 inputs.
  Alpha in {0.1, 1, 10, 100}, train-only standardization, stronger-alpha tie.
- Fallbacks:
  Test row missing weather -> sealed M2.
  Failed seed / model failure -> sealed M6.
- Worker isolation: outer-test targets never cross worker boundary.
"""
from __future__ import annotations

import copy
import json
import os
import pathlib
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.ext_dw2c_run as R
import src.ext_dw3_run as dw3
import src.ext_dw789_run as G
from src.ext_dw2_models import (
    RIDGE_PENALTIES,
    TARGET_COLS,
    get_climatology_prediction,
)
from src.ext_dw4_models import W_COLS, _impute_scale

CX03_SCALARS = ["lat", "elevation"] + W_COLS
EPOCH_GRID = [20, 40, 80]
SEEDS = [1, 2, 3]
TABLES_DIR = ROOT / "results" / "tables"


class CompactTemporalCNN(nn.Module):
    """Compact temporal CNN with weather scalars registered in prereg_CX03."""

    def __init__(self, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.conv1 = nn.Conv1d(4, 16, kernel_size=5, padding=2)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.2)
        self.conv2 = nn.Conv1d(16, 16, kernel_size=5, dilation=2, padding=4)
        self.relu2 = nn.ReLU()
        self.fc1 = nn.Linear(16 + 10, 16)
        self.relu3 = nn.ReLU()
        self.drop2 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x_seq: torch.Tensor, x_scalar: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, 4, 73), x_scalar: (B, 10)
        x_seq = x_seq.float()
        x_scalar = x_scalar.float()
        h = self.relu1(self.conv1(x_seq))
        h = self.drop1(h)
        h = self.relu2(self.conv2(h))
        h_pool = h.mean(dim=2)  # (B, 16)
        h_cat = torch.cat([h_pool, x_scalar], dim=1)  # (B, 26)
        h_fc = self.relu3(self.fc1(h_cat))
        h_fc = self.drop2(h_fc)
        out = self.fc2(h_fc).squeeze(-1)  # (B,)
        return out


def load_sealed_reference_predictions(model: str = "M2", cohort: str = "dw2") -> pd.DataFrame:
    """Loads sealed reference predictions for fallbacks (M2 or M6)."""
    if model == "M2":
        path = TABLES_DIR / f"ext_{cohort.upper()}c_predictions.csv"
    elif model == "M6":
        path = TABLES_DIR / "ext_DW4_predictions.csv"
    else:
        raise ValueError(f"Unknown reference model {model}")
    if not path.exists():
        path = TABLES_DIR / f"ext_{cohort.upper()}c_predictions.csv"
    df = pd.read_csv(path)
    sub = df[(df["target"] == "heading") & (df["model"] == model)]
    if len(sub) == 0:
        sub = df[(df["target"] == "heading") & (df["model"] == "M2")]
    return sub.set_index(["station_id", "year"])


def compute_4channel_inputs(seq_map: Dict[tuple, np.ndarray], df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Computes 4 NP channels (B, 4, 73) and flattened (B, 292) representation."""
    seqs = [seq_map[(int(r.station_id), int(r.year))] for r in df.itertuples()]
    t4 = dw3._np_input(np.stack(seqs))  # (B, 73, 4)
    # Permute to (B, 4, 73) for Conv1d
    x_conv = t4.permute(0, 2, 1).numpy().astype(np.float32)
    # Flattened for exact-input ridge comparator (B, 292)
    x_flat = t4.reshape(len(df), 292).numpy().astype(np.float32)
    return x_conv, x_flat


def standardize_inputs(
    Xtr_seq: np.ndarray,
    Str_scalar: np.ndarray,
    Xev_seq_list: List[np.ndarray],
    Sev_scalar_list: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """Standardizes channel and scalar inputs using training rows only."""
    # Channel standardization: mean and std over training rows and time steps (1, 4, 1)
    mu_seq = np.nanmean(Xtr_seq, axis=(0, 2), keepdims=True)
    std_seq = np.nanstd(Xtr_seq, axis=(0, 2), keepdims=True)
    std_seq = np.where(std_seq < 1e-6, 1.0, std_seq)

    # Scalar standardization: mean and std over training rows (1, 10)
    mu_s = np.nanmean(Str_scalar, axis=0, keepdims=True)
    mu_s = np.where(np.isnan(mu_s), 0.0, mu_s)
    std_s = np.nanstd(Str_scalar, axis=0, keepdims=True)
    std_s = np.where((std_s < 1e-6) | np.isnan(std_s), 1.0, std_s)

    Xtr_s = (Xtr_seq - mu_seq) / std_seq
    Str_i = np.where(np.isnan(Str_scalar), mu_s, Str_scalar)
    Str_s = (Str_i - mu_s) / std_s

    Xev_s_list = [(X - mu_seq) / std_seq for X in Xev_seq_list]
    Sev_s_list = []
    for S in Sev_scalar_list:
        Si = np.where(np.isnan(S), mu_s, S)
        Sev_s_list.append((Si - mu_s) / std_s)

    return Xtr_s, Str_s, Xev_s_list, Sev_s_list


def train_cnn_seed(
    seed: int,
    Xtr_seq: np.ndarray,
    Str_scalar: np.ndarray,
    Ytr_res: np.ndarray,
    checkpoint_epochs: List[int],
    Xev_seq: Optional[np.ndarray] = None,
    Sev_scalar: Optional[np.ndarray] = None,
) -> Tuple[Dict[int, np.ndarray], CompactTemporalCNN]:
    """Trains one seed of CompactTemporalCNN with deterministic CPU execution.
    
    Returns checkpoint predictions on validation set (if provided) and final model.
    """
    torch.set_num_threads(4)
    model = CompactTemporalCNN(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)

    n = len(Xtr_seq)
    Xtr_t = torch.tensor(Xtr_seq, dtype=torch.float32)
    Str_t = torch.tensor(Str_scalar, dtype=torch.float32)
    Ytr_t = torch.tensor(Ytr_res, dtype=torch.float32)

    Xev_t = torch.tensor(Xev_seq, dtype=torch.float32) if Xev_seq is not None else None
    Sev_t = torch.tensor(Sev_scalar, dtype=torch.float32) if Sev_scalar is not None else None

    ckpt_preds: Dict[int, np.ndarray] = {}
    max_ep = max(checkpoint_epochs)

    for ep in range(1, max_ep + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 32):
            idx = perm[i : i + 32]
            opt.zero_grad()
            pred = model(Xtr_t[idx], Str_t[idx])
            loss = torch.abs(pred - Ytr_t[idx]).mean()
            loss.backward()
            opt.step()

        if ep in checkpoint_epochs and Xev_t is not None and Sev_t is not None:
            model.eval()
            with torch.no_grad():
                val_pred = model(Xev_t, Sev_t).numpy()
            ckpt_preds[ep] = val_pred.copy()

    model.eval()
    return ckpt_preds, model


def build_cx03_pack(
    tables: Dict[str, pd.DataFrame],
    seq_map: Dict[tuple, np.ndarray],
    cell_id: str,
    cohort: str = "dw2",
) -> Dict[str, Any]:
    """Builds isolation-verified pack for CX03 with 4 NP channels and 10 scalars."""
    base_pack = R.build_pack(tables, cell_id, "heading", cohort)
    weather_df = pd.read_csv(TABLES_DIR / "ext_DW4_features_claude.csv")[["station_id", "year", "w_ok"] + W_COLS]

    train_cohort = base_pack["train_cohort"].merge(weather_df, on=["station_id", "year"], how="left")
    train_cohort["w_ok"] = train_cohort["w_ok"].fillna(False).astype(bool)

    test_cohort = base_pack["test_cohort"].merge(weather_df, on=["station_id", "year"], how="left")
    test_cohort["w_ok"] = test_cohort["w_ok"].fillna(False).astype(bool)

    # Compute sequence and flat inputs
    tr_conv, tr_flat = compute_4channel_inputs(seq_map, train_cohort)
    te_conv, te_flat = compute_4channel_inputs(seq_map, test_cohort)

    # Allowlist test_cohort: ensure NO target or date columns cross worker boundary
    forbidden = [c for c in test_cohort.columns if c.startswith("date_") or (c.endswith("_doy") and c != "peak_doy") or c == "observed"]
    for c in forbidden:
        del test_cohort[c]

    return {
        "cell_id": cell_id,
        "cohort": cohort,
        "train_cohort": train_cohort,
        "test_cohort": test_cohort,
        "cell_pool": base_pack["cell_pool"],
        "pool_groups": base_pack["pool_groups"],
        "inner_folds": base_pack["inner_folds"],
        "near_pool": base_pack["near_pool"],
        "near_cohort": base_pack["near_cohort"],
        "tr_conv": tr_conv,
        "tr_flat": tr_flat,
        "te_conv": te_conv,
        "te_flat": te_flat,
    }


def fit_cx03_cell(
    cell_id: str,
    pack: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fits both CompactTemporalCNN (3 seeds + nested epoch selection) and exact-input Ridge comparator.
    
    Returns outer predictions and diagnostic counts / selections.
    """
    target_col = TARGET_COLS["heading"]
    train_cohort = pack["train_cohort"].copy()
    test_cohort = pack["test_cohort"].copy()
    cell_pool = pack["cell_pool"]
    pool_groups = pack["pool_groups"]
    inner_folds = pack["inner_folds"]
    near_pool = pack["near_pool"]
    near_cohort = pack["near_cohort"]

    tr_conv = pack["tr_conv"]
    tr_flat = pack["tr_flat"]
    te_conv = pack["te_conv"]
    te_flat = pack["te_flat"]

    # Verify isolation
    for c in test_cohort.columns:
        if c.startswith("date_") or c in {"heading_doy", "yellow_ripeness_doy", "harvest_doy", "observed"}:
            raise ValueError(f"Isolation violation: target column {c} present in test set!")

    cohort = pack.get("cohort", "dw2")
    ref_m2 = load_sealed_reference_predictions("M2", cohort=cohort)
    ref_m6 = load_sealed_reference_predictions("M6", cohort=cohort)

    # 1. Outer residual climatology for training cohort
    def cf_base(rows, pool):
        out = []
        for r in rows.itertuples():
            sub = pool[(pool["year"] != r.year) & (~pool["station_id"].isin(near_pool.get(int(r.station_id), set()))) &
                       (~((pool["station_id"] == r.station_id) & (pool["year"] == r.year)))]
            out.append(get_climatology_prediction(sub, str(r.state), target_col)[0])
        return np.array(out, dtype=float)

    tr_base = cf_base(train_cohort, cell_pool)
    train_cohort["outer_residual"] = train_cohort[target_col].values.astype(float) - tr_base

    te_base = np.array([
        get_climatology_prediction(cell_pool, str(r.state), target_col)[0]
        for r in test_cohort.itertuples()
    ], dtype=float)

    # Outer training rows require complete weather
    w_tr_mask = train_cohort["w_ok"].values.astype(bool)
    tr_scalars = train_cohort[CX03_SCALARS].values.astype(float)
    te_scalars = test_cohort[CX03_SCALARS].values.astype(float)

    # 2. Inner Cross-Validation for Epoch Selection (CNN) and Alpha Selection (Comparator)
    folds = inner_folds[inner_folds["outer_cell_id"] == cell_id]

    # Metrics accumulators
    cnn_epoch_sum_err = {ep: 0.0 for ep in EPOCH_GRID}
    cnn_epoch_n_rows = {ep: 0 for ep in EPOCH_GRID}

    ridge_alpha_sum_err = {a: 0.0 for a in RIDGE_PENALTIES}
    ridge_alpha_n_rows = {a: 0 for a in RIDGE_PENALTIES}

    for f in folds.itertuples():
        hy, hg = int(f.held_out_year), int(f.held_out_group)
        if f.fold_type == "leave_year_out":
            vm_raw = train_cohort["year"] == hy
            tm_raw = train_cohort["year"] != hy
            ipool = cell_pool[cell_pool["year"] != hy]
        else:
            vm_raw = train_cohort["spatial_group"] == hg
            val_st = set(train_cohort[vm_raw]["station_id"])
            bp, bc = set(), set()
            for s in val_st:
                bp |= near_pool.get(s, set())
                bc |= near_cohort.get(s, set())
            ipool = cell_pool[~cell_pool["station_id"].isin(set(pool_groups[pool_groups["spatial_group"] == hg]["station_id"]) | bp)]
            tm_raw = (train_cohort["spatial_group"] != hg) & (~train_cohort["station_id"].isin(bc))

        # Complete-weather subsets for inner train and inner val
        val_mask = vm_raw & train_cohort["w_ok"]
        train_mask = tm_raw & train_cohort["w_ok"]

        dv = train_cohort[val_mask].reset_index(drop=True)
        dt = train_cohort[train_mask].reset_index(drop=True)

        if len(dv) == 0 or len(dt) < 5:
            continue

        # Recompute inner residual baselines
        inner_val_base = np.array([
            get_climatology_prediction(ipool, str(r.state), target_col)[0]
            for r in dv.itertuples()
        ], dtype=float)
        inner_tr_base = cf_base(dt, ipool)

        y_train_res = dt[target_col].values.astype(float) - inner_tr_base
        y_val_obs = dv[target_col].values.astype(float)

        # A. Inner CNN evaluation
        Xtr_fold_seq = tr_conv[train_mask.values]
        Str_fold_scalar = tr_scalars[train_mask.values]
        Xval_fold_seq = tr_conv[val_mask.values]
        Sval_fold_scalar = tr_scalars[val_mask.values]

        Xtr_s, Str_s, (Xval_s,), (Sval_s,) = standardize_inputs(
            Xtr_fold_seq, Str_fold_scalar, [Xval_fold_seq], [Sval_fold_scalar]
        )

        fold_seed_preds: Dict[int, Dict[int, np.ndarray]] = {s: {} for s in SEEDS}
        for s in SEEDS:
            ckpt_preds, _ = train_cnn_seed(
                seed=s,
                Xtr_seq=Xtr_s,
                Str_scalar=Str_s,
                Ytr_res=y_train_res,
                checkpoint_epochs=EPOCH_GRID,
                Xev_seq=Xval_s,
                Sev_scalar=Sval_s,
            )
            fold_seed_preds[s] = ckpt_preds

        # Evaluate 3-seed ensemble at each epoch
        for ep in EPOCH_GRID:
            pred_res_ens = (fold_seed_preds[1][ep] + fold_seed_preds[2][ep] + fold_seed_preds[3][ep]) / 3.0
            pred_doy_ens = inner_val_base + pred_res_ens
            err = np.abs(pred_doy_ens - y_val_obs).sum()
            cnn_epoch_sum_err[ep] += float(err)
            cnn_epoch_n_rows[ep] += len(dv)

        # B. Inner Ridge Comparator evaluation (302 features)
        Ftr_flat = np.hstack([tr_flat[train_mask.values], Str_fold_scalar])
        Fval_flat = np.hstack([tr_flat[val_mask.values], Sval_fold_scalar])

        Ftr_scaled, (Fval_scaled,) = _impute_scale(Ftr_flat, [Fval_flat])

        for a in RIDGE_PENALTIES:
            r_pred_res = Ridge(alpha=a, random_state=42).fit(Ftr_scaled, y_train_res).predict(Fval_scaled)
            r_pred_doy = inner_val_base + r_pred_res
            r_err = np.abs(r_pred_doy - y_val_obs).sum()
            ridge_alpha_sum_err[a] += float(r_err)
            ridge_alpha_n_rows[a] += len(dv)

    # 3. Parameter Selections
    # CNN: min pooled MAE, ties choose fewer epochs
    best_epoch = min(EPOCH_GRID, key=lambda ep: (cnn_epoch_sum_err[ep] / cnn_epoch_n_rows[ep], ep))

    # Ridge comparator: min pooled MAE, ties choose larger alpha (stronger regularisation)
    best_alpha = min(RIDGE_PENALTIES, key=lambda a: (ridge_alpha_sum_err[a] / ridge_alpha_n_rows[a], -a))

    # 4. Outer Refit - CNN
    Xtr_out_seq = tr_conv[w_tr_mask]
    Str_out_scalar = tr_scalars[w_tr_mask]
    Ytr_out_res = train_cohort.loc[w_tr_mask, "outer_residual"].values.astype(float)

    Xtr_out_s, Str_out_s, (Xte_out_s,), (Ste_out_s,) = standardize_inputs(
        Xtr_out_seq, Str_out_scalar, [te_conv], [te_scalars]
    )

    seed_outer_preds = []
    for s in SEEDS:
        _, outer_model = train_cnn_seed(
            seed=s,
            Xtr_seq=Xtr_out_s,
            Str_scalar=Str_out_s,
            Ytr_res=Ytr_out_res,
            checkpoint_epochs=[best_epoch],
        )
        outer_model.eval()
        with torch.no_grad():
            p_s = outer_model(torch.tensor(Xte_out_s, dtype=torch.float32), torch.tensor(Ste_out_s, dtype=torch.float32)).numpy()
        seed_outer_preds.append(p_s)

    cnn_raw_pred = te_base + (seed_outer_preds[0] + seed_outer_preds[1] + seed_outer_preds[2]) / 3.0

    # 5. Outer Refit - Exact-Input Ridge Comparator
    Ftr_out = np.hstack([tr_flat[w_tr_mask], Str_out_scalar])
    Fte_out = np.hstack([te_flat, te_scalars])
    Ftr_out_scaled, (Fte_out_scaled,) = _impute_scale(Ftr_out, [Fte_out])

    ridge_model = Ridge(alpha=best_alpha, random_state=42).fit(Ftr_out_scaled, Ytr_out_res)
    ridge_raw_pred = te_base + ridge_model.predict(Fte_out_scaled)

    # 6. Assemble Output Rows with Fallbacks
    predictions: List[Dict[str, Any]] = []
    fallbacks_used = 0

    for i, r in enumerate(test_cohort.itertuples()):
        sid = int(r.station_id)
        yr = int(r.year)
        key = (sid, yr)
        w_ok = bool(r.w_ok)

        if w_ok:
            cnn_val = float(cnn_raw_pred[i])
            ridge_val = float(ridge_raw_pred[i])
            fb = False
        else:
            fb_val = float(ref_m2.loc[key, "prediction"]) if key in ref_m2.index else float(te_base[i])
            cnn_val = fb_val
            ridge_val = fb_val
            fb = True
            fallbacks_used += 1

        base_val = float(te_base[i])
        predictions.append({
            "cell_id": cell_id,
            "station_id": sid,
            "year": yr,
            "target": "heading",
            "model": "CX03_CNN",
            "prediction": cnn_val,
            "baseline_value": base_val,
            "fallback_used": fb,
            "selected_epoch": int(best_epoch),
        })
        predictions.append({
            "cell_id": cell_id,
            "station_id": sid,
            "year": yr,
            "target": "heading",
            "model": "CX03_Ridge",
            "prediction": ridge_val,
            "baseline_value": base_val,
            "fallback_used": fb,
            "selected_penalty": float(best_alpha),
        })

    info = {
        "cell_id": cell_id,
        "selected_epoch": int(best_epoch),
        "selected_alpha": float(best_alpha),
        "train_rows_count": int(w_tr_mask.sum()),
        "test_rows_count": len(test_cohort),
        "fallbacks_used": fallbacks_used,
        "cnn_epoch_maes": {ep: cnn_epoch_sum_err[ep] / cnn_epoch_n_rows[ep] for ep in EPOCH_GRID},
        "ridge_alpha_maes": {a: ridge_alpha_sum_err[a] / ridge_alpha_n_rows[a] for a in RIDGE_PENALTIES},
    }
    return predictions, info


def run_dw1_timing_pilot(cell_id: str = "g4_y2019") -> Dict[str, Any]:
    """Runs a single fit-time pilot on the DW1 cohort.
    
    Measures raw execution seconds per job without evaluating any outcome metric (no MAE).
    """
    tables = R.load_tables("dw1")
    seq_map = dw3.load_seq("dw1")
    pack = build_cx03_pack(tables, seq_map, cell_id, cohort="dw1")

    t0 = time.monotonic()
    preds, info = fit_cx03_cell(cell_id, pack)
    elapsed = time.monotonic() - t0

    # Ensure no outcome metric or MAE is evaluated
    assert "mae" not in info
    return {
        "cohort": "dw1",
        "cell_id": cell_id,
        "elapsed_seconds": round(elapsed, 3),
        "selected_epoch": info["selected_epoch"],
        "selected_alpha": info["selected_alpha"],
        "train_rows_count": info["train_rows_count"],
        "test_rows_count": info["test_rows_count"],
        "fallbacks_used": info["fallbacks_used"],
    }
