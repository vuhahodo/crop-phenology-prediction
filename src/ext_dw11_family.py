"""src/ext_dw11_family.py — The three DW11 architectures on CX03 machinery.

Preregistration: ops/prereg_DW11.md
Task: ops/tasks/T-DW11.md

Architectures:
- DW11-T (Standard Transformer):
  Input projection to d=64, ordinal sinusoidal positional encoding,
  two encoder layers (4 heads, feed-forward 128, dropout 0.1), as the paper's
  Standard Transformer (src/models/transformer.py), no pretrained weights.
- DW11-C (CBA-style calendar-gated Transformer):
  Same encoder with the paper's day-of-year positional encoding and the
  per-layer phenology gate of src/models/cba_phenonet.py, day of year taken
  from the 73-step grid exactly as in that code; no pretrained weights.
- DW11-L (Bi-LSTM):
  The paper's recurrent baseline (src/models/bilstm.py, default hidden size 64,
  1 layer, bidirectional) with the common readout.

Common Readout:
Mean pooling over the 73 steps, concatenation with the ten scalars
(lat, elevation, 8 uncorrected DW4 weather features),
Linear(d+10, 16) -> ReLU -> Dropout(0.2) -> Linear(16, 1).
Where d=64 for DW11-T and DW11-C, and d=128 for DW11-L.

Training & Evaluation Machinery:
- Reuses CX03 components (standardization, inner folds, fallbacks to sealed M2 and M6).
- AdamW (lr=1e-3, weight_decay=0.01), batch 32, L1 loss in days, deterministic CPU.
- 3 seeds (1, 2, 3) averaged, never a selected seed.
- Checkpoint epoch in {20, 40, 80} chosen by pooled inner absolute error of 3-seed ensemble.
- Refit on all outer-training rows for the chosen epoch.
"""
from __future__ import annotations

import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.ext_dw2c_run as R
import src.ext_dw3_run as dw3
from src.ext_dw2_models import TARGET_COLS, get_climatology_prediction
from src.ext_cx_tcn import (
    CX03_SCALARS,
    EPOCH_GRID,
    SEEDS,
    TABLES_DIR,
    build_cx03_pack,
    load_sealed_reference_predictions,
    standardize_inputs,
)
from src.models.transformer import SinusoidalPositionalEncoding
from src.models.cba_phenonet import (
    DayOfYearPositionalEncoding,
    CBAPhenoNetLayer,
    PhenologyGate,
)
from src.data.breizhcrops_loader import DOY_GRID


# -----------------------------------------------------------------------------
# Architecture 1: DW11-T (Standard Transformer)
# -----------------------------------------------------------------------------
class DW11Transformer(nn.Module):
    """Standard Transformer architecture per prereg_DW11 Section 1."""

    def __init__(self, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.d_model = 64
        self.input_proj = nn.Linear(4, self.d_model)
        self.pos_enc = SinusoidalPositionalEncoding(self.d_model, max_len=512)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        # Common readout head: Linear(d+10, 16) -> ReLU -> Dropout(0.2) -> Linear(16, 1)
        self.fc1 = nn.Linear(self.d_model + 10, 16)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.2)
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x_seq: torch.Tensor, x_scalar: torch.Tensor) -> torch.Tensor:
        # Accepts x_seq as either (B, 4, 73) or (B, 73, 4)
        if x_seq.dim() == 3 and x_seq.size(1) == 4 and x_seq.size(2) == 73:
            x_seq = x_seq.transpose(1, 2)
        x_seq = x_seq.float()
        x_scalar = x_scalar.float()

        # Encoder pass
        h = self.encoder(self.pos_enc(self.input_proj(x_seq)))  # (B, 73, 64)
        # Common readout: mean pooling over 73 steps
        h_pool = h.mean(dim=1)  # (B, 64)
        h_cat = torch.cat([h_pool, x_scalar], dim=1)  # (B, 74)
        h_fc = self.drop(self.relu(self.fc1(h_cat)))  # (B, 16)
        out = self.fc2(h_fc).squeeze(-1)  # (B,)
        return out


# -----------------------------------------------------------------------------
# Architecture 2: DW11-C (CBA-style calendar-gated Transformer)
# -----------------------------------------------------------------------------
class DW11CBAPhenoNet(nn.Module):
    """CBA-style calendar-gated Transformer architecture per prereg_DW11 Section 1."""

    def __init__(self, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.d_model = 64
        self.input_proj = nn.Linear(4, self.d_model)
        self.pos_enc = DayOfYearPositionalEncoding(self.d_model)
        self.layers = nn.ModuleList([
            CBAPhenoNetLayer(
                d_model=self.d_model,
                nhead=4,
                dim_feedforward=128,
                dropout=0.1,
            )
            for _ in range(2)
        ])
        # Common readout head: Linear(d+10, 16) -> ReLU -> Dropout(0.2) -> Linear(16, 1)
        self.fc1 = nn.Linear(self.d_model + 10, 16)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.2)
        self.fc2 = nn.Linear(16, 1)

        # 73-step DOY grid derived from DOY_GRID (1, 6, 11, ..., 361) per paper's code
        radians = 2.0 * np.pi * DOY_GRID.astype(np.float32) / 365.0
        doy_sc = np.stack([np.sin(radians), np.cos(radians)], axis=-1)  # (73, 2)
        self.register_buffer("doy_sin_cos", torch.tensor(doy_sc, dtype=torch.float32).unsqueeze(0))

    def forward(self, x_seq: torch.Tensor, x_scalar: torch.Tensor) -> torch.Tensor:
        # Accepts x_seq as either (B, 4, 73) or (B, 73, 4)
        if x_seq.dim() == 3 and x_seq.size(1) == 4 and x_seq.size(2) == 73:
            x_seq = x_seq.transpose(1, 2)
        x_seq = x_seq.float()
        x_scalar = x_scalar.float()

        batch_size = x_seq.size(0)
        doy_sc = self.doy_sin_cos.expand(batch_size, -1, -1)  # (B, 73, 2)

        # Content projection + date-aware positional encoding
        h = self.input_proj(x_seq) + self.pos_enc(doy_sc)  # (B, 73, 64)
        # Gated Transformer layers
        for layer in self.layers:
            h = layer(h, doy_sc)

        # Common readout: mean pooling over 73 steps
        h_pool = h.mean(dim=1)  # (B, 64)
        h_cat = torch.cat([h_pool, x_scalar], dim=1)  # (B, 74)
        h_fc = self.drop(self.relu(self.fc1(h_cat)))  # (B, 16)
        out = self.fc2(h_fc).squeeze(-1)  # (B,)
        return out


# -----------------------------------------------------------------------------
# Architecture 3: DW11-L (Bi-LSTM)
# -----------------------------------------------------------------------------
class DW11BiLSTM(nn.Module):
    """Bi-LSTM architecture per prereg_DW11 Section 1."""

    def __init__(self, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.hidden_size = 64
        self.num_layers = 1
        self.rnn = nn.LSTM(
            input_size=4,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.0,
        )
        # Common readout head: Linear(d+10, 16) where d = hidden_size * 2 = 128
        self.fc1 = nn.Linear(self.hidden_size * 2 + 10, 16)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(0.2)
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x_seq: torch.Tensor, x_scalar: torch.Tensor) -> torch.Tensor:
        # Accepts x_seq as either (B, 4, 73) or (B, 73, 4)
        if x_seq.dim() == 3 and x_seq.size(1) == 4 and x_seq.size(2) == 73:
            x_seq = x_seq.transpose(1, 2)
        x_seq = x_seq.float()
        x_scalar = x_scalar.float()

        # Recurrent pass
        h, _ = self.rnn(x_seq)  # (B, 73, 128)
        # Common readout: mean pooling over 73 steps
        h_pool = h.mean(dim=1)  # (B, 128)
        h_cat = torch.cat([h_pool, x_scalar], dim=1)  # (B, 138)
        h_fc = self.drop(self.relu(self.fc1(h_cat)))  # (B, 16)
        out = self.fc2(h_fc).squeeze(-1)  # (B,)
        return out


def normalize_arch_name(arch: str) -> str:
    """Normalizes architecture identifier into canonical model name."""
    s = arch.strip().upper().replace("-", "_")
    if s in ("DW11_T", "T", "TRANSFORMER"):
        return "DW11_T"
    elif s in ("DW11_C", "C", "CBA", "CBA_PHENONET"):
        return "DW11_C"
    elif s in ("DW11_L", "L", "LSTM", "BILSTM"):
        return "DW11_L"
    else:
        raise ValueError(f"Unknown architecture '{arch}'. Must be DW11-T, DW11-C, or DW11-L.")


def create_dw11_model(arch: str, seed: int) -> nn.Module:
    """Factory creating an initialized model without pretrained weights."""
    canonical = normalize_arch_name(arch)
    if canonical == "DW11_T":
        return DW11Transformer(seed=seed)
    elif canonical == "DW11_C":
        return DW11CBAPhenoNet(seed=seed)
    elif canonical == "DW11_L":
        return DW11BiLSTM(seed=seed)
    else:
        raise ValueError(f"Unknown canonical architecture {canonical}")


# -----------------------------------------------------------------------------
# Training & Optimization Machinery
# -----------------------------------------------------------------------------
def train_dw11_seed(
    arch: str,
    seed: int,
    Xtr_seq: np.ndarray,
    Str_scalar: np.ndarray,
    Ytr_res: np.ndarray,
    checkpoint_epochs: List[int],
    Xev_seq: Optional[np.ndarray] = None,
    Sev_scalar: Optional[np.ndarray] = None,
) -> Tuple[Dict[int, np.ndarray], nn.Module]:
    """Trains one seed of a DW11 architecture with deterministic CPU execution.

    Parameters
    ----------
    arch : str
        Architecture identifier ("DW11_T", "DW11_C", "DW11_L").
    seed : int
        RNG seed for model weights and mini-batch shuffling.
    Xtr_seq : np.ndarray
        Training sequence inputs, shape (N, 4, 73) or (N, 73, 4).
    Str_scalar : np.ndarray
        Training scalar inputs, shape (N, 10).
    Ytr_res : np.ndarray
        Training residuals, shape (N,).
    checkpoint_epochs : List[int]
        Epochs at which validation predictions should be evaluated.
    Xev_seq : Optional[np.ndarray]
        Validation sequence inputs.
    Sev_scalar : Optional[np.ndarray]
        Validation scalar inputs.

    Returns
    -------
    Tuple[Dict[int, np.ndarray], nn.Module]
        Checkpoint predictions on validation set (if provided) and final fitted model.
    """
    torch.set_num_threads(4)
    model = create_dw11_model(arch, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)

    n = len(Xtr_seq)
    # Ensure inputs are (N, 73, 4) contiguous tensors for performance
    if Xtr_seq.ndim == 3 and Xtr_seq.shape[1] == 4 and Xtr_seq.shape[2] == 73:
        Xtr_arr = np.ascontiguousarray(np.transpose(Xtr_seq, (0, 2, 1)))
    else:
        Xtr_arr = np.ascontiguousarray(Xtr_seq)

    Xtr_t = torch.tensor(Xtr_arr, dtype=torch.float32)
    Str_t = torch.tensor(np.ascontiguousarray(Str_scalar), dtype=torch.float32)
    Ytr_t = torch.tensor(np.ascontiguousarray(Ytr_res), dtype=torch.float32)

    if Xev_seq is not None:
        if Xev_seq.ndim == 3 and Xev_seq.shape[1] == 4 and Xev_seq.shape[2] == 73:
            Xev_arr = np.ascontiguousarray(np.transpose(Xev_seq, (0, 2, 1)))
        else:
            Xev_arr = np.ascontiguousarray(Xev_seq)
        Xev_t = torch.tensor(Xev_arr, dtype=torch.float32)
    else:
        Xev_t = None

    Sev_t = torch.tensor(np.ascontiguousarray(Sev_scalar), dtype=torch.float32) if Sev_scalar is not None else None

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


# -----------------------------------------------------------------------------
# Outer Cell Fitting Machinery
# -----------------------------------------------------------------------------
def fit_dw11_cell(
    cell_id: str,
    pack: Dict[str, Any],
    arch: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fits one DW11 architecture (3 seeds + nested epoch selection in {20, 40, 80}).

    Reuses CX03 machinery: same fallbacks, same inner folds, same baseline construction.

    Parameters
    ----------
    cell_id : str
        Outer cell ID (e.g. "g4_y2019").
    pack : Dict[str, Any]
        Pack built via build_cx03_pack.
    arch : str
        Architecture identifier ("DW11_T", "DW11_C", or "DW11_L").

    Returns
    -------
    Tuple[List[Dict[str, Any]], Dict[str, Any]]
        Outer prediction rows and diagnostic metadata info dictionary.
    """
    model_name = normalize_arch_name(arch)
    target_col = TARGET_COLS["heading"]

    train_cohort = pack["train_cohort"].copy()
    test_cohort = pack["test_cohort"].copy()
    cell_pool = pack["cell_pool"]
    pool_groups = pack["pool_groups"]
    inner_folds = pack["inner_folds"]
    near_pool = pack["near_pool"]
    near_cohort = pack["near_cohort"]

    tr_conv = pack["tr_conv"]
    te_conv = pack["te_conv"]

    # Verify worker isolation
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
            sub = pool[
                (pool["year"] != r.year)
                & (~pool["station_id"].isin(near_pool.get(int(r.station_id), set())))
                & (~((pool["station_id"] == r.station_id) & (pool["year"] == r.year)))
            ]
            out.append(get_climatology_prediction(sub, str(r.state), target_col)[0])
        return np.array(out, dtype=float)

    tr_base = cf_base(train_cohort, cell_pool)
    train_cohort["outer_residual"] = train_cohort[target_col].values.astype(float) - tr_base

    te_base = np.array([
        get_climatology_prediction(cell_pool, str(r.state), target_col)[0]
        for r in test_cohort.itertuples()
    ], dtype=float)

    # Complete-weather mask and scalars
    w_tr_mask = train_cohort["w_ok"].values.astype(bool)
    tr_scalars = train_cohort[CX03_SCALARS].values.astype(float)
    te_scalars = test_cohort[CX03_SCALARS].values.astype(float)

    # 2. Inner Cross-Validation for Epoch Selection
    folds = inner_folds[inner_folds["outer_cell_id"] == cell_id]
    epoch_sum_err = {ep: 0.0 for ep in EPOCH_GRID}
    epoch_n_rows = {ep: 0 for ep in EPOCH_GRID}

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

        val_mask = vm_raw & train_cohort["w_ok"]
        train_mask = tm_raw & train_cohort["w_ok"]

        dv = train_cohort[val_mask].reset_index(drop=True)
        dt = train_cohort[train_mask].reset_index(drop=True)

        if len(dv) == 0 or len(dt) < 5:
            continue

        inner_val_base = np.array([
            get_climatology_prediction(ipool, str(r.state), target_col)[0]
            for r in dv.itertuples()
        ], dtype=float)
        inner_tr_base = cf_base(dt, ipool)

        y_train_res = dt[target_col].values.astype(float) - inner_tr_base
        y_val_obs = dv[target_col].values.astype(float)

        Xtr_fold_seq = tr_conv[train_mask.values]
        Str_fold_scalar = tr_scalars[train_mask.values]
        Xval_fold_seq = tr_conv[val_mask.values]
        Sval_fold_scalar = tr_scalars[val_mask.values]

        Xtr_s, Str_s, (Xval_s,), (Sval_s,) = standardize_inputs(
            Xtr_fold_seq, Str_fold_scalar, [Xval_fold_seq], [Sval_fold_scalar]
        )

        fold_seed_preds: Dict[int, Dict[int, np.ndarray]] = {s: {} for s in SEEDS}
        for s in SEEDS:
            try:
                ckpt_preds, _ = train_dw11_seed(
                    arch=model_name,
                    seed=s,
                    Xtr_seq=Xtr_s,
                    Str_scalar=Str_s,
                    Ytr_res=y_train_res,
                    checkpoint_epochs=EPOCH_GRID,
                    Xev_seq=Xval_s,
                    Sev_scalar=Sval_s,
                )
                fold_seed_preds[s] = ckpt_preds
            except Exception:
                # Seed failure fallback
                fb_preds = np.zeros(len(dv))
                for idx_v, rv in enumerate(dv.itertuples()):
                    k_v = (int(rv.station_id), int(rv.year))
                    fb_preds[idx_v] = float(ref_m6.loc[k_v, "prediction"]) if k_v in ref_m6.index else float(inner_val_base[idx_v])
                fold_seed_preds[s] = {ep: (fb_preds - inner_val_base) for ep in EPOCH_GRID}

        # Evaluate 3-seed ensemble at each epoch
        for ep in EPOCH_GRID:
            pred_res_ens = (fold_seed_preds[1][ep] + fold_seed_preds[2][ep] + fold_seed_preds[3][ep]) / 3.0
            pred_doy_ens = inner_val_base + pred_res_ens
            err = np.abs(pred_doy_ens - y_val_obs).sum()
            epoch_sum_err[ep] += float(err)
            epoch_n_rows[ep] += len(dv)

    # 3. Parameter Selection
    # min pooled MAE, ties choose fewer epochs
    best_epoch = min(EPOCH_GRID, key=lambda ep: (epoch_sum_err[ep] / epoch_n_rows[ep], ep))

    # 4. Outer Refit on outer training rows
    Xtr_out_seq = tr_conv[w_tr_mask]
    Str_out_scalar = tr_scalars[w_tr_mask]
    Ytr_out_res = train_cohort.loc[w_tr_mask, "outer_residual"].values.astype(float)

    Xtr_out_s, Str_out_s, (Xte_out_s,), (Ste_out_s,) = standardize_inputs(
        Xtr_out_seq, Str_out_scalar, [te_conv], [te_scalars]
    )

    seed_outer_preds = []
    seed_fallbacks = 0
    for s in SEEDS:
        try:
            _, outer_model = train_dw11_seed(
                arch=model_name,
                seed=s,
                Xtr_seq=Xtr_out_s,
                Str_scalar=Str_out_s,
                Ytr_res=Ytr_out_res,
                checkpoint_epochs=[best_epoch],
            )
            outer_model.eval()
            with torch.no_grad():
                # Pass standardized inputs
                if Xte_out_s.ndim == 3 and Xte_out_s.shape[1] == 4 and Xte_out_s.shape[2] == 73:
                    Xte_tensor = torch.tensor(np.ascontiguousarray(np.transpose(Xte_out_s, (0, 2, 1))), dtype=torch.float32)
                else:
                    Xte_tensor = torch.tensor(np.ascontiguousarray(Xte_out_s), dtype=torch.float32)
                Ste_tensor = torch.tensor(np.ascontiguousarray(Ste_out_s), dtype=torch.float32)
                p_s = outer_model(Xte_tensor, Ste_tensor).numpy()
            seed_outer_preds.append(p_s)
        except Exception:
            # Failed seed falls back to sealed M6
            seed_fallbacks += 1
            fb_s = np.zeros(len(test_cohort))
            for idx_t, rt in enumerate(test_cohort.itertuples()):
                k_t = (int(rt.station_id), int(rt.year))
                fb_s[idx_t] = float(ref_m6.loc[k_t, "prediction"]) if k_t in ref_m6.index else float(te_base[idx_t])
            seed_outer_preds.append(fb_s - te_base)

    raw_pred = te_base + (seed_outer_preds[0] + seed_outer_preds[1] + seed_outer_preds[2]) / 3.0

    # 5. Assemble Output Rows with Fallbacks
    predictions: List[Dict[str, Any]] = []
    fallbacks_used = seed_fallbacks

    for i, r in enumerate(test_cohort.itertuples()):
        sid = int(r.station_id)
        yr = int(r.year)
        key = (sid, yr)
        w_ok = bool(r.w_ok)

        if w_ok:
            pred_val = float(raw_pred[i])
            fb = False
        else:
            fb_val = float(ref_m2.loc[key, "prediction"]) if key in ref_m2.index else float(te_base[i])
            pred_val = fb_val
            fb = True
            fallbacks_used += 1

        base_val = float(te_base[i])
        predictions.append({
            "cell_id": cell_id,
            "station_id": sid,
            "year": yr,
            "target": "heading",
            "model": model_name,
            "prediction": pred_val,
            "baseline_value": base_val,
            "fallback_used": fb,
            "selected_epoch": int(best_epoch),
        })

    info = {
        "cell_id": cell_id,
        "arch": model_name,
        "selected_epoch": int(best_epoch),
        "train_rows_count": int(w_tr_mask.sum()),
        "test_rows_count": len(test_cohort),
        "fallbacks_used": fallbacks_used,
        "epoch_maes": {ep: epoch_sum_err[ep] / epoch_n_rows[ep] for ep in EPOCH_GRID},
    }
    return predictions, info


# -----------------------------------------------------------------------------
# Timing Pilot (DW1 cohort only, raw seconds, no outcome metric)
# -----------------------------------------------------------------------------
def run_dw11_timing_pilot(cell_id: str = "g4_y2019", arch: str = "DW11_T") -> Dict[str, Any]:
    """Runs a single fit-time pilot on the DW1 cohort.

    Measures raw execution seconds without computing or evaluating any outcome metric (no MAE).
    """
    tables = R.load_tables("dw1")
    seq_map = dw3.load_seq("dw1")
    pack = build_cx03_pack(tables, seq_map, cell_id, cohort="dw1")

    t0 = time.monotonic()
    preds, info = fit_dw11_cell(cell_id, pack, arch)
    elapsed = time.monotonic() - t0

    # Ensure no outcome metric or MAE is evaluated
    assert "mae" not in info
    return {
        "cohort": "dw1",
        "cell_id": cell_id,
        "arch": info["arch"],
        "elapsed_seconds": round(elapsed, 3),
        "selected_epoch": info["selected_epoch"],
        "train_rows_count": info["train_rows_count"],
        "test_rows_count": info["test_rows_count"],
        "fallbacks_used": info["fallbacks_used"],
    }
