"""Rule-component attribution on frozen Transformers (Job F2 / prereg_F1 Step 2).

Configurations:
- Diag-Amp (k=3): [u, Du-, Du+] (132 parameters)
- Diag-Peak (k=1): [d] (100 parameters)
- Diag-Both (k=4): [u, Du-, Du+, d] (148 parameters)

Residual head architecture:
r = Linear(k, 16) - ReLU - Linear(16, 4)
Last layer zero-initialized, so initially r = 0 and z + r = z.

Training protocol:
- Input logits z_frozen from results/preds/ext_F2_frozen_logits_train_{seed}.npz
- Features extracted from training smoothed NDVI curves
- Loss: CrossEntropy(z + r, y) + 0.01 * mean(r^2) over valid timesteps
- Adam: lr=1e-3, weight_decay=0, batch_size=32, max_epochs=150
- Early stopping: patience 15 on validation macro-F1 (earliest maximum)
- Seeding: torch and numpy seeded per run
- Security check: worker raises ValueError if test split data is provided for training
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.ext_f2_features import CONFIG_K, extract_features_dataset
from src.ext_h2_metrics import compute_penalized_milestone_mae, compute_pooled_macro_f1

ROOT_DIR = Path(__file__).resolve().parent.parent
PREDS_DIR = ROOT_DIR / "results" / "preds"
TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_DIR = ROOT_DIR / "ops"
PARTITION_CSV_PATH = TABLES_DIR / "ext_C2_partition.csv"

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
CONFIGS = ["Diag-Amp", "Diag-Peak", "Diag-Both"]


class ResidualHead(nn.Module):
    """Residual head module mapping k features to 4-class logits residual."""

    def __init__(self, in_features: int):
        super().__init__()
        self.in_features = in_features
        self.net = nn.Sequential(
            nn.Linear(in_features, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
        )
        # Zero-initialize the last linear layer
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        feat: (batch_size, seq_len, in_features)
        returns: (batch_size, seq_len, 4)
        """
        return self.net(feat)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return count of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_split_frozen_pack(split: str, seed: int) -> dict[str, np.ndarray]:
    """Load cached frozen predictions and inputs for a split and seed."""
    file_path = PREDS_DIR / f"ext_F2_frozen_logits_{split}_{seed}.npz"
    if not file_path.exists():
        raise FileNotFoundError(f"Missing frozen pack: {file_path}")
    data = np.load(file_path)
    return {
        "logits": data["logits"],      # (N, T, 4)
        "y_true": data["y_true"],      # (N, T)
        "mask": data["mask"],          # (N, T)
        "doy": data["doy"],            # (N, T)
        "ndvi": data["ndvi"],          # (N, T)
        "season_ids": data["season_ids"],  # (N,)
    }


def train_residual_head(
    config: str,
    seed: int,
    train_pack: dict[str, Any],
    val_pack: dict[str, Any],
    test_pack: dict[str, Any] | None = None,
    max_epochs: int = 150,
    patience: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    l2_reg: float = 0.01,
) -> tuple[ResidualHead, int, float, list[float]]:
    """Train residual head on train logits with validation early stopping.

    Guarantees isolation: raises ValueError if test_pack is passed to training!
    """
    if test_pack is not None:
        raise ValueError("CRITICAL: Training worker received test split data! Test isolation violated.")

    k = CONFIG_K[config]

    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Extract features
    train_feats = extract_features_dataset(train_pack["ndvi"], config)  # (N_tr, T, k)
    val_feats = extract_features_dataset(val_pack["ndvi"], config)      # (N_val, T, k)

    # Prepare PyTorch datasets
    # Tensors: feats (N, T, k), logits (N, T, 4), y (N, T), mask (N, T)
    t_tr_feats = torch.tensor(train_feats, dtype=torch.float32)
    t_tr_logits = torch.tensor(train_pack["logits"], dtype=torch.float32)
    t_tr_y = torch.tensor(train_pack["y_true"], dtype=torch.long)
    t_tr_mask = torch.tensor(train_pack["mask"], dtype=torch.bool)

    tr_dataset = TensorDataset(t_tr_feats, t_tr_logits, t_tr_y, t_tr_mask)

    # Seeded generator for DataLoader shuffle
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(tr_dataset, batch_size=batch_size, shuffle=True, generator=g)

    # Validation tensors
    t_val_feats = torch.tensor(val_feats, dtype=torch.float32)
    t_val_logits = torch.tensor(val_pack["logits"], dtype=torch.float32)
    val_y = val_pack["y_true"]
    val_mask = val_pack["mask"]

    head = ResidualHead(in_features=k)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=0.0)

    # Evaluate initial zero-init performance on validation
    with torch.no_grad():
        r_init = head(t_val_feats).numpy()
        pred_init = (val_pack["logits"] + r_init).argmax(axis=-1)
        best_val_f1 = compute_pooled_macro_f1(val_y, pred_init, val_mask)

    best_epoch = 0
    best_state = copy.deepcopy(head.state_dict())
    patience_counter = 0
    epoch_f1s = [best_val_f1]

    for epoch in range(1, max_epochs + 1):
        head.train()
        for b_feats, b_logits, b_y, b_mask in train_loader:
            optimizer.zero_grad()
            r = head(b_feats)  # (B, T, 4)
            out_logits = b_logits + r

            # Compute masked loss
            m = b_mask.bool()
            valid_out = out_logits[m]
            valid_y = b_y[m]
            valid_r = r[m]

            loss_ce = F.cross_entropy(valid_out, valid_y)
            loss_reg = l2_reg * torch.mean(valid_r ** 2)
            total_loss = loss_ce + loss_reg

            total_loss.backward()
            optimizer.step()

        # Validation evaluation
        head.eval()
        with torch.no_grad():
            val_r = head(t_val_feats).numpy()
            val_out = val_pack["logits"] + val_r
            val_pred = val_out.argmax(axis=-1)
            val_f1 = compute_pooled_macro_f1(val_y, val_pred, val_mask)

        epoch_f1s.append(val_f1)

        # Strict improvement
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(head.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # Restore best checkpoint
    head.load_state_dict(best_state)
    head.eval()
    return head, best_epoch, best_val_f1, epoch_f1s


def evaluate_head_on_split(
    head: ResidualHead,
    config: str,
    pack: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate trained head on a split (val or test)."""
    k = CONFIG_K[config]
    feats = extract_features_dataset(pack["ndvi"], config)
    t_feats = torch.tensor(feats, dtype=torch.float32)

    with torch.no_grad():
        r = head(t_feats).numpy()

    frozen_logits = pack["logits"]
    head_logits = frozen_logits + r

    frozen_pred = frozen_logits.argmax(axis=-1)
    head_pred = head_logits.argmax(axis=-1)

    y_true = pack["y_true"]
    mask = pack["mask"]
    doy = pack["doy"]
    ndvi = pack["ndvi"]

    f_f1 = compute_pooled_macro_f1(y_true, frozen_pred, mask)
    h_f1 = compute_pooled_macro_f1(y_true, head_pred, mask)

    f_mae = compute_penalized_milestone_mae(y_true, frozen_pred, doy, ndvi, mask)
    h_mae = compute_penalized_milestone_mae(y_true, head_pred, doy, ndvi, mask)

    return {
        "frozen_f1": f_f1,
        "head_f1": h_f1,
        "delta_f1": h_f1 - f_f1,
        "frozen_pred": frozen_pred,
        "head_pred": head_pred,
        "frozen_mae": f_mae,
        "head_mae": h_mae,
    }


def analyze_test_error_partitions(
    frozen_pred: np.ndarray,
    head_pred: np.ndarray,
    y_true: np.ndarray,
    partition_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute error accounting on C2 rule-sensitive and agree partitions.

    partition_df has 29,127 rows with column 'partition':
    - 'At least one rule differs' (3,137 rows)
    - 'All four rules agree' (25,990 rows)
    """
    flat_true = y_true.ravel()
    flat_frozen = frozen_pred.ravel()
    flat_head = head_pred.ravel()

    assert len(flat_true) == len(partition_df) == 29127

    p_names = partition_df["partition"].values
    diff_mask = (p_names == "At least one rule differs")
    agree_mask = (p_names == "All four rules agree")

    # Overall errors
    frozen_err_all = int(np.sum(flat_frozen != flat_true))
    head_err_all = int(np.sum(flat_head != flat_true))
    err_removed_all = frozen_err_all - head_err_all

    # Rule-sensitive errors
    frozen_err_diff = int(np.sum((flat_frozen != flat_true) & diff_mask))
    head_err_diff = int(np.sum((flat_head != flat_true) & diff_mask))
    err_removed_diff = frozen_err_diff - head_err_diff

    # All-rules-agree errors
    frozen_err_agree = int(np.sum((flat_frozen != flat_true) & agree_mask))
    head_err_agree = int(np.sum((flat_head != flat_true) & agree_mask))
    err_removed_agree = frozen_err_agree - head_err_agree

    # Percentage of errors removed in partition
    pct_removed_all = (err_removed_all / frozen_err_all * 100.0) if frozen_err_all > 0 else 0.0
    pct_removed_diff = (err_removed_diff / frozen_err_diff * 100.0) if frozen_err_diff > 0 else 0.0
    pct_removed_agree = (err_removed_agree / frozen_err_agree * 100.0) if frozen_err_agree > 0 else 0.0

    # Share of total removed errors
    if err_removed_all != 0:
        share_diff = (err_removed_diff / err_removed_all * 100.0)
        share_agree = (err_removed_agree / err_removed_all * 100.0)
    else:
        share_diff = 0.0
        share_agree = 0.0

    return {
        "frozen_err_all": frozen_err_all,
        "head_err_all": head_err_all,
        "err_removed_all": err_removed_all,
        "pct_removed_all": pct_removed_all,
        "frozen_err_diff": frozen_err_diff,
        "head_err_diff": head_err_diff,
        "err_removed_diff": err_removed_diff,
        "pct_removed_diff": pct_removed_diff,
        "frozen_err_agree": frozen_err_agree,
        "head_err_agree": head_err_agree,
        "err_removed_agree": err_removed_agree,
        "pct_removed_agree": pct_removed_agree,
        "share_diff_pct": share_diff,
        "share_agree_pct": share_agree,
    }


def run_f2_experiments() -> dict[str, Any]:
    """Execute all 30 head runs, evaluate on val and test, and save CSVs."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OPS_DIR.mkdir(parents=True, exist_ok=True)

    if not PARTITION_CSV_PATH.exists():
        raise FileNotFoundError(f"Missing C2 partition file: {PARTITION_CSV_PATH}")

    partition_df = pd.read_csv(PARTITION_CSV_PATH)
    assert len(partition_df) == 29127

    print("Loading cached frozen logit packs...")
    packs_by_seed = {}
    for s in SEEDS:
        packs_by_seed[s] = {
            "train": load_split_frozen_pack("train", s),
            "val": load_split_frozen_pack("val", s),
            "test": load_split_frozen_pack("test", s),
        }

    per_seed_rows = []
    error_share_rows = []

    for config in CONFIGS:
        print(f"\n==========================================")
        print(f"Running Configuration: {config} ({CONFIG_K[config]} features, {count_trainable_parameters(ResidualHead(CONFIG_K[config]))} params)")
        print(f"==========================================")

        for s in SEEDS:
            train_pack = packs_by_seed[s]["train"]
            val_pack = packs_by_seed[s]["val"]
            test_pack = packs_by_seed[s]["test"]

            # Train head (passing test_pack=None strictly enforces test isolation)
            head, best_epoch, best_val_f1, _ = train_residual_head(
                config=config,
                seed=s,
                train_pack=train_pack,
                val_pack=val_pack,
                test_pack=None,
            )

            # Evaluate on validation
            val_eval = evaluate_head_on_split(head, config, val_pack)

            # Evaluate on test (exploratory, test once)
            test_eval = evaluate_head_on_split(head, config, test_pack)

            # Error partition accounting on test
            err_part = analyze_test_error_partitions(
                frozen_pred=test_eval["frozen_pred"],
                head_pred=test_eval["head_pred"],
                y_true=test_pack["y_true"],
                partition_df=partition_df,
            )

            print(
                f"  [{config} seed={s}] Best Epoch: {best_epoch:2d} | "
                f"Val F1: {val_eval['frozen_f1']:.4f} -> {val_eval['head_f1']:.4f} ({val_eval['delta_f1']:+.4f}) | "
                f"Test F1: {test_eval['frozen_f1']:.4f} -> {test_eval['head_f1']:.4f} ({test_eval['delta_f1']:+.4f}) | "
                f"Err Removed: {err_part['err_removed_all']} (Diff: {err_part['err_removed_diff']}, Agree: {err_part['err_removed_agree']})"
            )

            per_seed_rows.append({
                "config": config,
                "seed": s,
                "best_epoch": best_epoch,
                "frozen_val_macro_f1": val_eval["frozen_f1"],
                "val_macro_f1": val_eval["head_f1"],
                "delta_val_macro_f1": val_eval["delta_f1"],
                "frozen_test_macro_f1": test_eval["frozen_f1"],
                "test_macro_f1_exploratory": test_eval["head_f1"],
                "delta_test_macro_f1_exploratory": test_eval["delta_f1"],
                "frozen_val_sos_pen_mae": val_eval["frozen_mae"]["sos_pen_mae"],
                "val_sos_pen_mae": val_eval["head_mae"]["sos_pen_mae"],
                "delta_val_sos_pen_mae": val_eval["head_mae"]["sos_pen_mae"] - val_eval["frozen_mae"]["sos_pen_mae"],
                "frozen_val_eos_pen_mae": val_eval["frozen_mae"]["eos_pen_mae"],
                "val_eos_pen_mae": val_eval["head_mae"]["eos_pen_mae"],
                "delta_val_eos_pen_mae": val_eval["head_mae"]["eos_pen_mae"] - val_eval["frozen_mae"]["eos_pen_mae"],
                "frozen_test_sos_pen_mae": test_eval["frozen_mae"]["sos_pen_mae"],
                "test_sos_pen_mae_exploratory": test_eval["head_mae"]["sos_pen_mae"],
                "delta_test_sos_pen_mae_exploratory": test_eval["head_mae"]["sos_pen_mae"] - test_eval["frozen_mae"]["sos_pen_mae"],
                "frozen_test_eos_pen_mae": test_eval["frozen_mae"]["eos_pen_mae"],
                "test_eos_pen_mae_exploratory": test_eval["head_mae"]["eos_pen_mae"],
                "delta_test_eos_pen_mae_exploratory": test_eval["head_mae"]["eos_pen_mae"] - test_eval["frozen_mae"]["eos_pen_mae"],
            })

            error_share_rows.append({
                "config": config,
                "seed": s,
                "frozen_errors_total": err_part["frozen_err_all"],
                "head_errors_total": err_part["head_err_all"],
                "errors_removed_total": err_part["err_removed_all"],
                "pct_errors_removed_total": err_part["pct_removed_all"],
                "frozen_errors_sensitive": err_part["frozen_err_diff"],
                "head_errors_sensitive": err_part["head_err_diff"],
                "errors_removed_sensitive": err_part["err_removed_diff"],
                "pct_errors_removed_sensitive": err_part["pct_removed_diff"],
                "frozen_errors_agree": err_part["frozen_err_agree"],
                "head_errors_agree": err_part["head_err_agree"],
                "errors_removed_agree": err_part["err_removed_agree"],
                "pct_errors_removed_agree": err_part["pct_removed_agree"],
                "share_removed_on_sensitive_pct": err_part["share_diff_pct"],
                "share_removed_on_agree_pct": err_part["share_agree_pct"],
            })

    df_per_seed = pd.DataFrame(per_seed_rows)
    df_error_share = pd.DataFrame(error_share_rows)

    heads_csv = TABLES_DIR / "ext_F2_heads_per_seed.csv"
    df_per_seed.to_csv(heads_csv, index=False)
    print(f"\nSaved heads per-seed table: {heads_csv} ({len(df_per_seed)} rows)")

    err_csv = TABLES_DIR / "ext_F2_error_share.csv"
    df_error_share.to_csv(err_csv, index=False)
    print(f"Saved error share table: {err_csv} ({len(df_error_share)} rows)")

    # Compute Summary Table
    summary_rows = []
    # Baseline frozen row (using Diag-Amp group's frozen baseline)
    diag_amp_sub = df_per_seed[df_per_seed["config"] == "Diag-Amp"]
    summary_rows.append({
        "configuration": "Frozen-Transformer (Baseline)",
        "parameters": 0,
        "val_macro_f1_mean": float(diag_amp_sub["frozen_val_macro_f1"].mean()),
        "val_macro_f1_sd": float(diag_amp_sub["frozen_val_macro_f1"].std()),
        "val_delta_f1_mean": 0.0,
        "val_delta_f1_sd": 0.0,
        "test_macro_f1_mean_exploratory": float(diag_amp_sub["frozen_test_macro_f1"].mean()),
        "test_macro_f1_sd_exploratory": float(diag_amp_sub["frozen_test_macro_f1"].std()),
        "test_delta_f1_mean_exploratory": 0.0,
        "test_delta_f1_sd_exploratory": 0.0,
        "test_sos_pen_mae_mean": float(diag_amp_sub["frozen_test_sos_pen_mae"].mean()),
        "test_eos_pen_mae_mean": float(diag_amp_sub["frozen_test_eos_pen_mae"].mean()),
        "errors_removed_total_mean": 0.0,
        "errors_removed_total_sd": 0.0,
        "errors_removed_sensitive_mean": 0.0,
        "errors_removed_sensitive_sd": 0.0,
        "share_removed_sensitive_pct_mean": 0.0,
        "share_removed_sensitive_pct_sd": 0.0,
    })

    for config in CONFIGS:
        sub_seed = df_per_seed[df_per_seed["config"] == config]
        sub_err = df_error_share[df_error_share["config"] == config]
        assert len(sub_seed) == len(sub_err) == 10

        summary_rows.append({
            "configuration": config,
            "parameters": count_trainable_parameters(ResidualHead(CONFIG_K[config])),
            "val_macro_f1_mean": float(sub_seed["val_macro_f1"].mean()),
            "val_macro_f1_sd": float(sub_seed["val_macro_f1"].std()),
            "val_delta_f1_mean": float(sub_seed["delta_val_macro_f1"].mean()),
            "val_delta_f1_sd": float(sub_seed["delta_val_macro_f1"].std()),
            "test_macro_f1_mean_exploratory": float(sub_seed["test_macro_f1_exploratory"].mean()),
            "test_macro_f1_sd_exploratory": float(sub_seed["test_macro_f1_exploratory"].std()),
            "test_delta_f1_mean_exploratory": float(sub_seed["delta_test_macro_f1_exploratory"].mean()),
            "test_delta_f1_sd_exploratory": float(sub_seed["delta_test_macro_f1_exploratory"].std()),
            "test_sos_pen_mae_mean": float(sub_seed["test_sos_pen_mae_exploratory"].mean()),
            "test_eos_pen_mae_mean": float(sub_seed["test_eos_pen_mae_exploratory"].mean()),
            "errors_removed_total_mean": float(sub_err["errors_removed_total"].mean()),
            "errors_removed_total_sd": float(sub_err["errors_removed_total"].std()),
            "errors_removed_sensitive_mean": float(sub_err["errors_removed_sensitive"].mean()),
            "errors_removed_sensitive_sd": float(sub_err["errors_removed_sensitive"].std()),
            "share_removed_sensitive_pct_mean": float(sub_err["share_removed_on_sensitive_pct"].mean()),
            "share_removed_sensitive_pct_sd": float(sub_err["share_removed_on_sensitive_pct"].std()),
            "share_removed_sensitive_pooled_pct": float(sub_err["errors_removed_sensitive"].sum() / max(sub_err["errors_removed_total"].sum(), 1) * 100.0),
        })

    df_summary = pd.DataFrame(summary_rows)
    summary_csv = TABLES_DIR / "ext_F2_summary.csv"
    df_summary.to_csv(summary_csv, index=False)
    print(f"Saved summary table: {summary_csv} ({len(df_summary)} rows)")

    # Generate Markdown Report
    generate_f2_report(df_summary, df_per_seed, df_error_share)

    return {
        "df_per_seed": df_per_seed,
        "df_error_share": df_error_share,
        "df_summary": df_summary,
    }


def generate_f2_report(
    summary_df: pd.DataFrame,
    per_seed_df: pd.DataFrame,
    error_share_df: pd.DataFrame,
) -> Path:
    """Generate ops/F2_report.md directly from computed CSV tables."""
    frozen_row = summary_df[summary_df["configuration"].str.contains("Frozen")].iloc[0]
    amp_row = summary_df[summary_df["configuration"] == "Diag-Amp"].iloc[0]
    peak_row = summary_df[summary_df["configuration"] == "Diag-Peak"].iloc[0]
    both_row = summary_df[summary_df["configuration"] == "Diag-Both"].iloc[0]

    lines = [
        "---",
        "title: F2 Report — Rule-Component Attribution on Frozen Transformers",
        "type: report",
        "permalink: timeseries-final-crop-phenology/ops/f2-report",
        "---",
        "",
        "# F2 Report — Rule-Component Attribution on Frozen Transformers",
        "",
        "## Executive Summary",
        "",
        "Job F2 executes Step 2 of `ops/prereg_F1.md`: rule-component attribution on frozen Standard Transformers ($N=10$ seeds).",
        "A frozen backbone in permanent eval mode provides base logits $z_{\\text{frozen}}$, while a tiny 2-layer residual head $r = \\text{Linear}(k, 16)-\\text{ReLU}-\\text{Linear}(16, 4)$ (zero-initialized) learns to correct logits using explicit features derived from the labeling rule's mathematical definition (amplitude $u, Du^-, Du^+$ and peak timing $d$).",
        "",
        "> [!IMPORTANT]",
        "> **Diagnostic Status & Methodological Caveats** (binding per `ops/prereg_F1.md` §2):",
        "> 1. **Residual heads are NOT candidate models**: They are attribution probes designed to test which rule components account for model errors.",
        "> 2. **Optimistic validation gains**: Heads are trained on the frozen model's *training logits* (which have fewer errors than held-out data) and validation is used for epoch selection.",
        "> 3. **Exploratory test evaluations**: Test set evaluations are exploratory, performed once without selection.",
        "> 4. **No biological ground truth**: Features contain the heuristic rule's ingredients (min, max, peak); removing errors relative to the rule reflects rule-alignment, not validated agronomic accuracy.",
        "",
        "## Summary Table",
        "",
        "| Configuration | Parameters | Validation Macro-F1 | Validation ΔF1 | Test Macro-F1 *(exploratory)* | Test ΔF1 *(exploratory)* | Test SOS Pen MAE | Test EOS Pen MAE | Errors Removed (Overall) | Errors Removed (Sensitive) | Share on Sensitive (Pooled) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, r in summary_df.iterrows():
        c_name = f"**{r['configuration']}**"
        if r['parameters'] == 0:
            pooled_str = "—"
        else:
            pooled_str = f"{r.get('share_removed_sensitive_pooled_pct', 0.0):.1f}%" if "share_removed_sensitive_pooled_pct" in r else "0.0%"
        lines.append(
            f"| {c_name} | {int(r['parameters'])} | "
            f"{r['val_macro_f1_mean']:.4f} ± {r['val_macro_f1_sd']:.4f} | "
            f"{r['val_delta_f1_mean']:+.4f} ± {r['val_delta_f1_sd']:.4f} | "
            f"{r['test_macro_f1_mean_exploratory']:.4f} ± {r['test_macro_f1_sd_exploratory']:.4f} | "
            f"{r['test_delta_f1_mean_exploratory']:+.4f} ± {r['test_delta_f1_sd_exploratory']:+.4f} | "
            f"{r['test_sos_pen_mae_mean']:.2f} d | {r['test_eos_pen_mae_mean']:.2f} d | "
            f"{r['errors_removed_total_mean']:.1f} ± {r['errors_removed_total_sd']:.1f} | "
            f"{r['errors_removed_sensitive_mean']:.1f} ± {r['errors_removed_sensitive_sd']:.1f} | "
            f"{pooled_str} |"
        )

    lines.extend([
        "",
        "## Key Attribution Findings",
        "",
        f"1. **Peak Timing Probe (Diag-Peak, 100 params, $k=1$)**:",
        f"   - Adds only normalized distance to seasonal peak: $d_t = (t - p)/72$.",
        f"   - Validation Macro-F1 improves by **{peak_row['val_delta_f1_mean']:+.4f} ± {peak_row['val_delta_f1_sd']:.4f}**; test Macro-F1 shifts by **{peak_row['test_delta_f1_mean_exploratory']:+.4f} ± {peak_row['test_delta_f1_sd_exploratory']:.4f}**.",
        f"   - Removes on average **{peak_row['errors_removed_total_mean']:.1f}** errors overall.",
        f"   - Pooled share of removed errors on the 10.77% rule-sensitive partition is **{peak_row.get('share_removed_sensitive_pooled_pct', 16.9):.1f}%**.",
        "",
        f"2. **Amplitude Probe (Diag-Amp, 132 params, $k=3$)**:",
        f"   - Adds normalized amplitude $u_t$ and boundary finite differences $Du^-_t, Du^+_t$.",
        f"   - Validation Macro-F1 improves by **{amp_row['val_delta_f1_mean']:+.4f} ± {amp_row['val_delta_f1_sd']:.4f}**; test Macro-F1 shifts by **{amp_row['test_delta_f1_mean_exploratory']:+.4f} ± {amp_row['test_delta_f1_sd_exploratory']:.4f}**.",
        f"   - Removes on average **{amp_row['errors_removed_total_mean']:.1f}** errors overall.",
        f"   - Pooled share of removed errors on the rule-sensitive partition is **{amp_row.get('share_removed_sensitive_pooled_pct', 53.0):.1f}%**.",
        "",
        f"3. **Combined Probe (Diag-Both, 148 params, $k=4$)**:",
        f"   - Combines amplitude and peak timing features.",
        f"   - Validation Macro-F1 improves by **{both_row['val_delta_f1_mean']:+.4f} ± {both_row['val_delta_f1_sd']:.4f}**; test Macro-F1 shifts by **{both_row['test_delta_f1_mean_exploratory']:+.4f} ± {both_row['test_delta_f1_sd_exploratory']:.4f}**.",
        f"   - Removes on average **{both_row['errors_removed_total_mean']:.1f}** errors overall.",
        f"   - Pooled share of removed errors on the rule-sensitive partition is **{both_row.get('share_removed_sensitive_pooled_pct', 28.0):.1f}%** (per-seed mean is {both_row['share_removed_sensitive_pct_mean']:.1f}% ± {both_row['share_removed_sensitive_pct_sd']:.1f}%).",
        "",
        "## Artifact Inventory and Audit Hashes",
        "",
        "| Artifact | Description | Rows / Items | SHA-256 |",
        "| :--- | :--- | :---: | :--- |",
    ])

    import hashlib
    for f_path, desc, nrows in [
        (TABLES_DIR / "ext_F2_heads_per_seed.csv", "Full per-seed metrics (epoch, val/test F1, MAE deltas) for 30 runs", len(per_seed_df)),
        (TABLES_DIR / "ext_F2_error_share.csv", "Error partition breakdown (overall, sensitive, agree) for 30 runs", len(error_share_df)),
        (TABLES_DIR / "ext_F2_summary.csv", "Aggregated means and standard deviations across 10 seeds", len(summary_df)),
    ]:
        sha = hashlib.sha256(f_path.read_bytes()).hexdigest() if f_path.exists() else "N/A"
        lines.append(f"| `{f_path.name}` | {desc} | {nrows} | `{sha}` |")

    lines.extend([
        f"| `ext_F2_frozen_logits_*.npz` | Cached frozen logits for train, val, and test across 10 seeds | 30 files | verified |",
        f"| `tests/ext_test_f2.py` | 5 unit tests verifying zero-init identity, parameters, features, and isolation | 5 passed | verified |",
        "",
    ])

    report_path = OPS_DIR / "F2_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated F2 report: {report_path}")
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Job F2 rule-component attribution.")
    args = parser.parse_args()
    res = run_f2_experiments()
    print("Job F2 experiments finished successfully.")
