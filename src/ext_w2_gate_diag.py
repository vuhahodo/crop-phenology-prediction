"""src/ext_w2_gate_diag.py — Diagnostics on CBA-PhenoNet calendar gate and input DOY channels.

Job Reference: T-W2
Bound by: ops/tasks/T-W2.md, ops/tasks/COMMON_RULES.md
NO training is performed; evaluations only on existing checkpoints.

Analyses:
1. Gate statistics (CBA-PhenoNet, all 10 seeds):
   - Extract g(t) for 73 grid days.
   - Mean, SD over days, min, max, share within +-0.05 of mean, correlation with day,
     variation across days vs channels.
   - Generates results/tables/ext_W2_gate_stats.csv & results/figures/ext_W2_gate_curves.png.
2. Inference-time interventions on test set (399 seasons, 10 seeds):
   - (a) CBA-PhenoNet: gate_mean, gate_ones, gate_shuffled
   - (b) CBA-PhenoNet & Transformer: doy_zero, doy_shuffled, doy_shifted_30d
   - (c) transformer_calendar_gate & transformer_scalar_gate: corresponding gate interventions
   - Evaluates macro-F1, SOS/POS/EOS MAE under Protocol A (make_tables.py).
   - Generates results/tables/ext_W2_interventions.csv, ext_W2_interventions_per_seed.csv,
     and results/figures/ext_W2_interventions.png.
"""

from __future__ import annotations

import datetime
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.train import load_records
from src.data.dataset import NDVISequenceDataset, cyclical_doy
from src.b0c_save_preds import get_model
from src.make_tables import compute_metrics

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
TABLES_DIR = ROOT_DIR / "results" / "tables"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
MODELS_DIR = ROOT_DIR / "results" / "models_b0c"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helper: Extract Gate Values
# ---------------------------------------------------------------------------

def extract_gate_curve(model: nn.Module, layer_idx: int, grid_doy: np.ndarray) -> np.ndarray:
    """Extracts g(t) values across the grid_doy for a specific layer.
    Returns:
        g: (73,) float32 array
    """
    model.eval()
    doy_sin_cos = torch.from_numpy(cyclical_doy(grid_doy)).unsqueeze(0).float()  # (1, 73, 2)
    with torch.no_grad():
        gate_mod = model.layers[layer_idx].gate.gate
        g_val = gate_mod(doy_sin_cos).squeeze().cpu().numpy()
    return g_val


def compute_gate_statistics(seeds: list[int] = SEEDS) -> tuple[pd.DataFrame, dict]:
    """Computes comprehensive statistics for CBA-PhenoNet gate across all seeds and layers."""
    grid_doy = np.arange(1, 365, 5)  # 73 steps: 1, 6, 11, ..., 361
    T = len(grid_doy)

    records = []
    curves_dict = {0: {}, 1: {}, "mean": {}}

    for s in seeds:
        pt_path = MODELS_DIR / f"cba_phenonet_{s}.pt"
        if not pt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {pt_path}")

        m = get_model("cba_phenonet", in_channels=3)
        m.load_state_dict(torch.load(pt_path, map_location="cpu"))
        m.eval()

        g0 = extract_gate_curve(m, 0, grid_doy)
        g1 = extract_gate_curve(m, 1, grid_doy)
        gm = 0.5 * (g0 + g1)

        curves_dict[0][s] = g0
        curves_dict[1][s] = g1
        curves_dict["mean"][s] = gm

        for l_name, g_arr in [("layer_0", g0), ("layer_1", g1), ("layer_mean", gm)]:
            mean_val = float(np.mean(g_arr))
            sd_val = float(np.std(g_arr, ddof=1))
            min_val = float(np.min(g_arr))
            max_val = float(np.max(g_arr))
            range_val = max_val - min_val
            share_005 = float(np.mean(np.abs(g_arr - mean_val) <= 0.05))
            r_day, _ = pearsonr(g_arr, np.arange(1, T + 1))
            r_doy, _ = pearsonr(g_arr, grid_doy)

            records.append({
                "seed": s,
                "layer": l_name,
                "mean_g": mean_val,
                "sd_days": sd_val,
                "min_g": min_val,
                "max_g": max_val,
                "range_g": range_val,
                "share_within_0_05": share_005,
                "corr_with_day": float(r_day),
                "corr_with_doy": float(r_doy),
                "channel_sd": 0.0,  # Scalar gate is identical across all d_model channels
                "varies_more_over_days_than_channels": bool(sd_val > 0.0),
            })

    df_stats = pd.DataFrame(records)

    # Add summary rows (Mean and SD across seeds)
    summary_records = []
    for l_name in ["layer_0", "layer_1", "layer_mean"]:
        sub = df_stats[df_stats["layer"] == l_name]
        summary_records.append({
            "seed": "MEAN_SEEDS",
            "layer": l_name,
            "mean_g": float(sub["mean_g"].mean()),
            "sd_days": float(sub["sd_days"].mean()),
            "min_g": float(sub["min_g"].mean()),
            "max_g": float(sub["max_g"].mean()),
            "range_g": float(sub["range_g"].mean()),
            "share_within_0_05": float(sub["share_within_0_05"].mean()),
            "corr_with_day": float(sub["corr_with_day"].mean()),
            "corr_with_doy": float(sub["corr_with_doy"].mean()),
            "channel_sd": 0.0,
            "varies_more_over_days_than_channels": True,
        })
        summary_records.append({
            "seed": "SD_SEEDS",
            "layer": l_name,
            "mean_g": float(sub["mean_g"].std(ddof=1)),
            "sd_days": float(sub["sd_days"].std(ddof=1)),
            "min_g": float(sub["min_g"].std(ddof=1)),
            "max_g": float(sub["max_g"].std(ddof=1)),
            "range_g": float(sub["range_g"].std(ddof=1)),
            "share_within_0_05": float(sub["share_within_0_05"].std(ddof=1)),
            "corr_with_day": float(sub["corr_with_day"].std(ddof=1)),
            "corr_with_doy": float(sub["corr_with_doy"].std(ddof=1)),
            "channel_sd": 0.0,
            "varies_more_over_days_than_channels": True,
        })

    df_full = pd.concat([df_stats, pd.DataFrame(summary_records)], ignore_index=True)
    out_csv = TABLES_DIR / "ext_W2_gate_stats.csv"
    df_full.to_csv(out_csv, index=False)
    print(f"[OK] Saved gate statistics table: {out_csv}")

    return df_full, curves_dict


# ---------------------------------------------------------------------------
# Plot Gate Curves Figure (ext_W2_gate_curves.png)
# ---------------------------------------------------------------------------

def plot_gate_curves(curves_dict: dict, seeds: list[int] = SEEDS):
    """Plots g(t) across grid DOY for all 10 seeds and mean +- SD."""
    grid_doy = np.arange(1, 365, 5)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)

    titles = ["Layer 0 Gate $g_0(t)$", "Layer 1 Gate $g_1(t)$", "Layer Average $\\bar{g}(t)$"]
    keys = [0, 1, "mean"]

    for ax, title, k in zip(axes, titles, keys):
        data_matrix = np.array([curves_dict[k][s] for s in seeds])  # (10, 73)
        mean_curve = data_matrix.mean(axis=0)
        std_curve = data_matrix.std(axis=0, ddof=1)

        # Plot individual seeds
        for s in seeds:
            ax.plot(grid_doy, curves_dict[k][s], color="#94a3b8", alpha=0.6, linewidth=1.0, label=f"Seed {s}" if s == seeds[0] else None)

        # Plot mean +- std band
        ax.fill_between(grid_doy, mean_curve - std_curve, mean_curve + std_curve, color="#3b82f6", alpha=0.25, label="Mean $\\pm$ 1 SD")
        ax.plot(grid_doy, mean_curve, color="#1d4ed8", linewidth=2.5, label="Mean across 10 seeds")

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Day of Year (DOY)", fontsize=10)
        if ax == axes[0]:
            ax.set_ylabel("Gate Modulation Value $g(t)$", fontsize=10)
        ax.set_ylim(0.4, 1.0)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8)

    plt.suptitle("CBA-PhenoNet Calendar Gate Curves $g(t)$ across 10 Seeds (73-step DOY grid)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_fig = FIGURES_DIR / "ext_W2_gate_curves.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved gate curves figure: {out_fig}")


# ---------------------------------------------------------------------------
# Intervention Engine
# ---------------------------------------------------------------------------

def apply_gate_mean_hook(model: nn.Module) -> list:
    """Registers forward hook replacing g(t) with its time-mean for each layer."""
    handles = []
    if hasattr(model, "layers"):
        for layer in model.layers:
            if hasattr(layer, "gate") and hasattr(layer.gate, "gate"):
                def hook_fn(mod, inp, out):
                    # out is (batch, T, 1)
                    return out.mean(dim=1, keepdim=True).expand_as(out)
                h = layer.gate.gate.register_forward_hook(hook_fn)
                handles.append(h)
    return handles


def apply_gate_ones_hook(model: nn.Module) -> list:
    """Registers forward hook replacing g(t) with 1.0 (removing gate)."""
    handles = []
    if hasattr(model, "layers"):
        for layer in model.layers:
            if hasattr(layer, "gate"):
                # PhenologyGate (CBA-PhenoNet, TransformerCalendarGate)
                if hasattr(layer.gate, "gate"):
                    def hook_fn(mod, inp, out):
                        return torch.ones_like(out)
                    h = layer.gate.gate.register_forward_hook(hook_fn)
                    handles.append(h)
                # ScalarGate (TransformerScalarGate)
                elif hasattr(layer.gate, "val"):
                    def hook_fn_scalar(mod, inp, out):
                        # layer.gate forward is: return x * sigmoid(self.val)
                        # We return x unmodified
                        return inp[0]
                    h = layer.gate.register_forward_hook(hook_fn_scalar)
                    handles.append(h)
    return handles


def apply_gate_shuffled_hook(model: nn.Module, seed: int = 42) -> list:
    """Registers forward hook shuffling g(t) across days."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(73)
    handles = []
    if hasattr(model, "layers"):
        for layer in model.layers:
            if hasattr(layer, "gate") and hasattr(layer.gate, "gate"):
                def hook_fn(mod, inp, out):
                    return out[:, perm, :]
                h = layer.gate.gate.register_forward_hook(hook_fn)
                handles.append(h)
    return handles


def transform_inputs(X_orig: np.ndarray, doy_arr: np.ndarray, intervention: str, seed: int = 42) -> np.ndarray:
    """Transforms input tensor X according to specified DOY intervention."""
    X = X_orig.copy()
    N, T, C = X.shape

    if intervention == "doy_zero":
        X[:, :, 1:3] = 0.0

    elif intervention == "doy_shuffled":
        rng = np.random.RandomState(seed)
        for i in range(N):
            perm = rng.permutation(T)
            X[i, :, 1:3] = X[i, perm, 1:3]

    elif intervention == "doy_shifted_30d":
        shifted_doy = (doy_arr + 30 - 1) % 365 + 1
        for i in range(N):
            X[i, :, 1:3] = cyclical_doy(shifted_doy[i])

    return X


# ---------------------------------------------------------------------------
# Run All Interventions across Models & Seeds
# ---------------------------------------------------------------------------

def run_all_interventions(seeds: list[int] = SEEDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs all specified interventions across 10 seeds and computes metrics."""
    test_records = load_records("test")
    train_records = load_records("train")
    val_records = load_records("val")
    max_len = max(len(r.ndvi_smoothed) for r in train_records + val_records + test_records)
    test_ds = NDVISequenceDataset(test_records, max_len=max_len)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    # Collect ground-truth arrays
    all_x, all_y, all_mask = [], [], []
    for b in test_loader:
        all_x.append(b["x"].numpy())
        all_y.append(b["y"].numpy())
        all_mask.append(b["mask"].numpy())
    X_orig = np.concatenate(all_x)
    Y_true = np.concatenate(all_y)
    Mask = np.concatenate(all_mask)
    doy_arr = np.array([r.doy for r in test_records])
    ndvi_arr = np.array([r.ndvi_smoothed for r in test_records])

    data_payload_base = {
        "y_true": Y_true,
        "mask": Mask,
        "doy": doy_arr,
        "ndvi": ndvi_arr,
    }

    # Model and intervention configurations to evaluate
    model_configs = {
        "cba_phenonet": [
            "unmodified",
            "gate_mean",
            "gate_ones",
            "gate_shuffled",
            "doy_zero",
            "doy_shuffled",
            "doy_shifted_30d",
        ],
        "transformer": [
            "unmodified",
            "doy_zero",
            "doy_shuffled",
            "doy_shifted_30d",
        ],
        "transformer_calendar_gate": [
            "unmodified",
            "gate_mean",
            "gate_ones",
            "gate_shuffled",
            "doy_zero",
            "doy_shuffled",
            "doy_shifted_30d",
        ],
        "transformer_scalar_gate": [
            "unmodified",
            "gate_ones",
            "doy_zero",
            "doy_shuffled",
            "doy_shifted_30d",
        ],
        "transformer_cyclical_doy": [
            "unmodified",
            "doy_zero",
            "doy_shuffled",
            "doy_shifted_30d",
        ],
    }

    per_seed_results = []

    print("\n--- Running Interventions across Checkpoints ---")
    for m_name, interv_list in model_configs.items():
        print(f"Evaluating model: {m_name}...")
        for s in seeds:
            pt_path = MODELS_DIR / f"{m_name}_{s}.pt"
            if not pt_path.exists():
                print(f"[WARN] Checkpoint missing: {pt_path}")
                continue

            model = get_model(m_name, in_channels=3)
            model.load_state_dict(torch.load(pt_path, map_location="cpu"))
            model.eval()

            # First get unmodified baseline for this seed
            with torch.no_grad():
                logits_base = model(torch.from_numpy(X_orig))
                yp_base = logits_base.argmax(dim=-1).numpy()
            base_metrics = compute_metrics({**data_payload_base, "y_pred": yp_base})
            base_f1 = base_metrics["macro_f1"]
            base_sos = base_metrics["sos_mae"]
            base_pos = base_metrics["pos_mae"]
            base_eos = base_metrics["eos_mae"]

            for interv in interv_list:
                handles = []
                X_in = X_orig

                # Apply gate hook if required
                if interv == "gate_mean":
                    handles = apply_gate_mean_hook(model)
                elif interv == "gate_ones":
                    handles = apply_gate_ones_hook(model)
                elif interv == "gate_shuffled":
                    handles = apply_gate_shuffled_hook(model, seed=42)

                # Apply DOY transformation if required
                if interv in ["doy_zero", "doy_shuffled", "doy_shifted_30d"]:
                    X_in = transform_inputs(X_orig, doy_arr, interv, seed=42)

                with torch.no_grad():
                    logits = model(torch.from_numpy(X_in))
                    yp = logits.argmax(dim=-1).numpy()

                for h in handles:
                    h.remove()

                m_res = compute_metrics({**data_payload_base, "y_pred": yp})

                f1_val = m_res["macro_f1"]
                sos_val = m_res["sos_mae"]
                pos_val = m_res["pos_mae"]
                eos_val = m_res["eos_mae"]

                per_seed_results.append({
                    "model": m_name,
                    "seed": s,
                    "intervention": interv,
                    "macro_f1": f1_val,
                    "diff_macro_f1": f1_val - base_f1,
                    "sos_mae": sos_val,
                    "diff_sos_mae": sos_val - base_sos if pd.notna(sos_val) and pd.notna(base_sos) else np.nan,
                    "pos_mae": pos_val,
                    "diff_pos_mae": pos_val - base_pos if pd.notna(pos_val) and pd.notna(base_pos) else np.nan,
                    "eos_mae": eos_val,
                    "diff_eos_mae": eos_val - base_eos if pd.notna(eos_val) and pd.notna(base_eos) else np.nan,
                })

    df_per_seed = pd.DataFrame(per_seed_results)
    out_seed_csv = TABLES_DIR / "ext_W2_interventions_per_seed.csv"
    df_per_seed.to_csv(out_seed_csv, index=False)
    print(f"[OK] Saved per-seed interventions table: {out_seed_csv}")

    # Compute Aggregated Summary Table across 10 Seeds
    summary_rows = []
    for m_name, interv_list in model_configs.items():
        for interv in interv_list:
            sub = df_per_seed[(df_per_seed["model"] == m_name) & (df_per_seed["intervention"] == interv)]
            if len(sub) == 0:
                continue

            summary_rows.append({
                "model": m_name,
                "intervention": interv,
                "n_seeds": len(sub),
                "macro_f1_mean": float(sub["macro_f1"].mean()),
                "macro_f1_sd": float(sub["macro_f1"].std(ddof=1)),
                "diff_macro_f1_mean": float(sub["diff_macro_f1"].mean()),
                "diff_macro_f1_sd": float(sub["diff_macro_f1"].std(ddof=1)),
                "sos_mae_mean": float(sub["sos_mae"].mean()),
                "sos_mae_sd": float(sub["sos_mae"].std(ddof=1)),
                "diff_sos_mae_mean": float(sub["diff_sos_mae"].mean()),
                "pos_mae_mean": float(sub["pos_mae"].mean()),
                "pos_mae_sd": float(sub["pos_mae"].std(ddof=1)),
                "diff_pos_mae_mean": float(sub["diff_pos_mae"].mean()),
                "eos_mae_mean": float(sub["eos_mae"].mean()),
                "eos_mae_sd": float(sub["eos_mae"].std(ddof=1)),
                "diff_eos_mae_mean": float(sub["diff_eos_mae"].mean()),
            })

    df_summary = pd.DataFrame(summary_rows)
    out_summary_csv = TABLES_DIR / "ext_W2_interventions.csv"
    df_summary.to_csv(out_summary_csv, index=False)
    print(f"[OK] Saved aggregated interventions summary table: {out_summary_csv}")

    return df_summary, df_per_seed


# ---------------------------------------------------------------------------
# Plot Interventions Figure (ext_W2_interventions.png)
# ---------------------------------------------------------------------------

def plot_interventions_figure(df_summary: pd.DataFrame):
    """Plots visual summary of interventions: gate impact vs DOY channel impact."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    # Panel A: Gate Interventions on CBA-PhenoNet and TransformerCalendarGate
    ax1 = axes[0]
    gate_models = ["cba_phenonet", "transformer_calendar_gate", "transformer_scalar_gate"]
    gate_intervs = ["unmodified", "gate_mean", "gate_ones", "gate_shuffled"]

    model_colors = {
        "cba_phenonet": "#2563eb",
        "transformer_calendar_gate": "#059669",
        "transformer_scalar_gate": "#d97706",
    }
    model_labels = {
        "cba_phenonet": "CBA-PhenoNet",
        "transformer_calendar_gate": "Trans. CalendarGate",
        "transformer_scalar_gate": "Trans. ScalarGate",
    }

    x_indices = np.arange(len(gate_intervs))
    width = 0.25

    for idx, m in enumerate(gate_models):
        sub = df_summary[df_summary["model"] == m]
        means = []
        sds = []
        for gi in gate_intervs:
            r = sub[sub["intervention"] == gi]
            if len(r) > 0:
                means.append(r["macro_f1_mean"].values[0])
                sds.append(r["macro_f1_sd"].values[0])
            else:
                means.append(np.nan)
                sds.append(np.nan)

        offset = (idx - 1) * width
        ax1.bar(x_indices + offset, means, width, yerr=sds, capsize=4,
                color=model_colors[m], alpha=0.85, label=model_labels[m])

    ax1.set_xticks(x_indices)
    ax1.set_xticklabels(["Unmodified\n(Baseline)", "Gate Mean\n(Constant)", "Gate = 1\n(Removed)", "Gate\nShuffled"], fontsize=10)
    ax1.set_ylabel("Macro-F1 Score", fontsize=11)
    ax1.set_title("A. Calendar Gate Interventions\n(Gate Mean, Removal, Shuffling)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0.0, 1.0)
    ax1.axhline(0.9060, color="#dc2626", linestyle=":", linewidth=1.5, label="Standard Trans. (0.9060)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=9)

    # Panel B: DOY Channel Interventions (CBA-PhenoNet vs Standard Transformer)
    ax2 = axes[1]
    doy_models = ["cba_phenonet", "transformer", "transformer_calendar_gate"]
    doy_intervs = ["unmodified", "doy_zero", "doy_shuffled", "doy_shifted_30d"]

    doy_labels = {
        "cba_phenonet": "CBA-PhenoNet",
        "transformer": "Standard Transformer",
        "transformer_calendar_gate": "Trans. CalendarGate",
    }
    doy_colors = {
        "cba_phenonet": "#2563eb",
        "transformer": "#dc2626",
        "transformer_calendar_gate": "#059669",
    }

    x_indices2 = np.arange(len(doy_intervs))

    for idx, m in enumerate(doy_models):
        sub = df_summary[df_summary["model"] == m]
        means = []
        sds = []
        for di in doy_intervs:
            r = sub[sub["intervention"] == di]
            if len(r) > 0:
                means.append(r["macro_f1_mean"].values[0])
                sds.append(r["macro_f1_sd"].values[0])
            else:
                means.append(np.nan)
                sds.append(np.nan)

        offset = (idx - 1) * width
        ax2.bar(x_indices2 + offset, means, width, yerr=sds, capsize=4,
                color=doy_colors[m], alpha=0.85, label=doy_labels[m])

    ax2.set_xticks(x_indices2)
    ax2.set_xticklabels(["Unmodified\n(Baseline)", "DOY = 0\n(Zeroed)", "DOY Shuffled\n(Scrambled)", "DOY Shifted\n(+30 d)"], fontsize=10)
    ax2.set_title("B. Input DOY Channel Interventions\n(Zeroing, Shuffling, Calendar Shift)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=9)

    plt.suptitle("Diagnostics on Calendar Gate & DOY Features across 10 Seeds", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    out_fig = FIGURES_DIR / "ext_W2_interventions.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved interventions figure: {out_fig}")


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("T-W2: CBA-PHENONET CALENDAR GATE & DOY DIAGNOSTICS")
    print("=" * 70)

    # 1. Gate statistics
    df_gate_stats, curves_dict = compute_gate_statistics(SEEDS)
    plot_gate_curves(curves_dict, SEEDS)

    # 2. Interventions
    df_summary, df_per_seed = run_all_interventions(SEEDS)
    plot_interventions_figure(df_summary)

    print("\n[OK] T-W2 pipeline execution complete.")

if __name__ == "__main__":
    main()
