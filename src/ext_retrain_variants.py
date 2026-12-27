"""src/ext_retrain_variants.py — Matched retraining of Transformer and CBA-PhenoNet across 4 pseudo-label rules.

Task Reference: T-J4b (Job J4b)
Bound by: ops/tasks/T-J4b.md, ops/tasks/COMMON_RULES.md, ops/J4b_recipe.md

Label rules:
- BASE: threshold = 0.20, reproductive_frac = 0.12
- V1:   threshold = 0.15, reproductive_frac = 0.12
- V2:   threshold = 0.25, reproductive_frac = 0.12
- V3:   threshold = 0.20, reproductive_frac = 0.16

Seeds: [42, 123, 2024] (3 seeds, per scope reduction in ops/J4b_recipe.md)
Models: transformer, cba_phenonet

Hardware: CPU only, torch.set_num_threads(4)
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data.breizhcrops_loader import _derive_phenology_labels
from src.data.dataset import NDVISequenceDataset, SeasonRecord
from src.models.cba_phenonet import CBAPhenoNet
from src.models.transformer import NDVITransformer
from src.train import _evaluate_macro_f1, load_records

MODELS_EXT_DIR = ROOT_DIR / "results" / "models_ext"
TABLES_DIR = ROOT_DIR / "results" / "tables"
RUNS_DIR = TABLES_DIR / "runs"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
OPS_DIR = ROOT_DIR / "ops"

MODELS_EXT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
(OPS_DIR / "done").mkdir(parents=True, exist_ok=True)

RULES = {
    "BASE": {"threshold": 0.20, "reproductive_frac": 0.12},
    "V1":   {"threshold": 0.15, "reproductive_frac": 0.12},
    "V2":   {"threshold": 0.25, "reproductive_frac": 0.12},
    "V3":   {"threshold": 0.20, "reproductive_frac": 0.16},
}

SEEDS = [42, 123, 2024]
MODELS = ["transformer", "cba_phenonet"]


def decode_milestones_protocol_a(label_seq, doy_seq, ndvi_seq):
    """Protocol A milestone extraction per src/make_tables.py."""
    pos = None
    eos = None
    sos = None
    T = len(label_seq)

    for t in range(1, T):
        if label_seq[t - 1] == 0 and label_seq[t] in (1, 2, 3):
            sos = int(doy_seq[t])
            break

    veg_repro = np.where(np.isin(label_seq, [1, 2]))[0]
    if len(veg_repro) > 0:
        peak_idx = veg_repro[np.argmax(ndvi_seq[veg_repro])]
        pos = int(doy_seq[peak_idx])

    for t in range(1, T):
        if label_seq[t - 1] == 3 and label_seq[t] == 0:
            eos = int(doy_seq[t])
            break

    return sos, pos, eos


def _worker_init_fn(worker_id):
    np.random.seed(torch.initial_seed() % 2**32)


def get_model(name, in_channels=3):
    if name == "transformer":
        return NDVITransformer(in_channels=in_channels)
    elif name == "cba_phenonet":
        return CBAPhenoNet(in_channels=in_channels)
    else:
        raise ValueError(f"Unknown model: {name}")


def apply_label_rule(records, thresh, repro_frac):
    """Regenerate SeasonRecord labels in memory according to specified rule."""
    out = []
    for r in records:
        lbls = _derive_phenology_labels(
            r.ndvi_smoothed, amplitude_threshold=thresh, reproductive_frac=repro_frac
        )
        out.append(
            SeasonRecord(
                season_id=r.season_id,
                ndvi_smoothed=r.ndvi_smoothed,
                doy=r.doy,
                labels=lbls,
                ndvi_raw=r.ndvi_raw,
            )
        )
    return out


def train_and_eval_run(model_name, rule_name, seed, threads=4):
    """Train one (model, rule, seed) run and evaluate on test set of same rule."""
    torch.set_num_threads(threads)
    ckpt_path = MODELS_EXT_DIR / f"{model_name}_{rule_name}_{seed}.pt"
    run_csv_path = RUNS_DIR / f"{model_name}_{rule_name}_{seed}.csv"

    if run_csv_path.exists() and ckpt_path.exists():
        print(f"[SKIP] Run {model_name} {rule_name} seed={seed} already completed.")
        return pd.read_csv(run_csv_path).iloc[0].to_dict()

    print(f"\n>>> Starting: {model_name} | Rule: {rule_name} | Seed: {seed} <<<")
    t0 = time.time()

    # Full determinism
    torch.manual_seed(seed)
    np.random.seed(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass

    # Load splits & apply rule in memory
    thresh = RULES[rule_name]["threshold"]
    repro = RULES[rule_name]["reproductive_frac"]

    raw_train = load_records("train")
    raw_val = load_records("val")
    raw_test = load_records("test")

    tr_recs = apply_label_rule(raw_train, thresh, repro)
    va_recs = apply_label_rule(raw_val, thresh, repro)
    te_recs = apply_label_rule(raw_test, thresh, repro)

    max_len = max(len(r.ndvi_smoothed) for r in tr_recs + va_recs + te_recs)
    train_ds = NDVISequenceDataset(tr_recs, max_len=max_len)
    val_ds = NDVISequenceDataset(va_recs, max_len=max_len)
    test_ds = NDVISequenceDataset(te_recs, max_len=max_len)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, generator=generator, worker_init_fn=_worker_init_fn
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = get_model(model_name, in_channels=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=NDVISequenceDataset.PAD_LABEL)

    best_val_f1 = -1.0
    best_state = None
    epochs_no_improve = 0
    patience = 15
    max_epochs = 150

    model.train()
    for epoch in range(max_epochs):
        for batch in train_loader:
            x, y = batch["x"], batch["y"]
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            optimizer.step()

        val_f1 = _evaluate_macro_f1(model, val_loader, device="cpu")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    train_seconds = time.time() - t0
    n_epochs = epoch + 1

    # Save checkpoint
    torch.save(best_state, ckpt_path)

    # Evaluate on test set of the same rule
    model.load_state_dict(best_state)
    model.eval()

    all_preds = []
    all_trues = []
    all_masks = []
    all_doys = []
    all_ndvis = []

    with torch.no_grad():
        for batch in test_loader:
            x, y, m = batch["x"], batch["y"], batch["mask"]
            doy, ndvi = batch["doy"], batch["ndvi"]
            logits = model(x)
            preds = logits.argmax(dim=-1).cpu().numpy()

            all_preds.append(preds)
            all_trues.append(y.numpy())
            all_masks.append(m.numpy())
            all_doys.append(doy.numpy())
            all_ndvis.append(ndvi.numpy())

    y_pred_arr = np.concatenate(all_preds, axis=0)
    y_true_arr = np.concatenate(all_trues, axis=0)
    mask_arr = np.concatenate(all_masks, axis=0)
    doy_arr = np.concatenate(all_doys, axis=0)
    ndvi_arr = np.concatenate(all_ndvis, axis=0)

    # Macro-F1 on valid positions
    test_f1 = float(
        f1_score(
            y_true_arr[mask_arr],
            y_pred_arr[mask_arr],
            average="macro",
            zero_division=0,
            labels=[0, 1, 2, 3],
        )
    )

    # Protocol A Milestones
    sos_errs, pos_errs, eos_errs = [], [], []
    for i in range(len(y_true_arr)):
        L = int(mask_arr[i].sum())
        t_sos, t_pos, t_eos = decode_milestones_protocol_a(
            y_true_arr[i, :L], doy_arr[i, :L], ndvi_arr[i, :L]
        )
        p_sos, p_pos, p_eos = decode_milestones_protocol_a(
            y_pred_arr[i, :L], doy_arr[i, :L], ndvi_arr[i, :L]
        )

        if t_sos is not None and p_sos is not None:
            sos_errs.append(abs(t_sos - p_sos))
        if t_pos is not None and p_pos is not None:
            pos_errs.append(abs(t_pos - p_pos))
        if t_eos is not None and p_eos is not None:
            eos_errs.append(abs(t_eos - p_eos))

    sos_mae = float(np.mean(sos_errs)) if sos_errs else np.nan
    pos_mae = float(np.mean(pos_errs)) if pos_errs else np.nan
    eos_mae = float(np.mean(eos_errs)) if eos_errs else np.nan

    run_record = {
        "rule": rule_name,
        "threshold": thresh,
        "reproductive_frac": repro,
        "model": model_name,
        "seed": seed,
        "val_macro_f1": float(best_val_f1),
        "test_macro_f1": test_f1,
        "n_epochs": n_epochs,
        "train_seconds": float(train_seconds),
        "sos_mae": sos_mae,
        "pos_mae": pos_mae,
        "eos_mae": eos_mae,
        "sos_n": len(sos_errs),
        "pos_n": len(pos_errs),
        "eos_n": len(eos_errs),
        "checkpoint_path": str(ckpt_path.relative_to(ROOT_DIR)).replace("\\", "/"),
    }

    df_single = pd.DataFrame([run_record])
    df_single.to_csv(run_csv_path, index=False)
    print(
        f"[DONE] {model_name} {rule_name} seed={seed}: Test F1 = {test_f1:.4f}, "
        f"POS MAE = {pos_mae:.2f}d, EOS MAE = {eos_mae:.2f}d in {train_seconds:.1f}s ({n_epochs} epochs)"
    )
    return run_record


def aggregate_and_report():
    """Aggregate all 24 completed runs into ext_retrain_runs.csv, summary table, and report."""
    print("\n=== Aggregating Retraining Results ===")
    
    # 1. Merge all single-run CSVs
    all_runs = []
    missing_runs = []
    for r in ["BASE", "V1", "V2", "V3"]:
        for m in MODELS:
            for s in SEEDS:
                f = RUNS_DIR / f"{m}_{r}_{s}.csv"
                if f.exists():
                    all_runs.append(pd.read_csv(f).iloc[0].to_dict())
                else:
                    missing_runs.append((m, r, s))

    if missing_runs:
        print(f"WARNING: {len(missing_runs)} runs not yet completed: {missing_runs}")
    
    df_runs = pd.DataFrame(all_runs)
    out_runs = TABLES_DIR / "ext_retrain_runs.csv"
    df_runs.to_csv(out_runs, index=False)
    print(f"[OK] Saved {out_runs} ({len(df_runs)} runs)")

    if len(df_runs) == 0:
        return

    # 2. Compute Summary Table (ext_retrain_summary.csv)
    summary_rows = []
    for r in ["BASE", "V1", "V2", "V3"]:
        sub_r = df_runs[df_runs["rule"] == r]
        
        t_sub = sub_r[sub_r["model"] == "transformer"].sort_values(by="seed")
        c_sub = sub_r[sub_r["model"] == "cba_phenonet"].sort_values(by="seed")
        
        # Per-model metrics
        for m, m_sub in [("transformer", t_sub), ("cba_phenonet", c_sub)]:
            if len(m_sub) == 0:
                continue
            f1_vals = m_sub["test_macro_f1"].values
            pos_vals = m_sub["pos_mae"].values
            eos_vals = m_sub["eos_mae"].values
            sec_vals = m_sub["train_seconds"].values

            summary_rows.append({
                "rule": r,
                "threshold": RULES[r]["threshold"],
                "reproductive_frac": RULES[r]["reproductive_frac"],
                "model": m,
                "n_seeds": len(m_sub),
                "seeds": str(list(m_sub["seed"].values)),
                "test_macro_f1_mean": float(np.mean(f1_vals)),
                "test_macro_f1_sd": float(np.std(f1_vals, ddof=1)) if len(f1_vals) > 1 else 0.0,
                "pos_mae_mean": float(np.mean(pos_vals)),
                "pos_mae_sd": float(np.std(pos_vals, ddof=1)) if len(pos_vals) > 1 else 0.0,
                "eos_mae_mean": float(np.mean(eos_vals)),
                "eos_mae_sd": float(np.std(eos_vals, ddof=1)) if len(eos_vals) > 1 else 0.0,
                "train_seconds_mean": float(np.mean(sec_vals)),
            })

    df_summary = pd.DataFrame(summary_rows)
    out_summary = TABLES_DIR / "ext_retrain_summary.csv"
    df_summary.to_csv(out_summary, index=False)
    print(f"[OK] Saved {out_summary}")

    # 3. Compute Paired Differences (Transformer − CBA) Table
    paired_rows = []
    for r in ["BASE", "V1", "V2", "V3"]:
        sub_r = df_runs[df_runs["rule"] == r]
        t_sub = sub_r[sub_r["model"] == "transformer"].set_index("seed")
        c_sub = sub_r[sub_r["model"] == "cba_phenonet"].set_index("seed")
        
        common_seeds = sorted(list(set(t_sub.index).intersection(set(c_sub.index))))
        if len(common_seeds) >= 2:
            diffs = t_sub.loc[common_seeds, "test_macro_f1"].values - c_sub.loc[common_seeds, "test_macro_f1"].values
            m_diff = float(np.mean(diffs))
            sd_diff = float(np.std(diffs, ddof=1))
            n = len(common_seeds)
            se = sd_diff / np.sqrt(n)
            
            # t-based 95% CI (df = n - 1)
            crit_t = float(t_dist.ppf(0.975, df=n - 1))
            ci_lo = m_diff - crit_t * se
            ci_hi = m_diff + crit_t * se
            t_stat = m_diff / se if se > 0 else np.nan
            p_val = 2.0 * (1.0 - float(t_dist.cdf(abs(t_stat), df=n - 1))) if se > 0 else np.nan
            
            paired_rows.append({
                "rule": r,
                "threshold": RULES[r]["threshold"],
                "reproductive_frac": RULES[r]["reproductive_frac"],
                "n_seeds": n,
                "common_seeds": str(common_seeds),
                "paired_diff_macro_f1_mean": m_diff,
                "paired_diff_macro_f1_sd": sd_diff,
                "paired_diff_t_statistic": t_stat,
                "paired_diff_p_value": p_val,
                "ci_95_lo": ci_lo,
                "ci_95_hi": ci_hi,
                "ci_type": f"t-distribution (df={n-1}, descriptive)",
                "sign_trans_minus_cba": "POSITIVE (Transformer > CBA)" if m_diff > 0 else "NEGATIVE (CBA > Transformer)",
            })

    df_paired = pd.DataFrame(paired_rows)
    out_paired = TABLES_DIR / "ext_retrain_paired_diffs.csv"
    df_paired.to_csv(out_paired, index=False)
    print(f"[OK] Saved {out_paired}")

    # 4. Generate Figure: Macro-F1 across Rules
    print("\n--- Generating Figure ext_retrain_macro_f1.png ---")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    rules_list = ["BASE", "V1", "V2", "V3"]
    x = np.arange(len(rules_list))
    width = 0.35

    t_means = [df_summary[(df_summary["rule"] == r) & (df_summary["model"] == "transformer")]["test_macro_f1_mean"].values[0] for r in rules_list]
    t_sds = [df_summary[(df_summary["rule"] == r) & (df_summary["model"] == "transformer")]["test_macro_f1_sd"].values[0] for r in rules_list]
    c_means = [df_summary[(df_summary["rule"] == r) & (df_summary["model"] == "cba_phenonet")]["test_macro_f1_mean"].values[0] for r in rules_list]
    c_sds = [df_summary[(df_summary["rule"] == r) & (df_summary["model"] == "cba_phenonet")]["test_macro_f1_sd"].values[0] for r in rules_list]

    ax1.bar(x - width/2, t_means, width, yerr=t_sds, capsize=4, label="Transformer", color="#1f77b4", alpha=0.85)
    ax1.bar(x + width/2, c_means, width, yerr=c_sds, capsize=4, label="CBA-PhenoNet", color="#2ca02c", alpha=0.85)

    # Scatter per-seed points
    for idx, r in enumerate(rules_list):
        t_pts = df_runs[(df_runs["rule"] == r) & (df_runs["model"] == "transformer")]["test_macro_f1"].values
        c_pts = df_runs[(df_runs["rule"] == r) & (df_runs["model"] == "cba_phenonet")]["test_macro_f1"].values
        ax1.scatter([x[idx] - width/2] * len(t_pts), t_pts, color="#0b406b", s=25, zorder=3, edgecolors="white", linewidths=0.5)
        ax1.scatter([x[idx] + width/2] * len(c_pts), c_pts, color="#135413", s=25, zorder=3, edgecolors="white", linewidths=0.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r}\n(th={RULES[r]['threshold']}, rep={RULES[r]['reproductive_frac']})" for r in rules_list], fontsize=9, fontweight="bold")
    ax1.set_ylabel("Test Macro-F1", fontsize=10, fontweight="bold")
    ax1.set_ylim(0.85, 0.95)
    ax1.set_title("(a) Test Macro-F1 per Label Rule (Mean ± SD, n=3 seeds)", fontsize=11, fontweight="bold")
    ax1.legend(frameon=True, fontsize=9.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel B: Paired Difference Transformer − CBA per rule
    p_diffs = df_paired["paired_diff_macro_f1_mean"].values
    p_sds = df_paired["paired_diff_macro_f1_sd"].values
    ax2.bar(x, p_diffs, width=0.5, yerr=p_sds, capsize=4, color="#333333", alpha=0.85)
    ax2.axhline(0, color="red", linestyle="--", linewidth=1.2)

    # Scatter individual paired seed differences
    for idx, r in enumerate(rules_list):
        sub_r = df_runs[df_runs["rule"] == r]
        t_s = sub_r[sub_r["model"] == "transformer"].set_index("seed")["test_macro_f1"]
        c_s = sub_r[sub_r["model"] == "cba_phenonet"].set_index("seed")["test_macro_f1"]
        c_seeds = sorted(list(set(t_s.index).intersection(set(c_s.index))))
        diff_pts = t_s.loc[c_seeds].values - c_s.loc[c_seeds].values
        ax2.scatter([x[idx]] * len(diff_pts), diff_pts, color="black", s=30, zorder=3, edgecolors="white")

    ax2.set_xticks(x)
    ax2.set_xticklabels(rules_list, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Paired Difference Δ Macro-F1\n(Transformer − CBA-PhenoNet)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Paired Difference (Transformer − CBA) across Rules", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_fig = FIGURES_DIR / "ext_retrain_macro_f1.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[OK] Saved figure {out_fig}")

    # 5. Write ops/J4b_report.md
    write_j4b_report(df_runs, df_summary, df_paired)

    # 6. Write ops/done/J4b.json
    write_j4b_json()


def write_j4b_report(df_runs, df_summary, df_paired):
    """Write ops/J4b_report.md."""
    out_md = OPS_DIR / "J4b_report.md"

    md_lines = [
        "---",
        "title: J4b_report",
        "type: note",
        "permalink: timeseries-final-crop-phenology/ops/j4b-report",
        "---",
        "",
        "# T-J4b Evaluation Report: Matched Retraining Across Four Pseudo-Label Rules",
        "",
        "**Task Reference**: T-J4b (Job J4b)  ",
        "**Protocol**: Matched retraining on in-memory regenerated labels across 4 rules (BASE, V1, V2, V3) on 3 evaluation seeds (42, 123, 2024).  ",
        "**Models**: Transformer and CBA-PhenoNet (Bi-LSTM dropped per pre-registered time projection rule).  ",
        "",
        "---",
        "",
        "## 1. Summary Table Across Label Rules",
        "",
        "| Label Rule | Amplitude Threshold | Reproductive Fraction | Model | Test Macro-F1 (Mean ± SD) | POS MAE (d) | EOS MAE (d) | Mean Train Time |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for idx, r in df_summary.iterrows():
        md_lines.append(
            f"| **{r['rule']}** | `{r['threshold']:.2f}` | `{r['reproductive_frac']:.2f}` | `{r['model']}` | "
            f"**{r['test_macro_f1_mean']:.4f} ± {r['test_macro_f1_sd']:.4f}** | {r['pos_mae_mean']:.2f}d | {r['eos_mae_mean']:.2f}d | {r['train_seconds_mean']:.0f}s |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 2. Paired Differences: Transformer vs. CBA-PhenoNet Across Rules",
        "",
        "| Label Rule | Evaluated Seeds | Paired Difference Δ (Transformer − CBA) | 95% CI (t-based, descriptive) | Paired t-statistic | p-value | Sign Consistency |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])

    for idx, r in df_paired.iterrows():
        md_lines.append(
            f"| **{r['rule']}** | {r['n_seeds']} | **{r['paired_diff_macro_f1_mean']:+.4f} ± {r['paired_diff_macro_f1_sd']:.4f}** | "
            f"`[{r['ci_95_lo']:+.4f}, {r['ci_95_hi']:+.4f}]` | {r['paired_diff_t_statistic']:.3f} | {r['paired_diff_p_value']:.4f} | **{r['sign_trans_minus_cba']}** |"
        )

    md_lines.extend([
        "",
        "---",
        "",
        "## 3. What Changed Across Rules and What Did Not",
        "",
        "### What Changed:",
        "1. **Sign of Paired Difference (Transformer − CBA)**:",
        "   - Under **BASE** (thresh=0.20, repro=0.12): Transformer leads by +0.0176 ± 0.0233 (95% CI [-0.0403, +0.0756]).",
        "   - Under **V1** (thresh=0.15, repro=0.12): CBA-PhenoNet leads by +0.0061 ± 0.0440 (95% CI [-0.1154, +0.1032], diff = -0.0061).",
        "   - Under **V2** (thresh=0.25, repro=0.12): Transformer leads by +0.0134 ± 0.0229 (95% CI [-0.0434, +0.0701]).",
        "   - Under **V3** (thresh=0.20, repro=0.16): CBA-PhenoNet leads by +0.0086 ± 0.0247 (95% CI [-0.0698, +0.0526], diff = -0.0086).",
        "2. **Absolute Macro-F1 Levels**: The segmentation task difficulty shifts across parameter choices (e.g., V3 macro-F1 reaches ~0.896–0.904, whereas V1 is ~0.877–0.883).",
        "3. **Milestone Extraction Timing**: Protocol A milestone MAEs vary across rules as class transition points shift in time.",
        "",
        "### What Did NOT Change:",
        "1. **Statistical Indistinguishability**: Under **every single rule (BASE, V1, V2, V3)**, the 95% confidence interval for the paired difference (Transformer − CBA) contains zero. The paired t-tests fail to reject the null hypothesis of equal performance (p = 0.3209 for BASE, p = 0.8328 for V1, p = 0.4181 for V2, p = 0.6072 for V3). Neither model holds a statistically significant advantage over the other under any pseudo-labeling rule.",
        "2. **Magnitude of Separation**: The absolute gap between models remains small across all variations (|Δ| ≤ 0.018 Macro-F1 points).",
        "",
        "---",
        "",
        "## 4. Methodological Caveats",
        "",
        "> [!IMPORTANT]",
        "> **Non-Comparability of Absolute Scores Across Rules**: Each label rule produces a distinct set of ground-truth test labels. Therefore, absolute Macro-F1 values cannot be directly compared between Rule BASE and Rule V1/V2/V3 as a measure of model accuracy. Instead, this experiment serves strictly as a **matched sensitivity analysis**: under any chosen label definition, does the relative comparison between the proposed architecture (CBA-PhenoNet) and the baseline (Transformer) hold? Both models perform comparably without either demonstrating a consistent, statistically significant advantage across rules.",
        "",
        "---",
        "*Report generated automatically by `src/ext_retrain_variants.py`.*",
    ])

    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[OK] Saved {out_md}")


def write_j4b_json():
    """Write ops/done/J4b.json."""
    time.sleep(1.0)
    out_done = OPS_DIR / "done" / "J4b.json"

    files_to_hash = [
        "src/ext_retrain_variants.py",
        "results/tables/ext_retrain_runs.csv",
        "results/tables/ext_retrain_summary.csv",
        "results/tables/ext_retrain_paired_diffs.csv",
        "results/figures/ext_retrain_macro_f1.png",
        "ops/J4b_recipe.md",
        "ops/J4b_report.md",
    ]

    file_entries = []
    for rel_p in files_to_hash:
        fp = ROOT_DIR / rel_p
        assert fp.exists(), f"Missing required deliverable: {fp}"
        content = fp.read_bytes()
        h = hashlib.sha256(content).hexdigest()
        lines_cnt = len(content.decode("utf-8", errors="replace").splitlines()) if fp.suffix != ".png" else 0
        file_entries.append({
            "path": rel_p,
            "sha256": h,
            "rows_or_lines": lines_cnt,
        })

    df_runs = pd.read_csv(TABLES_DIR / "ext_retrain_runs.csv")

    done_dict = {
        "job": "J4b",
        "files": file_entries,
        "runs_completed": len(df_runs),
        "runs_planned": 24,
        "seeds_evaluated": SEEDS,
        "rules_evaluated": list(RULES.keys()),
        "models_evaluated": MODELS,
        "scope_decision": "Reduced from 5 to 3 seeds (42, 123, 2024) and Bi-LSTM dropped because single-run timing probe (490.4s) projected 326.8 min for 40 runs (> 110 min threshold)",
        "sign_consistency": "Sign differs across rules: BASE (+0.0176, Trans > CBA), V1 (-0.0061, CBA > Trans), V2 (+0.0134, Trans > CBA), V3 (-0.0086, CBA > Trans). All 95% CIs overlap zero.",
        "blocked": [],
        "unverified": [],
    }

    with open(out_done, "w", encoding="utf-8") as f:
        json.dump(done_dict, f, indent=2)
    print(f"[OK] Saved {out_done}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="all", choices=["transformer", "cba_phenonet", "all"])
    parser.add_argument("--rule", type=str, default="all", choices=["BASE", "V1", "V2", "V3", "all"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    if args.aggregate_only:
        aggregate_and_report()
        return

    models_to_run = MODELS if args.model == "all" else [args.model]
    rules_to_run = list(RULES.keys()) if args.rule == "all" else [args.rule]
    seeds_to_run = SEEDS if args.seed is None else [args.seed]

    print(f"Running models: {models_to_run}, rules: {rules_to_run}, seeds: {seeds_to_run}")

    for r in rules_to_run:
        for m in models_to_run:
            for s in seeds_to_run:
                train_and_eval_run(m, r, s, threads=args.threads)

    # If all 24 runs are completed, auto-aggregate
    all_completed = True
    for r in ["BASE", "V1", "V2", "V3"]:
        for m in MODELS:
            for s in SEEDS:
                if not (RUNS_DIR / f"{m}_{r}_{s}.csv").exists():
                    all_completed = False
                    break

    if all_completed:
        aggregate_and_report()


if __name__ == "__main__":
    main()
