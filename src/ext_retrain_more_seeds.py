"""src/ext_retrain_more_seeds.py — Driver for extending J4b matched retraining to 5 seeds.

Task Reference: T-J11 (Job J11, Part C)
Bound by: ops/tasks/T-J11.md, ops/tasks/COMMON_RULES.md

Runs:
- Additional seeds: [7, 314]
- Models: ['transformer', 'cba_phenonet']
- Rules: ['BASE', 'V1', 'V2', 'V3']
Total: 16 runs.

Reuses train_and_eval_run from src.ext_retrain_variants without modifying existing code.
Aggregates all 5 seeds (42, 123, 2024, 7, 314) into ext_retrain5_*.csv.
"""
import argparse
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

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.ext_retrain_variants import (
    MODELS_EXT_DIR,
    RUNS_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    OPS_DIR,
    RULES,
    train_and_eval_run,
)

ALL_5_SEEDS = [42, 123, 2024, 7, 314]
NEW_SEEDS = [7, 314]
MODELS = ["transformer", "cba_phenonet"]


def aggregate_5seeds():
    """Aggregate all 40 runs (4 rules x 2 models x 5 seeds) into ext_retrain5_*.csv and figure."""
    print("\n" + "=" * 70)
    print("AGGREGATING 5-SEED RETRAINING RESULTS")
    print("=" * 70)
    
    # 1. Collect all completed runs
    all_runs = []
    missing_runs = []
    for r in ["BASE", "V1", "V2", "V3"]:
        for m in MODELS:
            for s in ALL_5_SEEDS:
                csv_path = RUNS_DIR / f"{m}_{r}_{s}.csv"
                if csv_path.exists():
                    all_runs.append(pd.read_csv(csv_path).iloc[0].to_dict())
                else:
                    missing_runs.append((m, r, s))
                    
    print(f"Total runs found: {len(all_runs)} / 40. Missing: {len(missing_runs)}")
    if missing_runs:
        print(f"Missing runs list: {missing_runs}")
        
    df_runs = pd.DataFrame(all_runs)
    out_runs5 = TABLES_DIR / "ext_retrain5_runs.csv"
    df_runs.to_csv(out_runs5, index=False)
    print(f"[OK] Saved {out_runs5} ({len(df_runs)} rows)")
    
    if len(df_runs) == 0:
        return
        
    # 2. Summary Table (ext_retrain5_summary.csv)
    summary_rows = []
    for r in ["BASE", "V1", "V2", "V3"]:
        sub_r = df_runs[df_runs["rule"] == r]
        for m in MODELS:
            m_sub = sub_r[sub_r["model"] == m].sort_values(by="seed")
            if len(m_sub) == 0:
                continue
            f1_vals = m_sub["test_macro_f1"].values
            pos_vals = m_sub["pos_mae"].dropna().values
            eos_vals = m_sub["eos_mae"].dropna().values
            sec_vals = m_sub["train_seconds"].values
            
            n = len(m_sub)
            summary_rows.append({
                "rule": r,
                "threshold": RULES[r]["threshold"],
                "reproductive_frac": RULES[r]["reproductive_frac"],
                "model": m,
                "n_seeds": n,
                "seeds": str(list(m_sub["seed"].values)),
                "test_macro_f1_mean": float(np.mean(f1_vals)),
                "test_macro_f1_sd": float(np.std(f1_vals, ddof=1)) if n > 1 else 0.0,
                "pos_mae_mean": float(np.mean(pos_vals)) if len(pos_vals) > 0 else np.nan,
                "pos_mae_sd": float(np.std(pos_vals, ddof=1)) if len(pos_vals) > 1 else 0.0,
                "eos_mae_mean": float(np.mean(eos_vals)) if len(eos_vals) > 0 else np.nan,
                "eos_mae_sd": float(np.std(eos_vals, ddof=1)) if len(eos_vals) > 1 else 0.0,
                "train_seconds_mean": float(np.mean(sec_vals)),
            })
            
    df_summary5 = pd.DataFrame(summary_rows)
    out_summary5 = TABLES_DIR / "ext_retrain5_summary.csv"
    df_summary5.to_csv(out_summary5, index=False)
    print(f"[OK] Saved {out_summary5}")
    
    # 3. Paired Differences Table (Transformer - CBA-PhenoNet)
    paired_rows = []
    rng = np.random.default_rng(0)
    B = 2000
    
    for r in ["BASE", "V1", "V2", "V3"]:
        sub_r = df_runs[df_runs["rule"] == r]
        t_sub = sub_r[sub_r["model"] == "transformer"].set_index("seed")
        c_sub = sub_r[sub_r["model"] == "cba_phenonet"].set_index("seed")
        
        common_seeds = sorted(list(set(t_sub.index).intersection(set(c_sub.index))))
        n = len(common_seeds)
        if n >= 2:
            t_f1s = t_sub.loc[common_seeds, "test_macro_f1"].values
            c_f1s = c_sub.loc[common_seeds, "test_macro_f1"].values
            diffs = t_f1s - c_f1s
            
            m_diff = float(np.mean(diffs))
            sd_diff = float(np.std(diffs, ddof=1))
            se_diff = sd_diff / np.sqrt(n)
            
            # t-based 95% CI (df = n - 1, descriptive)
            crit_t = float(t_dist.ppf(0.975, df=n - 1))
            ci_t_lo = m_diff - crit_t * se_diff
            ci_t_hi = m_diff + crit_t * se_diff
            t_stat = m_diff / se_diff if se_diff > 0 else np.nan
            p_val_t = 2.0 * (1.0 - float(t_dist.cdf(abs(t_stat), df=n - 1))) if se_diff > 0 else np.nan
            
            # Seed-bootstrap 95% CI (B=2000 draws of n seeds with replacement, descriptive)
            boot_idx = rng.choice(n, size=(B, n), replace=True)
            boot_diff_means = diffs[boot_idx].mean(axis=1)
            ci_boot_lo = float(np.percentile(boot_diff_means, 2.5))
            ci_boot_hi = float(np.percentile(boot_diff_means, 97.5))
            p_val_boot = 2.0 * min(float(np.mean(boot_diff_means <= 0)), float(np.mean(boot_diff_means >= 0)))
            
            # Sign counts
            n_trans_higher = int(np.sum(diffs > 0))
            n_cba_higher = int(np.sum(diffs < 0))
            n_ties = int(np.sum(diffs == 0))
            
            paired_rows.append({
                "rule": r,
                "threshold": RULES[r]["threshold"],
                "reproductive_frac": RULES[r]["reproductive_frac"],
                "n_seeds": n,
                "common_seeds": str(common_seeds),
                "paired_diff_macro_f1_mean": m_diff,
                "paired_diff_macro_f1_sd": sd_diff,
                "sign_mean_difference": "POSITIVE (Transformer > CBA)" if m_diff > 0 else ("NEGATIVE (CBA > Transformer)" if m_diff < 0 else "ZERO"),
                "seeds_trans_higher": n_trans_higher,
                "seeds_cba_higher": n_cba_higher,
                "seeds_equal": n_ties,
                "ci_95_t_lo": ci_t_lo,
                "ci_95_t_hi": ci_t_hi,
                "ci_95_t_description": f"t-based (df={n-1}, descriptive)",
                "ci_95_t_contains_zero": bool(ci_t_lo <= 0 <= ci_t_hi),
                "t_statistic": t_stat,
                "p_value_t": p_val_t,
                "ci_95_boot_lo": ci_boot_lo,
                "ci_95_boot_hi": ci_boot_hi,
                "ci_95_boot_description": "seed-bootstrap (B=2000, descriptive)",
                "ci_95_boot_contains_zero": bool(ci_boot_lo <= 0 <= ci_boot_hi),
                "p_value_boot": p_val_boot,
            })
            
    df_paired5 = pd.DataFrame(paired_rows)
    out_paired5 = TABLES_DIR / "ext_retrain5_paired_diffs.csv"
    df_paired5.to_csv(out_paired5, index=False)
    print(f"[OK] Saved {out_paired5}")
    
    # 4. Generate Figure: ext_retrain5_macro_f1.png
    print("\n--- Generating Figure ext_retrain5_macro_f1.png ---")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)
    
    rules_list = ["BASE", "V1", "V2", "V3"]
    x = np.arange(len(rules_list))
    width = 0.35
    
    t_means = [df_summary5[(df_summary5["rule"] == r) & (df_summary5["model"] == "transformer")]["test_macro_f1_mean"].values[0] for r in rules_list]
    t_sds = [df_summary5[(df_summary5["rule"] == r) & (df_summary5["model"] == "transformer")]["test_macro_f1_sd"].values[0] for r in rules_list]
    c_means = [df_summary5[(df_summary5["rule"] == r) & (df_summary5["model"] == "cba_phenonet")]["test_macro_f1_mean"].values[0] for r in rules_list]
    c_sds = [df_summary5[(df_summary5["rule"] == r) & (df_summary5["model"] == "cba_phenonet")]["test_macro_f1_sd"].values[0] for r in rules_list]
    
    ax1.bar(x - width/2, t_means, width, yerr=t_sds, capsize=4, label="Transformer", color="#1f77b4", alpha=0.85)
    ax1.bar(x + width/2, c_means, width, yerr=c_sds, capsize=4, label="CBA-PhenoNet", color="#2ca02c", alpha=0.85)
    
    # Scatter all 5 seed points
    for idx, r in enumerate(rules_list):
        t_pts = df_runs[(df_runs["rule"] == r) & (df_runs["model"] == "transformer")]["test_macro_f1"].values
        c_pts = df_runs[(df_runs["rule"] == r) & (df_runs["model"] == "cba_phenonet")]["test_macro_f1"].values
        ax1.scatter([x[idx] - width/2] * len(t_pts), t_pts, color="#0b406b", s=30, zorder=3, edgecolors="white", linewidths=0.5)
        ax1.scatter([x[idx] + width/2] * len(c_pts), c_pts, color="#135413", s=30, zorder=3, edgecolors="white", linewidths=0.5)
        
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r}\n(th={RULES[r]['threshold']}, rep={RULES[r]['reproductive_frac']})" for r in rules_list], fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Test Macro-F1", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0.85, 0.94)
    ax1.set_title("(a) Test Macro-F1 per Label Rule (5 seeds, Mean ± SD)", fontsize=11, fontweight="bold")
    ax1.legend(frameon=True, fontsize=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    
    # Panel (b): Paired difference
    p_diffs = df_paired5["paired_diff_macro_f1_mean"].values
    p_sds = df_paired5["paired_diff_macro_f1_sd"].values
    ax2.bar(x, p_diffs, width=0.45, yerr=p_sds, capsize=4, color="#333333", alpha=0.85)
    ax2.axhline(0, color="red", linestyle="--", linewidth=1.2)
    
    # Scatter individual paired seed differences
    for idx, r in enumerate(rules_list):
        sub_r = df_runs[df_runs["rule"] == r]
        t_s = sub_r[sub_r["model"] == "transformer"].set_index("seed")["test_macro_f1"]
        c_s = sub_r[sub_r["model"] == "cba_phenonet"].set_index("seed")["test_macro_f1"]
        c_seeds = sorted(list(set(t_s.index).intersection(set(c_s.index))))
        diff_pts = t_s.loc[c_seeds].values - c_s.loc[c_seeds].values
        ax2.scatter([x[idx]] * len(diff_pts), diff_pts, color="black", s=35, zorder=3, edgecolors="white")
        
    ax2.set_xticks(x)
    ax2.set_xticklabels(rules_list, fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Paired Difference Δ Macro-F1\n(Transformer − CBA-PhenoNet)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Paired Difference (Transformer − CBA) across Rules", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    out_fig5 = FIGURES_DIR / "ext_retrain5_macro_f1.png"
    plt.savefig(out_fig5, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[OK] Saved figure {out_fig5}")
    
    return df_runs, df_summary5, df_paired5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="all", choices=["transformer", "cba_phenonet", "all"])
    parser.add_argument("--rule", type=str, default="all", choices=["BASE", "V1", "V2", "V3", "all"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    if args.aggregate_only:
        aggregate_5seeds()
        return

    models_to_run = MODELS if args.model == "all" else [args.model]
    rules_to_run = list(RULES.keys()) if args.rule == "all" else [args.rule]
    seeds_to_run = NEW_SEEDS if args.seed is None else [args.seed]

    print(f"Running extended seeds: models={models_to_run}, rules={rules_to_run}, seeds={seeds_to_run}")

    for r in rules_to_run:
        for m in models_to_run:
            for s in seeds_to_run:
                train_and_eval_run(m, r, s, threads=args.threads)

    # Check if all 40 runs exist across ALL_5_SEEDS
    all_done = True
    for r in ["BASE", "V1", "V2", "V3"]:
        for m in MODELS:
            for s in ALL_5_SEEDS:
                if not (RUNS_DIR / f"{m}_{r}_{s}.csv").exists():
                    all_done = False
                    break
    if all_done:
        aggregate_5seeds()


if __name__ == "__main__":
    main()
