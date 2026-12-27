"""src/ext_bootstrap_hier.py — Hierarchical Bootstrap (Parcels x Seeds) for Model Contrasts.

Task Reference: T-J11 (Job J11, Part B)
Bound by: ops/tasks/T-J11.md, ops/tasks/COMMON_RULES.md

Methodology:
- Same 8 models, 10 seeds, same contrasts and metric (macro-F1) as in src/ext_bootstrap.py.
- B = 2000 draws.
- In each draw, resample BOTH the 399 parcels and the 10 seeds with replacement:
  rng = numpy.random.default_rng(0).
  A draw computes per-seed macro-F1 on the resampled parcels, then averages the resampled seeds.
- Report mean difference, 95% percentile CI, two-sided p-value (share crossing zero),
  and Holm step-down adjusted p-values within the Family 1 contrasts (6 variants vs Transformer).
- Report p as "<0.0005" when no draw crosses zero with B=2000.
- Compare side-by-side with season-only results from results/tables/ext_boot_contrasts.csv.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
PREDS_DIR = ROOT_DIR / "results" / "preds"
TABLES_DIR = ROOT_DIR / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
CONFIGS = [
    "transformer",
    "cba_phenonet",
    "bilstm",
    "transformer_cyclical_doy",
    "transformer_calendar_gate",
    "transformer_scalar_gate",
    "cba_phenonet_residual",
    "cba_phenonet_disentangled",
]


def holm_step_down(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down multiplicity adjustment."""
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n)
    running = 0.0
    for rank, ix in enumerate(order):
        factor = n - rank
        p_step = factor * pvals[ix]
        running = max(running, min(1.0, p_step))
        adj[ix] = running
    return adj


def run_hierarchical_bootstrap():
    print("=" * 70)
    print("RUNNING HIERARCHICAL BOOTSTRAP (PARCELS x SEEDS, B=2000, seed=0)")
    print("=" * 70)
    
    t0 = time.time()
    n_seasons = 399
    n_seeds = len(SEEDS)
    B = 2000
    
    # 1. Precompute per-season confusion matrices
    print("--- 1. Pre-computing per-season confusion matrices ---")
    cms = {}
    for cfg in CONFIGS:
        cfg_cms = np.zeros((n_seeds, n_seasons, 4, 4), dtype=int)
        for s_idx, s in enumerate(SEEDS):
            p = np.load(PREDS_DIR / f"{cfg}_{s}.npz")
            yt, yp, m = p["y_true"], p["y_pred"], p["mask"]
            for i in range(n_seasons):
                valid = m[i]
                for t_val, p_val in zip(yt[i][valid], yp[i][valid]):
                    cfg_cms[s_idx, i, t_val, p_val] += 1
        cms[cfg] = cfg_cms
    print(f"[OK] Precomputed confusion matrices in {time.time()-t0:.2f}s")
    
    # 2. Resampling draws: Parcels x Seeds
    print(f"\n--- 2. Drawing B={B} Hierarchical Resamples (Parcels & Seeds) ---")
    rng = np.random.default_rng(0)
    resamples_parcels = rng.choice(n_seasons, size=(B, n_seasons), replace=True)
    resamples_seeds = rng.choice(n_seeds, size=(B, n_seeds), replace=True)
    
    boot_macro_f1 = {}
    boot_seed_f1s = {}  # cfg -> (n_seeds, B)
    
    for cfg in CONFIGS:
        # Sum confusion matrix over resampled parcels for each seed: shape (n_seeds, B, 4, 4)
        boot_c = np.zeros((n_seeds, B, 4, 4), dtype=int)
        for s_idx in range(n_seeds):
            boot_c[s_idx] = cms[cfg][s_idx][resamples_parcels].sum(axis=1)
            
        tp = np.diagonal(boot_c, axis1=2, axis2=3)       # (n_seeds, B, 4)
        denom = boot_c.sum(axis=3) + boot_c.sum(axis=2) # (n_seeds, B, 4)
        f1_class = np.where(denom > 0, 2 * tp / denom, 0.0)
        f1_macro_seeds = f1_class.mean(axis=2)           # (n_seeds, B)
        boot_seed_f1s[cfg] = f1_macro_seeds
        
        # Resample seeds per draw: for draw b, average f1_macro_seeds[resamples_seeds[b], b]
        row_idx = np.arange(B)[:, None]
        resampled_f1s = f1_macro_seeds.T[row_idx, resamples_seeds] # (B, n_seeds)
        boot_macro_f1[cfg] = resampled_f1s.mean(axis=1)            # (B,)
        
    print(f"[OK] Hierarchical bootstrap completed in {time.time()-t0:.2f}s")
    
    # 3. Macro-F1 Confidence Intervals table
    print("\n--- 3. Writing ext_boot_hier_macro_f1_ci.csv ---")
    ci_rows = []
    for cfg in CONFIGS:
        arr = boot_macro_f1[cfg]
        mean_b = float(np.mean(arr))
        se_b = float(np.std(arr, ddof=1))
        ci_lo = float(np.percentile(arr, 2.5))
        ci_hi = float(np.percentile(arr, 97.5))
        
        ci_rows.append({
            "config": cfg,
            "n_seasons": n_seasons,
            "n_seeds": n_seeds,
            "n_bootstrap": B,
            "resampling_mode": "hierarchical (parcels x seeds with replacement)",
            "boot_mean_macro_f1": mean_b,
            "boot_se_macro_f1": se_b,
            "boot_ci_95_lo": ci_lo,
            "boot_ci_95_hi": ci_hi,
        })
        print(f"  {cfg:28s}: {mean_b:.4f} ± {se_b:.4f} (95% CI: [{ci_lo:.4f}, {ci_hi:.4f}])")
        
    df_ci = pd.DataFrame(ci_rows)
    out_ci_path = TABLES_DIR / "ext_boot_hier_macro_f1_ci.csv"
    df_ci.to_csv(out_ci_path, index=False)
    print(f"[OK] Saved {out_ci_path}")
    
    # 4. Contrasts Table
    print("\n--- 4. Computing Contrasts & Holm Multiplicity Adjustment ---")
    
    # Family 1: Six variants vs Transformer
    fam1_contrasts = [
        ("Family 1 (Calendar Variants vs Transformer)", "transformer_cyclical_doy vs transformer", "transformer_cyclical_doy", "transformer"),
        ("Family 1 (Calendar Variants vs Transformer)", "transformer_calendar_gate vs transformer", "transformer_calendar_gate", "transformer"),
        ("Family 1 (Calendar Variants vs Transformer)", "transformer_scalar_gate vs transformer", "transformer_scalar_gate", "transformer"),
        ("Family 1 (Calendar Variants vs Transformer)", "cba_phenonet vs transformer", "cba_phenonet", "transformer"),
        ("Family 1 (Calendar Variants vs Transformer)", "cba_phenonet_residual vs transformer", "cba_phenonet_residual", "transformer"),
        ("Family 1 (Calendar Variants vs Transformer)", "cba_phenonet_disentangled vs transformer", "cba_phenonet_disentangled", "transformer"),
    ]
    
    # Family 2: Headline DL Baselines
    fam2_contrasts = [
        ("Family 2 (Headline DL Baselines)", "cba_phenonet vs transformer", "cba_phenonet", "transformer"),
        ("Family 2 (Headline DL Baselines)", "transformer vs bilstm", "transformer", "bilstm"),
        ("Family 2 (Headline DL Baselines)", "cba_phenonet vs bilstm", "cba_phenonet", "bilstm"),
    ]
    
    def process_family(contrast_list):
        raw_pvals = []
        diff_list = []
        for fam, c_name, m1, m2 in contrast_list:
            d = boot_macro_f1[m1] - boot_macro_f1[m2]
            diff_list.append(d)
            # two-sided share crossing zero
            p_cross = 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
            raw_pvals.append(min(1.0, p_cross))
            
        holm_pvals = holm_step_down(np.array(raw_pvals))
        
        rows = []
        for idx, (fam, c_name, m1, m2) in enumerate(contrast_list):
            d = diff_list[idx]
            m_diff = float(np.mean(d))
            se_diff = float(np.std(d, ddof=1))
            ci_lo = float(np.percentile(d, 2.5))
            ci_hi = float(np.percentile(d, 97.5))
            p_r = raw_pvals[idx]
            p_h = holm_pvals[idx]
            
            p_r_str = "<0.0005" if p_r == 0.0 else f"{p_r:.4f}"
            p_h_str = "<0.0005" if p_h == 0.0 else f"{p_h:.4f}"
            sig = bool(p_h < 0.05)
            
            rows.append({
                "family": fam,
                "contrast": c_name,
                "model_1": m1,
                "model_2": m2,
                "metric": "macro_f1",
                "mean_diff": m_diff,
                "se_diff": se_diff,
                "ci_95_lo": ci_lo,
                "ci_95_hi": ci_hi,
                "p_raw": p_r_str,
                "p_raw_numeric": p_r,
                "p_holm": p_h_str,
                "p_holm_numeric": p_h,
                "significant_05": sig,
            })
        return rows
        
    f1_rows = process_family(fam1_contrasts)
    f2_rows = process_family(fam2_contrasts)
    
    all_contrast_rows = f1_rows + f2_rows
    df_contrasts = pd.DataFrame(all_contrast_rows)
    out_contrasts_path = TABLES_DIR / "ext_boot_hier_contrasts.csv"
    df_contrasts.to_csv(out_contrasts_path, index=False)
    print(f"[OK] Saved {out_contrasts_path}")
    
    # 5. Side-by-Side Comparison with Season-Only Results
    print("\n--- 5. Side-by-Side Comparison: Season-Only vs. Hierarchical ---")
    prev_contrasts_path = TABLES_DIR / "ext_boot_contrasts.csv"
    assert prev_contrasts_path.exists(), f"Missing {prev_contrasts_path}"
    df_prev = pd.read_csv(prev_contrasts_path)
    
    comp_rows = []
    for _, r_hier in df_contrasts.iterrows():
        # find matching row in previous table
        match = df_prev[(df_prev["family"] == r_hier["family"]) & (df_prev["contrast"] == r_hier["contrast"])]
        if len(match) == 0:
            continue
        r_prev = match.iloc[0]
        
        prev_sig = bool(r_prev["significant_05"]) if str(r_prev["significant_05"]) in ["True", "False"] else False
        hier_sig = bool(r_hier["significant_05"])
        
        if prev_sig and hier_sig:
            change_status = "KEEPS_SIGNIFICANCE"
        elif prev_sig and not hier_sig:
            change_status = "LOSES_SIGNIFICANCE"
        elif not prev_sig and hier_sig:
            change_status = "GAINS_SIGNIFICANCE"
        else:
            change_status = "REMAINS_NON_SIGNIFICANT"
            
        comp_rows.append({
            "family": r_hier["family"],
            "contrast": r_hier["contrast"],
            "model_1": r_hier["model_1"],
            "model_2": r_hier["model_2"],
            "season_only_mean_diff": r_prev["mean_diff"],
            "season_only_ci_95": f"[{r_prev['ci_95_lo']:.4f}, {r_prev['ci_95_hi']:.4f}]",
            "season_only_p_raw": r_prev["p_raw"],
            "season_only_p_holm": r_prev["p_holm"],
            "season_only_significant": prev_sig,
            "hierarchical_mean_diff": r_hier["mean_diff"],
            "hierarchical_ci_95": f"[{r_hier['ci_95_lo']:.4f}, {r_hier['ci_95_hi']:.4f}]",
            "hierarchical_p_raw": r_hier["p_raw"],
            "hierarchical_p_holm": r_hier["p_holm"],
            "hierarchical_significant": hier_sig,
            "significance_shift": change_status,
        })
        
    df_comp = pd.DataFrame(comp_rows)
    out_comp_path = TABLES_DIR / "ext_boot_hier_comparison.csv"
    df_comp.to_csv(out_comp_path, index=False)
    print(f"[OK] Saved {out_comp_path}")
    
    print("\nSummary of Significance Shifts (Family 1: 6 contrasts vs Transformer):")
    for _, r in df_comp[df_comp["family"].str.contains("Family 1")].iterrows():
        print(f"  {r['contrast']:40s}: Season-only Holm p={r['season_only_p_holm']} ({r['season_only_significant']}) -> Hierarchical Holm p={r['hierarchical_p_holm']} ({r['hierarchical_significant']}) => [{r['significance_shift']}]")


def main():
    run_hierarchical_bootstrap()


if __name__ == "__main__":
    main()
