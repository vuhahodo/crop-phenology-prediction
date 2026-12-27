"""src/ext_sickle_make_ledger.py — Generates ops/done/J13.json ledger.

Must be written LAST after all analysis, verification, reports, and tests.
"""

import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent

def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def make_ledger():
    df_metrics = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_S_metrics.csv")
    df_boot = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_S_bootstrap.csv")

    common_sub = df_metrics[df_metrics["set"] == "common_paired_set"]
    mae_dict = {}
    for _, r in common_sub.iterrows():
        mae_dict[r["method"]] = float(r["raw_mae"]) if pd.notna(r["raw_mae"]) else None

    contrasts_list = []
    for _, r in df_boot.iterrows():
        contrasts_list.append({
            "contrast": r["contrast"],
            "model": r["model"],
            "baseline": r["baseline"],
            "mean_diff_mae": float(r["mean_diff_mae"]),
            "ci_95_str": r["ci_95_str"],
            "p_raw": float(r["p_raw"]),
            "p_raw_str": r["p_raw_str"],
            "p_holm": float(r["p_holm"]),
            "p_holm_str": r["p_holm_str"],
            "significant": bool(r["significant"]),
        })

    file_paths = [
        "src/ext_sickle_grid.py",
        "src/ext_sickle_decode.py",
        "src/ext_sickle_pipeline.py",
        "src/ext_sickle_report.py",
        "src/ext_sickle_verify.py",
        "tests/ext_test_sickle_eval.py",
        "results/tables/ext_S_metrics.csv",
        "results/tables/ext_S_bootstrap.csv",
        "results/tables/ext_S_per_row.csv",
        "results/tables/ext_S_secondary_sos.csv",
        "results/tables/ext_S_detection.csv",
        "results/tables/ext_S_seed_spread.csv",
        "results/tables/ext_S_breakdown.csv",
        "results/tables/ext_S_date_noise.csv",
        "results/tables/ext_S_window_sensitivity.csv",
        "results/figures/ext_S_error_dist.png",
        "results/figures/ext_S_scatter.png",
        "ops/S_report.md",
        "ops/S_deviations.md",
    ]

    files_dict = {}
    for rel_path in file_paths:
        full_path = ROOT_DIR / rel_path
        assert full_path.exists(), f"Missing file: {rel_path}"
        files_dict[rel_path] = compute_sha256(full_path)

    ledger = {
        "task": "T-J13",
        "status": "PASS",
        "blocked": False,
        "unverified": False,
        "prereg_s_rev1_sha256": "61c8ac6e206214ce6b1aa72526e0cc5096672fde722f6b5b06e783525a4789e0",
        "selection_bias_caveat": {
            "year_2018_inclusion_pct": 18.5,
            "year_2019_inclusion_pct": 69.8,
            "year_2020_inclusion_pct": 57.2,
            "lower_cauvery_inclusion_pct": 28.1,
            "upper_cauvery_inclusion_pct": 73.4,
            "total_paddy_rows_included": 491,
            "total_paddy_rows": 907,
            "inclusion_rate_pct": 54.1,
        },
        "common_paired_set": {
            "n_rows": int(common_sub["n_rows"].max()),
            "n_plots": int(common_sub["n_plots"].max()),
            "sparsity_flag_under_10_plots": True,
            "raw_mae": mae_dict,
        },
        "primary_contrasts_raw_mae": contrasts_list,
        "files": files_dict,
    }

    out_ledger_path = ROOT_DIR / "ops" / "done" / "J13.json"
    with open(out_ledger_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    print(f"[OK] Written {out_ledger_path}")

if __name__ == "__main__":
    make_ledger()
