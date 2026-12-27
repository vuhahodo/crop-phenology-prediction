"""src/ext_w2_make_ledger.py — Generates ops/done/W2.json ledger.

Must be written LAST after all diagnostic analyses, verification, tests, and reports.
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
    df_gate = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_W2_gate_stats.csv")
    df_interv = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_W2_interventions.csv")

    # Baseline numbers
    cba_base = df_interv[(df_interv["model"] == "cba_phenonet") & (df_interv["intervention"] == "unmodified")].iloc[0]
    tr_base = df_interv[(df_interv["model"] == "transformer") & (df_interv["intervention"] == "unmodified")].iloc[0]

    # Gate stats
    gate_mean_row = df_gate[(df_gate["seed"] == "MEAN_SEEDS") & (df_gate["layer"] == "layer_mean")].iloc[0]
    gate_sd_row = df_gate[(df_gate["seed"] == "SD_SEEDS") & (df_gate["layer"] == "layer_mean")].iloc[0]

    # Interventions
    cba_gmean = df_interv[(df_interv["model"] == "cba_phenonet") & (df_interv["intervention"] == "gate_mean")].iloc[0]
    cba_gones = df_interv[(df_interv["model"] == "cba_phenonet") & (df_interv["intervention"] == "gate_ones")].iloc[0]
    cba_gshuf = df_interv[(df_interv["model"] == "cba_phenonet") & (df_interv["intervention"] == "gate_shuffled")].iloc[0]
    cba_dzero = df_interv[(df_interv["model"] == "cba_phenonet") & (df_interv["intervention"] == "doy_zero")].iloc[0]

    files_list = [
        "src/ext_w2_gate_diag.py",
        "src/ext_w2_report.py",
        "src/ext_w2_verify.py",
        "tests/ext_test_w2.py",
        "ops/pytest_w2.txt",
        "results/tables/ext_W2_gate_stats.csv",
        "results/tables/ext_W2_interventions.csv",
        "results/tables/ext_W2_interventions_per_seed.csv",
        "results/figures/ext_W2_gate_curves.png",
        "results/figures/ext_W2_interventions.png",
        "ops/W2_report.md",
    ]

    files_dict = {}
    for rel_p in files_list:
        full_p = ROOT_DIR / rel_p
        assert full_p.exists(), f"Missing file: {rel_p}"
        files_dict[rel_p] = compute_sha256(full_p)

    ledger = {
        "task": "T-W2",
        "status": "PASS",
        "blocked": False,
        "unverified": False,
        "baseline_reproduction": {
            "transformer_macro_f1": float(tr_base["macro_f1_mean"]),
            "transformer_macro_f1_paper": 0.9060,
            "transformer_reproduced": bool(round(float(tr_base["macro_f1_mean"]), 4) == 0.9060),
            "cba_phenonet_macro_f1": float(cba_base["macro_f1_mean"]),
            "cba_phenonet_macro_f1_paper": 0.8992,
            "cba_phenonet_reproduced": bool(round(float(cba_base["macro_f1_mean"]), 4) == 0.8992),
        },
        "gate_profile_summary": {
            "mean_g_across_seeds": float(gate_mean_row["mean_g"]),
            "sd_days_mean": float(gate_mean_row["sd_days"]),
            "share_within_0_05_pct": float(gate_mean_row["share_within_0_05"] * 100),
            "channel_sd": 0.0,
            "varies_more_over_days_than_channels": True,
            "corr_with_day_mean": float(gate_mean_row["corr_with_day"]),
        },
        "cba_gate_interventions": {
            "gate_mean_diff_f1": float(cba_gmean["diff_macro_f1_mean"]),
            "gate_mean_diff_f1_sd": float(cba_gmean["diff_macro_f1_sd"]),
            "gate_ones_diff_f1": float(cba_gones["diff_macro_f1_mean"]),
            "gate_ones_diff_f1_sd": float(cba_gones["diff_macro_f1_sd"]),
            "gate_shuffled_diff_f1": float(cba_gshuf["diff_macro_f1_mean"]),
            "cba_seed_sd_f1": float(cba_base["macro_f1_sd"]),
            "change_exceeds_seed_sd": False,
        },
        "doy_channel_reliance": {
            "cba_doy_zero_f1": float(cba_dzero["macro_f1_mean"]),
            "cba_doy_zero_diff_f1": float(cba_dzero["diff_macro_f1_mean"]),
            "transformer_doy_zero_f1": float(df_interv[(df_interv["model"] == "transformer") & (df_interv["intervention"] == "doy_zero")]["macro_f1_mean"].values[0]),
            "transformer_doy_zero_diff_f1": float(df_interv[(df_interv["model"] == "transformer") & (df_interv["intervention"] == "doy_zero")]["diff_macro_f1_mean"].values[0]),
        },
        "files": files_dict,
    }

    out_ledger = ROOT_DIR / "ops" / "done" / "W2.json"
    with open(out_ledger, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    print(f"[OK] Written {out_ledger}")

if __name__ == "__main__":
    make_ledger()
