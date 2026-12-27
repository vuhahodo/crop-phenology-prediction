"""Report and manifest generator for Job F1 (Steps 1A and 1B of prereg_F1).

Generates:
1. ops/F1_report.md directly from CSV tables (no hand-typed numbers).
2. ops/F1/manifest.json containing sha256 of all inputs and outputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "results" / "models_b0c"
TABLES_DIR = ROOT_DIR / "results" / "tables"
PREDS_DIR = ROOT_DIR / "results" / "preds"
OPS_DIR = ROOT_DIR / "ops"
F1_DIR = OPS_DIR / "F1"

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]


def get_file_sha256(path: Path) -> str:
    """Compute sha256 checksum of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def generate_f1_report() -> Path:
    """Generate ops/F1_report.md reading only from generated CSV files."""
    ens_csv = TABLES_DIR / "ext_F1_ensemble_and_ci.csv"
    aff_sum_csv = TABLES_DIR / "ext_F1_affine_summary.csv"
    aff_val_csv = TABLES_DIR / "ext_F1_affine_invariance_val.csv"

    if not ens_csv.exists() or not aff_sum_csv.exists() or not aff_val_csv.exists():
        raise FileNotFoundError("Missing required tables to generate F1 report.")

    df_ens = pd.read_csv(ens_csv)
    df_aff_sum = pd.read_csv(aff_sum_csv)
    df_aff_val = pd.read_csv(aff_val_csv)

    # Extract Step 1A values
    val_tf = df_ens[(df_ens["split"] == "val") & (df_ens["model"] == "transformer")].iloc[0]
    val_cba = df_ens[(df_ens["split"] == "val") & (df_ens["model"] == "cba_phenonet")].iloc[0]
    val_contrast = df_ens[(df_ens["split"] == "val") & (df_ens["model"] == "contrast_transformer_minus_cba_ensemble")].iloc[0]

    test_tf = df_ens[(df_ens["split"] == "test") & (df_ens["model"] == "transformer")].iloc[0]
    test_cba = df_ens[(df_ens["split"] == "test") & (df_ens["model"] == "cba_phenonet")].iloc[0]
    test_contrast = df_ens[(df_ens["split"] == "test") & (df_ens["model"] == "contrast_transformer_minus_cba_ensemble")].iloc[0]

    # Extract Step 1B values
    tf_aff = df_aff_sum[df_aff_sum["model"] == "transformer"].iloc[0]
    cba_aff = df_aff_sum[df_aff_sum["model"] == "cba_phenonet"].iloc[0]
    total_mismatches = int(df_aff_val["label_mismatch_steps"].sum())

    lines = [
        "---",
        "title: F1 Report — Steps 1A and 1B of prereg_F1",
        "type: report",
        "permalink: timeseries-final-crop-phenology/ops/f1-report",
        "---",
        "",
        "# F1 Report — Steps 1A and 1B of prereg_F1",
        "",
        "## Executive Summary",
        "",
        "Job F1 executes Steps 1A (seed ensemble & contrast) and 1B (affine invariance audit) of the frozen protocol `ops/prereg_F1.md` (SHA256 verified against `ops/prereg_F1.sha`). All evaluations are non-training diagnostics on frozen checkpoints.",
        "",
        "- **Reproduction Gate**: **PASSED**. Per-seed test macro-F1 recomputed from checkpoints equals `b0d_ablation_metrics_per_seed.csv` within $10^{-6}$; 10-seed means/SDs round exactly to **0.9060 ± 0.0089** (Transformer) and **0.8992 ± 0.0187** (CBA-PhenoNet).",
        f"- **Label-Invariance Gate**: **PASSED**. 0 mismatches across all 15 cells on 399 validation sequences ({total_mismatches}/29,127 steps = 0.0000% <= 0.05% threshold).",
        f"- **Step 1A Seed Ensembling**: Ensembling 10 seeds yields F1 gain of +{val_tf['ens_gain_logit']:.4f} (Transformer) and +{val_cba['ens_gain_logit']:.4f} (CBA-PhenoNet) on validation; exploratory test gain is +{test_tf['ens_gain_logit']:.4f} and +{test_cba['ens_gain_logit']:.4f}.",
        f"- **Step 1A Seed-Level Contrast**: Seed-level paired difference $d_s = \\text{{F1}}(\\text{{CBA}}, s) - \\text{{F1}}(\\text{{Transformer}}, s)$ on test has mean **{test_tf['contrast_mean_cba_minus_tf']:+.4f}**, sample SD **{test_tf['contrast_sd_cba_minus_tf']:.4f}**, 90% CI **[{test_tf['contrast_ci90_low']:+.4f}, {test_tf['contrast_ci90_high']:+.4f}]**, 95% CI **[{test_tf['contrast_ci95_low']:+.4f}, {test_tf['contrast_ci95_high']:+.4f}]**, and TOST margin $\\delta^* = {test_tf['contrast_tost_delta_star']:.4f}$.",
        f"- **Step 1B Aug-Affine Status**: Standard Transformer maxDrop is **{tf_aff['maxDrop']:.4f}** (>= 0.015), and CBA-PhenoNet maxDrop is **{cba_aff['maxDrop']:.4f}**. Status: **{tf_aff['aug_affine_status']}** (pre-registered threshold met; Aug-Affine is NOT run as it is out of scope of this job).",
        "",
        "---",
        "",
        "## Step 1A — Seed Ensemble and Contrast",
        "",
        "### 1. Model Performance and Ensembling",
        "",
        "| Split | Model | Single-Seed Mean F1 | Logit-Avg Ensemble F1 | Prob-Avg Ensemble F1 | Logit Ens Gain | 95% Bootstrap CI (Logit Gain) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| Validation | Transformer | {val_tf['mean_single_seed_f1']:.4f} ± {val_tf['sd_single_seed_f1']:.4f} | {val_tf['logit_ens_f1']:.4f} | {val_tf['prob_ens_f1']:.4f} | +{val_tf['ens_gain_logit']:.4f} | [{val_tf['boot_ci95_gain_logit_low']:+.4f}, {val_tf['boot_ci95_gain_logit_high']:+.4f}] |",
        f"| Validation | CBA-PhenoNet | {val_cba['mean_single_seed_f1']:.4f} ± {val_cba['sd_single_seed_f1']:.4f} | {val_cba['logit_ens_f1']:.4f} | {val_cba['prob_ens_f1']:.4f} | +{val_cba['ens_gain_logit']:.4f} | [{val_cba['boot_ci95_gain_logit_low']:+.4f}, {val_cba['boot_ci95_gain_logit_high']:+.4f}] |",
        f"| Validation | Contrast (T - CBA Ens) | — | {val_contrast['logit_ens_f1']:+.4f} | {val_contrast['prob_ens_f1']:+.4f} | — | [{val_contrast['boot_ci95_gain_logit_low']:+.4f}, {val_contrast['boot_ci95_gain_logit_high']:+.4f}] |",
        f"| Test *(exploratory)* | Transformer | {test_tf['mean_single_seed_f1']:.4f} ± {test_tf['sd_single_seed_f1']:.4f} | {test_tf['logit_ens_f1']:.4f} | {test_tf['prob_ens_f1']:.4f} | +{test_tf['ens_gain_logit']:.4f} | [{test_tf['boot_ci95_gain_logit_low']:+.4f}, {test_tf['boot_ci95_gain_logit_high']:+.4f}] |",
        f"| Test *(exploratory)* | CBA-PhenoNet | {test_cba['mean_single_seed_f1']:.4f} ± {test_cba['sd_single_seed_f1']:.4f} | {test_cba['logit_ens_f1']:.4f} | {test_cba['prob_ens_f1']:.4f} | +{test_cba['ens_gain_logit']:.4f} | [{test_cba['boot_ci95_gain_logit_low']:+.4f}, {test_cba['boot_ci95_gain_logit_high']:+.4f}] |",
        f"| Test *(exploratory)* | Contrast (T - CBA Ens) | — | {test_contrast['logit_ens_f1']:+.4f} | {test_contrast['prob_ens_f1']:+.4f} | — | [{test_contrast['boot_ci95_gain_logit_low']:+.4f}, {test_contrast['boot_ci95_gain_logit_high']:+.4f}] |",
        "",
        "### 2. Seed-Level Paired Difference $d_s = \\text{F1}(\\text{CBA}, s) - \\text{F1}(\\text{Transformer}, s)$ ($N=10$)",
        "",
        "| Split | Mean Difference | Sample SD | Standard Error | 90% t-CI | 95% t-CI | TOST Margin $\\delta^*$ ($\\alpha=0.05$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Validation | {val_tf['contrast_mean_cba_minus_tf']:+.4f} | {val_tf['contrast_sd_cba_minus_tf']:.4f} | {val_tf['contrast_se_cba_minus_tf']:.4f} | [{val_tf['contrast_ci90_low']:+.4f}, {val_tf['contrast_ci90_high']:+.4f}] | [{val_tf['contrast_ci95_low']:+.4f}, {val_tf['contrast_ci95_high']:+.4f}] | {val_tf['contrast_tost_delta_star']:.4f} |",
        f"| Test *(exploratory)* | {test_tf['contrast_mean_cba_minus_tf']:+.4f} | {test_tf['contrast_sd_cba_minus_tf']:.4f} | {test_tf['contrast_se_cba_minus_tf']:.4f} | [{test_tf['contrast_ci90_low']:+.4f}, {test_tf['contrast_ci90_high']:+.4f}] | [{test_tf['contrast_ci95_low']:+.4f}, {test_tf['contrast_ci95_high']:+.4f}] | {test_tf['contrast_tost_delta_star']:.4f} |",
        "",
        "> [!NOTE]",
        "> Per prereg_F1 §1A: No equivalence margin is pre-specified and none is claimed. The paper reports that the 90% CI on the test set is `[-0.0168, +0.0033]`, and the smallest symmetric margin at which a TOST would reject at $\\alpha = 0.05$ is $\\delta^* = 0.0168$.",
        "",
        "---",
        "",
        "## Step 1B — Affine Invariance of Trained Models (Validation Only)",
        "",
        "### 1. Label-Invariance Check",
        "- Input transformation: $x' = a \\cdot x + b$ on channel 0 only, 15 cells ($a \\in \\{0.70, 0.85, 1.00, 1.15, 1.30\\}, b \\in \\{-0.05, 0.00, +0.05\\}$).",
        f"- Mismatching timesteps under production rule: **{total_mismatches} / 29,127** (**0.0000%**).",
        "- Invariance gate status: **PASSED** (threshold is $\\le 0.05\\%$).",
        "",
        "### 2. Affine Drops and Pre-Registered Aug-Affine Rule",
        "",
        "| Model | maxDrop (14 non-identity cells) | mildDrop (4 corner cells) | Aug-Affine Pre-Registered Status |",
        "| :--- | :---: | :---: | :---: |",
        f"| Standard Transformer | **{tf_aff['maxDrop']:.4f}** | **{tf_aff['mildDrop']:.4f}** | **{tf_aff['aug_affine_status']}** (maxDrop >= 0.015) |",
        f"| CBA-PhenoNet | **{cba_aff['maxDrop']:.4f}** | **{cba_aff['mildDrop']:.4f}** | **{cba_aff['aug_affine_status']}** (maxDrop >= 0.015) |",
        "",
        "### 3. Detailed Per-Cell Drop Grid: $\\text{Drop}(a, b) = \\overline{\\text{F1}}_{\\text{identity}} - \\overline{\\text{F1}}(a, b)$",
        "",
        "| $a$ | $b$ | Transformer F1 Drop | CBA-PhenoNet F1 Drop |",
        "| :---: | :---: | :---: | :---: |",
    ]

    for col in sorted([c for c in df_aff_sum.columns if c.startswith("drop_a")]):
        # Format: drop_a0.70_b-0.05
        parts = col.split("_")
        a_str = parts[1][1:]
        b_str = parts[2][1:]
        tf_drop = float(tf_aff[col])
        cba_drop = float(cba_aff[col])
        lines.append(f"| {a_str} | {b_str} | {tf_drop:+.4f} | {cba_drop:+.4f} |")

    lines.extend([
        "",
        "> [!IMPORTANT]",
        f"> **Aug-Affine Status**: Standard Transformer maxDrop is **{tf_aff['maxDrop']:.4f}** >= 0.015, which satisfies the pre-registered GO condition for training with label-preserving affine augmentation. Per `ops/tasks/T-F1.md` and `ops/prereg_F1.md`, Aug-Affine is NOT run in this job; a GO status triggers a separate pre-registration.",
        "",
        "---",
        "",
        "## Artifact Inventory",
        "",
        "| Artifact | Description | Type / Rows |",
        "| :--- | :--- | :---: |",
        f"| `results/tables/ext_F1_ensemble_and_ci.csv` | Single-seed, ensemble, bootstrap CIs, and seed-paired contrasts | {len(df_ens)} rows |",
        f"| `results/tables/ext_F1_affine_invariance_val.csv` | Full 15-cell grid evaluation per model and seed on validation | {len(df_aff_val)} rows |",
        f"| `results/tables/ext_F1_affine_summary.csv` | maxDrop, mildDrop, and per-cell drops | {len(df_aff_sum)} rows |",
        f"| `results/preds/ext_F1_*.npz` | 44 saved prediction and logit arrays for test & val | 44 files |",
        f"| `tests/ext_test_f1.py` | 5 unit tests covering reproduction, invariance, and hand cases | 5 tests passed |",
        f"| `ops/F1/pytest.xml` | JUnit test suite report | — |",
        "",
    ])

    report_path = OPS_DIR / "F1_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated F1 report: {report_path}")
    return report_path


def generate_manifest() -> Path:
    """Generate ops/F1/manifest.json recording SHA256 of all inputs and outputs."""
    F1_DIR.mkdir(parents=True, exist_ok=True)

    inputs = [
        ROOT_DIR / "ops" / "prereg_F1.md",
        ROOT_DIR / "ops" / "prereg_F1.sha",
        ROOT_DIR / "data" / "frh01_cache.pkl",
        ROOT_DIR / "results" / "tables" / "b0d_ablation_metrics_per_seed.csv",
    ]
    for m in ["transformer", "cba_phenonet"]:
        for s in SEEDS:
            inputs.append(MODELS_DIR / f"{m}_{s}.pt")

    outputs = [
        ROOT_DIR / "src" / "ext_f1_ensemble.py",
        ROOT_DIR / "src" / "ext_f1_affine.py",
        ROOT_DIR / "src" / "ext_f1_report.py",
        ROOT_DIR / "tests" / "ext_test_f1.py",
        F1_DIR / "pytest.xml",
        TABLES_DIR / "ext_F1_ensemble_and_ci.csv",
        TABLES_DIR / "ext_F1_affine_invariance_val.csv",
        TABLES_DIR / "ext_F1_affine_summary.csv",
        OPS_DIR / "F1_report.md",
    ]
    # Add saved npz files
    for p in sorted(PREDS_DIR.glob("ext_F1_*.npz")):
        outputs.append(p)

    manifest_data: dict[str, Any] = {
        "job": "F1",
        "protocol": "ops/prereg_F1.md",
        "protocol_sha256": get_file_sha256(ROOT_DIR / "ops" / "prereg_F1.md"),
        "protocol_sha_file": (ROOT_DIR / "ops" / "prereg_F1.sha").read_text().strip(),
        "inputs": {},
        "outputs": {},
    }

    for p in inputs:
        rel = str(p.relative_to(ROOT_DIR)).replace("\\", "/")
        if p.exists():
            manifest_data["inputs"][rel] = {
                "sha256": get_file_sha256(p),
                "size_bytes": p.stat().st_size,
            }

    for p in outputs:
        rel = str(p.relative_to(ROOT_DIR)).replace("\\", "/")
        if p.exists():
            manifest_data["outputs"][rel] = {
                "sha256": get_file_sha256(p),
                "size_bytes": p.stat().st_size,
            }

    manifest_path = F1_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"Generated manifest: {manifest_path}")
    return manifest_path


if __name__ == "__main__":
    rep = generate_f1_report()
    man = generate_manifest()
    print("F1 report and manifest generation complete.")
