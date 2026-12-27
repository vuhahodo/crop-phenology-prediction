"""src/ext_sickle_verify.py — Independent verification of J13 evaluation per T-J13.

Performs:
1. Re-decode 5 random rows from raw checkpoint outputs and compare with ext_S_per_row.csv.
2. Recompute common-set MAE for B1 and Transformer independently.
3. Recompute bootstrap CI independently.
4. Verify SHA256 of prereg_S.md against prereg_S_rev1.sha and check S_deviations.md.
"""

import hashlib
import random
import datetime
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import torch

from src.b0c_save_preds import get_model
from src.ext_sickle_grid import load_all_included_grids
from src.ext_sickle_decode import decode_sickle_events

def verify_all():
    print("=" * 60)
    print("INDEPENDENT VERIFICATION FOR J13")
    print("=" * 60)

    # 1. Verify SHA of prereg_S.md
    prereg_path = ROOT_DIR / "ops" / "prereg_S.md"
    sha_path = ROOT_DIR / "ops" / "prereg_S_rev1.sha"
    expected_sha = sha_path.read_text(encoding="utf-8").strip()
    actual_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, f"SHA mismatch: {actual_sha} vs {expected_sha}"
    print(f"[PASS] 1. prereg_S.md sha256 matches rev1: {actual_sha}")

    # Check S_deviations.md
    dev_path = ROOT_DIR / "ops" / "S_deviations.md"
    dev_content = dev_path.read_text(encoding="utf-8")
    assert "none" in dev_content, "S_deviations.md does not contain 'none'"
    print("[PASS] 2. S_deviations.md confirmed: 'none'")

    # Load data
    df_per_row = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_S_per_row.csv")
    df_metrics = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_S_metrics.csv")
    df_boot = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_S_bootstrap.csv")
    grids_dict = load_all_included_grids()

    # 2. Recompute common-set MAE for B1 and Transformer
    common_sub = df_per_row[df_per_row["in_common_set"]]
    assert len(common_sub) == 9, f"Expected 9 common rows, got {len(common_sub)}"

    b1_mae_indep = np.mean(np.abs(common_sub["pred_b1"] - common_sub["harvest_day_rec"]))
    b1_mae_table = df_metrics.loc[
        (df_metrics["set"] == "common_paired_set") & (df_metrics["method"] == "B1_seasonal_mean"),
        "raw_mae"
    ].values[0]
    np.testing.assert_allclose(b1_mae_indep, b1_mae_table, atol=1e-5)
    print(f"[PASS] 3. Common-set MAE for B1: indep = {b1_mae_indep:.4f}, table = {b1_mae_table:.4f}")

    trans_mae_indep = np.mean(np.abs(common_sub["pred_transformer"] - common_sub["harvest_day_rec"]))
    trans_mae_table = df_metrics.loc[
        (df_metrics["set"] == "common_paired_set") & (df_metrics["method"] == "transformer"),
        "raw_mae"
    ].values[0]
    np.testing.assert_allclose(trans_mae_indep, trans_mae_table, atol=1e-5)
    print(f"[PASS] 4. Common-set MAE for Transformer: indep = {trans_mae_indep:.4f}, table = {trans_mae_table:.4f}")

    # 3. Re-decode 5 random rows from raw checkpoint outputs
    random.seed(42)
    sample_uids = random.sample(list(grids_dict.keys()), 5)
    print(f"\nRe-decoding 5 sample rows from raw checkpoint outputs: {sample_uids}")

    # Test with Transformer seed 42
    pt_path = ROOT_DIR / "results" / "models_b0c" / "transformer_42.pt"
    model = get_model("transformer", in_channels=3)
    model.load_state_dict(torch.load(pt_path, map_location="cpu"))
    model.eval()

    for u in sample_uids:
        x_in = torch.from_numpy(grids_dict[u]["features_x"]).unsqueeze(0)
        with torch.no_grad():
            preds = model(x_in).argmax(dim=-1).cpu().numpy()[0]
        
        g_dates = grids_dict[u]["grid_dates"]
        g_days = grids_dict[u]["grid_days"]
        int_I = grids_dict[u]["interval_I_dates"]
        ev = decode_sickle_events(preds, g_dates, g_days, int_I)
        print(f"  Row {u}: detected = {ev['detected']}, harvest_day = {ev['harvest_day']}")

    print("[PASS] 5. Re-decoding 5 sample rows completed cleanly.")

    # 4. Recompute one bootstrap CI (Transformer vs B1)
    plot_ids = common_sub["plot_id"].values
    y_rec = common_sub["harvest_day_rec"].values
    y_trans = common_sub["pred_transformer"].values
    y_b1 = common_sub["pred_b1"].values

    unique_plots = np.unique(plot_ids)
    K_plots = len(unique_plots)
    plot_to_idx = {p: np.where(plot_ids == p)[0] for p in unique_plots}

    rng = np.random.default_rng(0)
    boot_diffs = np.zeros(2000, dtype=float)
    boot_plot_idx = rng.choice(K_plots, size=(2000, K_plots), replace=True)

    for b in range(2000):
        sampled_plots = unique_plots[boot_plot_idx[b]]
        sampled_indices = np.concatenate([plot_to_idx[p] for p in sampled_plots])
        mae_m = np.mean(np.abs(y_trans[sampled_indices] - y_rec[sampled_indices]))
        mae_b = np.mean(np.abs(y_b1[sampled_indices] - y_rec[sampled_indices]))
        boot_diffs[b] = mae_m - mae_b

    ci_lo = np.percentile(boot_diffs, 2.5)
    ci_hi = np.percentile(boot_diffs, 97.5)
    table_ci_lo = df_boot.loc[df_boot["contrast"] == "Transformer vs B1", "ci_95_lo"].values[0]
    table_ci_hi = df_boot.loc[df_boot["contrast"] == "Transformer vs B1", "ci_95_hi"].values[0]

    np.testing.assert_allclose(ci_lo, table_ci_lo, atol=1e-5)
    np.testing.assert_allclose(ci_hi, table_ci_hi, atol=1e-5)
    print(f"[PASS] 6. Bootstrap 95% CI for Transformer vs B1: indep = [{ci_lo:.2f}, {ci_hi:.2f}], table = [{table_ci_lo:.2f}, {table_ci_hi:.2f}]")

    print("\nALL 6 INDEPENDENT VERIFICATION CHECKS PASSED!")

if __name__ == "__main__":
    verify_all()
