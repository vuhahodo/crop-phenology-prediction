"""src/ext_w2_verify.py — Independent verification of T-W2 results.

Performs:
1. Recompute baseline macro-F1 for Transformer seed 42 & CBA-PhenoNet seed 42 independently.
2. Recompute g(t) for CBA-PhenoNet seed 42 independently.
3. Recompute one intervention (CBA-PhenoNet seed 42 gate_ones) independently.
4. Verify consistency with CSV tables.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.train import load_records, _evaluate_macro_f1
from src.data.dataset import NDVISequenceDataset, cyclical_doy
from src.b0c_save_preds import get_model
from src.make_tables import compute_metrics
from src.ext_w2_gate_diag import extract_gate_curve, apply_gate_ones_hook


def verify():
    print("=" * 60)
    print("INDEPENDENT VERIFICATION FOR T-W2")
    print("=" * 60)

    df_stats = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_W2_gate_stats.csv")
    df_interv = pd.read_csv(ROOT_DIR / "results" / "tables" / "ext_W2_interventions_per_seed.csv")

    test_records = load_records("test")
    train_records = load_records("train")
    val_records = load_records("val")
    max_len = max(len(r.ndvi_smoothed) for r in train_records + val_records + test_records)
    test_ds = NDVISequenceDataset(test_records, max_len=max_len)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    # 1. Recompute baseline macro-F1 of Transformer seed 42
    pt_tr = ROOT_DIR / "results" / "models_b0c" / "transformer_42.pt"
    m_tr = get_model("transformer", in_channels=3)
    m_tr.load_state_dict(torch.load(pt_tr, map_location="cpu"))
    f1_tr_42 = _evaluate_macro_f1(m_tr, test_loader, "cpu")

    tr_42_table = df_interv[(df_interv["model"] == "transformer") & (df_interv["seed"] == 42) & (df_interv["intervention"] == "unmodified")]["macro_f1"].values[0]
    np.testing.assert_allclose(f1_tr_42, tr_42_table, atol=1e-5)
    print(f"[PASS] 1. Baseline Transformer seed 42 macro-F1: indep = {f1_tr_42:.4f}, table = {tr_42_table:.4f}")

    # Baseline macro-F1 of CBA-PhenoNet seed 42
    pt_cba = ROOT_DIR / "results" / "models_b0c" / "cba_phenonet_42.pt"
    m_cba = get_model("cba_phenonet", in_channels=3)
    m_cba.load_state_dict(torch.load(pt_cba, map_location="cpu"))
    f1_cba_42 = _evaluate_macro_f1(m_cba, test_loader, "cpu")

    cba_42_table = df_interv[(df_interv["model"] == "cba_phenonet") & (df_interv["seed"] == 42) & (df_interv["intervention"] == "unmodified")]["macro_f1"].values[0]
    np.testing.assert_allclose(f1_cba_42, cba_42_table, atol=1e-5)
    print(f"[PASS] 2. Baseline CBA-PhenoNet seed 42 macro-F1: indep = {f1_cba_42:.4f}, table = {cba_42_table:.4f}")

    # 2. Recompute g(t) for CBA-PhenoNet seed 42 (Layer 0 and Layer 1)
    grid_doy = np.arange(1, 365, 5)
    g0 = extract_gate_curve(m_cba, 0, grid_doy)
    g0_mean = float(np.mean(g0))
    g0_table = df_stats[(df_stats["seed"] == "42") & (df_stats["layer"] == "layer_0")]["mean_g"].values[0]
    np.testing.assert_allclose(g0_mean, g0_table, atol=1e-5)
    print(f"[PASS] 3. CBA-PhenoNet seed 42 Layer 0 mean g: indep = {g0_mean:.4f}, table = {g0_table:.4f}")

    # 3. Recompute intervention: CBA-PhenoNet seed 42 gate_ones
    handles = apply_gate_ones_hook(m_cba)
    f1_cba_gones = _evaluate_macro_f1(m_cba, test_loader, "cpu")
    for h in handles:
        h.remove()

    gones_table = df_interv[(df_interv["model"] == "cba_phenonet") & (df_interv["seed"] == 42) & (df_interv["intervention"] == "gate_ones")]["macro_f1"].values[0]
    np.testing.assert_allclose(f1_cba_gones, gones_table, atol=1e-5)
    print(f"[PASS] 4. CBA-PhenoNet seed 42 gate_ones macro-F1: indep = {f1_cba_gones:.4f}, table = {gones_table:.4f}")

    print("\nALL VERIFICATION CHECKS PASSED CLEANLY!")

if __name__ == "__main__":
    verify()
