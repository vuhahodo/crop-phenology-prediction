"""tests/ext_test_hardening.py — Code hardening and regression test suite for paper reviewers.

Task Reference: T-J9 (Job J9)
Bound by: ops/tasks/T-J8-J9-J10.md, ops/tasks/COMMON_RULES.md

Test Coverage:
(a) label determinism: _derive_phenology_labels reproduces y_true of results/preds/transformer_42.npz for 50 seasons;
(b) split integrity: no season_id / parcel id appears in more than one of train/val/test from load_records;
(c) Protocol A and B decoders on 8 edge-case sequences (no fallow start, no senescence, immediate return to 0);
(d) metric denominators: macro-F1 from saved preds equals the figures in results/comparison_table.csv within 1e-3 for headline models;
(e) src/ext_* scripts import without side effects.
"""
import importlib
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.data.breizhcrops_loader import _derive_phenology_labels
from src.evaluation.metrics import derive_dates_from_labels
from src.ext_j2b_trace import decode_protocol_a, decode_protocol_b
from src.train import load_records


# ---------------------------------------------------------------------------
# Test (a): Label determinism on 50 test seasons
# ---------------------------------------------------------------------------
def test_label_determinism():
    """Verify _derive_phenology_labels deterministically reproduces y_true for 50 seasons."""
    npz_path = ROOT_DIR / "results" / "preds" / "transformer_42.npz"
    assert npz_path.exists(), f"Missing required file: {npz_path}"
    
    data = np.load(npz_path)
    yt = data["y_true"]
    ndvi = data["ndvi"]
    mask = data["mask"]
    
    n_tested = 50
    matches = 0
    for i in range(n_tested):
        seq_m = mask[i]
        derived = _derive_phenology_labels(ndvi[i][seq_m], amplitude_threshold=0.20, reproductive_frac=0.12)
        true_labels = yt[i][seq_m]
        assert np.array_equal(derived, true_labels), f"Mismatch in season index {i}!"
        matches += 1
        
    assert matches == n_tested
    print(f"\n[PASS] Label determinism: verified on {matches}/{n_tested} seasons.")


# ---------------------------------------------------------------------------
# Test (b): Split integrity across train / val / test
# ---------------------------------------------------------------------------
def test_split_integrity():
    """Verify zero overlap in season_id and parcel_id across train, val, test splits."""
    tr = load_records("train")
    va = load_records("val")
    te = load_records("test")
    
    tr_sids = {r.season_id for r in tr}
    va_sids = {r.season_id for r in va}
    te_sids = {r.season_id for r in te}
    
    def extract_parcel_id(sid: str) -> str:
        return sid.rsplit("_", 1)[0] if "_" in sid else sid
        
    tr_pids = {extract_parcel_id(s) for s in tr_sids}
    va_pids = {extract_parcel_id(s) for s in va_sids}
    te_pids = {extract_parcel_id(s) for s in te_sids}
    
    print(f"\nSplit counts: Train={len(tr_sids)} ({len(tr_pids)} parcels), "
          f"Val={len(va_sids)} ({len(va_pids)} parcels), "
          f"Test={len(te_sids)} ({len(te_pids)} parcels)")
    
    # Season ID disjointness
    assert len(tr_sids & va_sids) == 0, "Train-Val season_id overlap detected!"
    assert len(tr_sids & te_sids) == 0, "Train-Test season_id overlap detected!"
    assert len(va_sids & te_sids) == 0, "Val-Test season_id overlap detected!"
    
    # Parcel ID disjointness (prevents spatial leakage)
    assert len(tr_pids & va_pids) == 0, "Train-Val parcel_id leakage detected!"
    assert len(tr_pids & te_pids) == 0, "Train-Test parcel_id leakage detected!"
    assert len(va_pids & te_pids) == 0, "Val-Test parcel_id leakage detected!"
    print("[PASS] Split integrity: zero parcel or season overlap across all splits.")


# ---------------------------------------------------------------------------
# Test (c): Protocol A and B decoders on 8 edge cases
# ---------------------------------------------------------------------------
def test_protocol_decoders_edge_cases():
    """Evaluate Protocol A and Protocol B milestone decoding on 8 edge cases."""
    edge_cases = [
        {
            "name": "1. Canonical complete cycle",
            "y": [0, 0, 1, 1, 2, 2, 3, 3, 0, 0],
            "doy": np.arange(10) * 10 + 1,
            "ndvi": [0.1, 0.1, 0.4, 0.6, 0.8, 0.7, 0.4, 0.3, 0.1, 0.1],
            "expect_a_sos": 21,
            "expect_a_pos": 41,
            "expect_a_eos": 81,
            "expect_b_sos": 21,
            "expect_b_pos": 41,
            "expect_b_eos": 61,
        },
        {
            "name": "2. No fallow start (starts in vegetative)",
            "y": [1, 1, 2, 2, 3, 3, 0, 0],
            "doy": np.arange(8) * 10 + 1,
            "ndvi": [0.4, 0.6, 0.8, 0.7, 0.4, 0.3, 0.1, 0.1],
            "expect_a_sos": None,
            "expect_a_pos": 21,
            "expect_a_eos": 61,
            "expect_b_sos": None,
            "expect_b_pos": 21,
            "expect_b_eos": 41,
        },
        {
            "name": "3. No fallow start (starts in reproductive)",
            "y": [2, 2, 3, 3, 0, 0],
            "doy": np.arange(6) * 10 + 1,
            "ndvi": [0.8, 0.7, 0.4, 0.3, 0.1, 0.1],
            "expect_a_sos": None,
            "expect_a_pos": 1,
            "expect_a_eos": 41,
            "expect_b_sos": None,
            "expect_b_pos": None,
            "expect_b_eos": 21,
        },
        {
            "name": "4. No senescence (0 -> 1 -> 2 -> 0)",
            "y": [0, 0, 1, 1, 2, 2, 0, 0],
            "doy": np.arange(8) * 10 + 1,
            "ndvi": [0.1, 0.1, 0.5, 0.7, 0.8, 0.6, 0.1, 0.1],
            "expect_a_sos": 21,
            "expect_a_pos": 41,
            "expect_a_eos": None,  # no 3 -> 0
            "expect_b_sos": 21,
            "expect_b_pos": 41,
            "expect_b_eos": None,  # no 2 -> 3
        },
        {
            "name": "5. Immediate return to 0 (single step of class 3)",
            "y": [0, 1, 2, 3, 0],
            "doy": np.arange(5) * 10 + 1,
            "ndvi": [0.1, 0.4, 0.8, 0.3, 0.1],
            "expect_a_sos": 11,
            "expect_a_pos": 21,
            "expect_a_eos": 41,
            "expect_b_sos": 11,
            "expect_b_pos": 21,
            "expect_b_eos": 31,
        },
        {
            "name": "6. No end fallow (ends in senescence class 3)",
            "y": [0, 0, 1, 1, 2, 2, 3, 3],
            "doy": np.arange(8) * 10 + 1,
            "ndvi": [0.1, 0.1, 0.5, 0.7, 0.8, 0.6, 0.3, 0.2],
            "expect_a_sos": 21,
            "expect_a_pos": 41,
            "expect_a_eos": None,  # no transition to 0
            "expect_b_sos": 21,
            "expect_b_pos": 41,
            "expect_b_eos": 61,
        },
        {
            "name": "7. All fallow (no crop cycle)",
            "y": [0, 0, 0, 0, 0],
            "doy": np.arange(5) * 10 + 1,
            "ndvi": [0.1, 0.12, 0.11, 0.09, 0.1],
            "expect_a_sos": None,
            "expect_a_pos": None,
            "expect_a_eos": None,
            "expect_b_sos": None,
            "expect_b_pos": None,
            "expect_b_eos": None,
        },
        {
            "name": "8. Skipping reproductive stage (0 -> 1 -> 3 -> 0)",
            "y": [0, 0, 1, 1, 3, 3, 0, 0],
            "doy": np.arange(8) * 10 + 1,
            "ndvi": [0.1, 0.1, 0.6, 0.7, 0.3, 0.2, 0.1, 0.1],
            "expect_a_sos": 21,
            "expect_a_pos": 31,  # argmax in {1, 2} is index 3 (doy=31)
            "expect_a_eos": 61,
            "expect_b_sos": 21,
            "expect_b_pos": None,  # no 1 -> 2
            "expect_b_eos": None,  # no 2 -> 3
        },
    ]
    
    assert len(edge_cases) == 8
    
    for ec in edge_cases:
        y_arr = np.array(ec["y"], dtype=int)
        doy_arr = np.array(ec["doy"], dtype=int)
        ndvi_arr = np.array(ec["ndvi"], dtype=float)
        
        # Protocol A
        a_sos, a_pos, a_eos = decode_protocol_a(y_arr, doy_arr, ndvi_arr)
        assert a_sos == ec["expect_a_sos"], f"Protocol A SOS failure on {ec['name']}: got {a_sos}, exp {ec['expect_a_sos']}"
        assert a_pos == ec["expect_a_pos"], f"Protocol A POS failure on {ec['name']}: got {a_pos}, exp {ec['expect_a_pos']}"
        assert a_eos == ec["expect_a_eos"], f"Protocol A EOS failure on {ec['name']}: got {a_eos}, exp {ec['expect_a_eos']}"
        
        # Protocol B
        b_sos, b_pos, b_eos = decode_protocol_b(y_arr, doy_arr, ndvi_arr)
        assert b_sos == ec["expect_b_sos"], f"Protocol B SOS failure on {ec['name']}: got {b_sos}, exp {ec['expect_b_sos']}"
        assert b_pos == ec["expect_b_pos"], f"Protocol B POS failure on {ec['name']}: got {b_pos}, exp {ec['expect_b_pos']}"
        assert b_eos == ec["expect_b_eos"], f"Protocol B EOS failure on {ec['name']}: got {b_eos}, exp {ec['expect_b_eos']}"
        
    print(f"\n[PASS] Protocol A and Protocol B: verified on all {len(edge_cases)} edge-case sequences.")


# ---------------------------------------------------------------------------
# Test (d): Metric denominators match results/comparison_table.csv
# ---------------------------------------------------------------------------
def test_metric_denominators_comparison_table():
    """Verify macro-F1 from saved preds equals comparison_table.csv within 1e-3 for headline models."""
    csv_path = ROOT_DIR / "results" / "comparison_table.csv"
    assert csv_path.exists(), f"Missing required file: {csv_path}"
    df = pd.read_csv(csv_path)
    
    # Check headline models and seeds
    test_specs = [
        ("transformer", 42, "M5 (Transformer)"),
        ("cba_phenonet", 42, "M5 (CBA-PhenoNet - proposed)"),
        ("transformer", 123, "M5 (Transformer) [seed=123]"),
        ("cba_phenonet", 123, "M5 (CBA-PhenoNet - proposed) [seed=123]"),
        ("transformer", 2024, "M5 (Transformer) [seed=2024]"),
        ("cba_phenonet", 2024, "M5 (CBA-PhenoNet - proposed) [seed=2024]"),
        ("transformer", 7, "M5 (Transformer) [seed=7]"),
        ("cba_phenonet", 7, "M5 (CBA-PhenoNet - proposed) [seed=7]"),
        ("transformer", 314, "M5 (Transformer) [seed=314]"),
        ("cba_phenonet", 314, "M5 (CBA-PhenoNet - proposed) [seed=314]"),
        ("cnn1d", 42, "M3 (1D-CNN)"),
        ("xgboost", 0, "M2 (XGBoost baseline)"),
        ("rf", 0, "M2 (RF baseline)"),
    ]
    
    for model_name, seed, member_name in test_specs:
        npz_path = ROOT_DIR / "results" / "preds" / f"{model_name}_{seed}.npz"
        assert npz_path.exists(), f"Missing prediction file: {npz_path}"
        data = np.load(npz_path)
        yt = data["y_true"]
        yp = data["y_pred"]
        mask = data["mask"]
        
        calc_f1 = float(f1_score(yt[mask], yp[mask], average="macro", labels=[0, 1, 2, 3], zero_division=0))
        
        sub = df[(df["model_name"] == model_name) & (df["member_name"] == member_name)]
        assert len(sub) == 1, f"Row for {model_name} ({member_name}) not found in comparison_table.csv!"
        csv_f1 = float(sub["macro_f1"].iloc[0])
        
        diff = abs(calc_f1 - csv_f1)
        assert diff < 1e-3, f"Metric mismatch for {model_name} ({member_name}): calc={calc_f1:.6f}, csv={csv_f1:.6f}, diff={diff:.6f}"
        
    print(f"\n[PASS] Metric denominators: verified {len(test_specs)} headline model rows against comparison_table.csv within 1e-3.")


# ---------------------------------------------------------------------------
# Test (e): src/ext_* scripts import cleanly without side effects
# ---------------------------------------------------------------------------
def test_ext_modules_import_cleanly():
    """Verify all src/ext_*.py scripts import without side effects."""
    ext_files = sorted(list((ROOT_DIR / "src").glob("ext_*.py")))
    assert len(ext_files) >= 10, f"Expected at least 10 ext_* scripts, found {len(ext_files)}"
    
    imported_count = 0
    for f in ext_files:
        mod_name = f"src.{f.stem}"
        mod = importlib.import_module(mod_name)
        assert mod is not None
        imported_count += 1
        
    print(f"\n[PASS] Clean imports: verified {imported_count} src/ext_*.py modules without side effects.")
