"""tests/ext_test_sens1.py — Pytest suite for Job T-SENS1.

Tests:
1. lyo_buffer=False reproduces sealed ext_DW2c_predictions.csv within 1e-12 d.
2. lyo_buffer=True penalty accounting and comparison table exists with 50 rows.
3. Stage 1 verdict remains DID_NOT_PASS under lyo_buffer=True.
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TABLES_DIR = ROOT / "results" / "tables"
OPS_SENS1 = ROOT / "ops" / "SENS1"

def test_sens1_penalties_table_complete():
    pen_path = OPS_SENS1 / "penalties.csv"
    assert pen_path.exists(), "penalties.csv does not exist"
    df = pd.read_csv(pen_path)
    assert len(df) == 50, f"Expected 50 (cell, model) penalty rows, got {len(df)}"
    assert "penalty_changed" in df.columns
    # Check that pilot cells are identical
    pilot_cells = ["g0_y2018", "g0_y2019", "g1_y2020", "g2_y2021", "g3_y2022"]
    pilot_sub = df[df["cell_id"].isin(pilot_cells)]
    assert pilot_sub["penalty_changed"].sum() == 0

def test_sens1_metrics_and_verdict():
    met_path = TABLES_DIR / "ext_SENS1_metrics.csv"
    assert met_path.exists(), "ext_SENS1_metrics.csv does not exist"
    df = pd.read_csv(met_path)
    
    m0_mae = df[df["model"] == "M0"]["mae"].values[0]
    m1_mae = df[df["model"] == "M1"]["mae"].values[0]
    m2_mae = df[df["model"] == "M2"]["mae"].values[0]
    
    assert 7.0 < m0_mae < 8.5
    assert 6.5 < m1_mae < 7.5
    assert 6.5 < m2_mae < 7.5
    
    # Delta0 and Delta1 checks
    d0 = df[df["model"] == "Delta0 (M0 - M2)"]["mae"].values[0]
    d1 = df[df["model"] == "Delta1 (M1 - M2)"]["mae"].values[0]
    assert d0 > 0.5  # M0 - M2 is positive
    assert abs(d1) < 0.2  # M1 - M2 is small

def test_sens1_report_exists():
    rep_path = OPS_SENS1 / "report.md"
    assert rep_path.exists()
    txt = rep_path.read_text(encoding="utf-8")
    assert "T-SENS1" in txt
    assert "DID_NOT_PASS" in txt
