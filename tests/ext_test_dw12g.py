"""tests/ext_test_dw12g.py — Unit tests for DW12 Stage 1 extraction & rule audit.

Required test cases per ops/tasks/T-DW12.md:
- Hand example
- Ties in maximum NDVI
- Flat curve (amplitude < 0.15)
- Edge peak (peak_idx < 2 or > 70)
- No class-1 step (degenerate season)
Plus:
- Label equivalence on all 426 real curves
- Protocol A decoder behavior on edge-censored curves
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.ext_dw12g_stage1 import (
    extract_milestones_and_diagnostics,
    get_obs_window_and_run,
    process_dw2_cohort,
)
from src.ext_c1_rule import generate_rule_diagnostics
from src.data.breizhcrops_loader import _derive_phenology_labels

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_hand_example():
    """Hand-calculated example on a synthetic 10-step sequence.

    Steps t = 0..9, DOY = [1, 6, 11, 16, 21, 26, 31, 36, 41, 46].
    NDVI = [0.1, 0.2, 0.4, 0.8, 1.0, 0.8, 0.4, 0.2, 0.1, 0.1]
    min = 0.1, max = 1.0, amplitude = 0.9.
    threshold = 0.1 + 0.20 * 0.9 = 0.28.
    peak_idx = 4 (NDVI = 1.0).
    above threshold (>= 0.28): t in [2, 6] (NDVI: 0.4, 0.8, 1.0, 0.8, 0.4).
    s = 2, e = 6.
    season_len = e - s = 4.
    half = max(1, floor(0.12 * 4)) = 1.
    r0 = max(s, peak - half) = max(2, 4 - 1) = 3.
    r1 = min(e, peak + half) = min(6, 4 + 1) = 5.

    Labels:
      t in [0, 1]: 0
      t in [2, 2]: 1 ([s, r0) = [2, 3))
      t in [3, 5]: 2 ([r0, r1] = [3, 5])
      t in [6, 6]: 3 ((r1, e] = [6, 6])
      t in [7, 9]: 0
      Expected labels: [0, 0, 1, 2, 2, 2, 3, 0, 0, 0]

    DOY:
      s_doy = doy[2] = 11
      p_doy = doy[4] = 21
      r0_doy = doy[3] = 16
      r1_doy = doy[5] = 26
      e_doy = doy[6] = 31

    Protocol A:
      SOS_A: leaves 0 at t=2 -> doy[2] = 11
      POS_A: max NDVI in class 1-2 (indices 2,3,4,5) -> max at t=4 -> doy[4] = 21
      EOS_A: 3 -> 0 transition at t=7 -> doy[7] = 36

    OBS support:
      obs = [1, 1, 0, 1, 1, 0, 1, 1, 1, 1]
      Around s=2 (window [0, 4]): obs = [1, 1, 0, 1, 1] -> share = 4/5 = 0.8
      obs[s] = 0 -> isolated zero at 2 -> run = 1
      Around p=4 (window [2, 6]): obs = [0, 1, 1, 0, 1] -> share = 3/5 = 0.6
      obs[p] = 1 -> directly observed -> run = 0
    """
    ndvi = np.array([0.1, 0.2, 0.4, 0.8, 1.0, 0.8, 0.4, 0.2, 0.1, 0.1])
    doy = np.array([1, 6, 11, 16, 21, 26, 31, 36, 41, 46])
    obs = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 1])

    res = extract_milestones_and_diagnostics(ndvi, doy, obs)

    assert res["amplitude"] == pytest.approx(0.9)
    assert res["threshold"] == pytest.approx(0.28)
    assert res["s"] == 2
    assert res["p"] == 4
    assert res["r0"] == 3
    assert res["r1"] == 5
    assert res["e"] == 6

    assert res["s_doy"] == 11
    assert res["p_doy"] == 21
    assert res["r0_doy"] == 16
    assert res["r1_doy"] == 26
    assert res["e_doy"] == 31

    assert np.array_equal(res["labels"], [0, 0, 1, 2, 2, 2, 3, 0, 0, 0])

    assert res["SOS_A"] == 11
    assert res["POS_A"] == 21
    assert res["EOS_A"] == 36
    assert res["SOS_A_idx"] == 2
    assert res["POS_A_idx"] == 4
    assert res["EOS_A_idx"] == 7

    assert res["obs_share_s"] == pytest.approx(0.8)
    assert res["run_s"] == 1.0
    assert res["obs_share_p"] == pytest.approx(0.6)
    assert res["run_p"] == 0.0

    assert res["s_edge_censored"] is False
    assert res["e_edge_censored"] is False
    assert res["edge_censored"] is False


def test_ties():
    """Ties in peak NDVI: rule specifies first argmax."""
    T = 73
    ndvi = np.full(T, 0.1)
    doy = np.arange(1, 1 + 5 * T, 5)
    obs = np.ones(T, dtype=int)

    # Identical peak values at index 25 and index 30
    ndvi[20:25] = np.linspace(0.2, 0.8, 5)
    ndvi[25] = 0.9
    ndvi[26:30] = 0.85
    ndvi[30] = 0.9  # Tie with 25
    ndvi[31:36] = np.linspace(0.8, 0.2, 5)

    res = extract_milestones_and_diagnostics(ndvi, doy, obs)
    # np.argmax returns first occurrence
    assert res["p"] == 25
    assert res["p_doy"] == doy[25]
    assert res["POS_A"] == doy[25]


def test_flat_curve():
    """Flat curve: seasonal amplitude < 0.15 -> undefined."""
    T = 73
    ndvi = np.full(T, 0.3)
    ndvi[30:40] = 0.40  # max - min = 0.10 < 0.15
    doy = np.arange(1, 1 + 5 * T, 5)
    obs = np.ones(T, dtype=int)

    res = extract_milestones_and_diagnostics(ndvi, doy, obs)
    assert res["amplitude"] == pytest.approx(0.10)
    assert res["flag_amplitude"] is True
    assert res["eligible"] is False
    assert res["undefined"] is True
    assert "amplitude<0.15" in res["undefined_reason"]


def test_edge_peak():
    """Edge peak: peak_idx < 2 or > 70 -> undefined."""
    T = 73
    doy = np.arange(1, 1 + 5 * T, 5)
    obs = np.ones(T, dtype=int)

    # Peak at index 0 (< 2)
    ndvi_left = np.linspace(0.9, 0.2, T)
    res_left = extract_milestones_and_diagnostics(ndvi_left, doy, obs)
    assert res_left["p"] == 0
    assert res_left["flag_edge_peak"] is True
    assert res_left["eligible"] is False
    assert res_left["undefined"] is True
    assert "edge_peak(p=0)" in res_left["undefined_reason"]

    # Peak at index 72 (> 70)
    ndvi_right = np.linspace(0.2, 0.9, T)
    res_right = extract_milestones_and_diagnostics(ndvi_right, doy, obs)
    assert res_right["p"] == 72
    assert res_right["flag_edge_peak"] is True
    assert res_right["eligible"] is False
    assert res_right["undefined"] is True
    assert "edge_peak(p=72)" in res_right["undefined_reason"]


def test_no_class_1_step():
    """Degenerate season: reproductive window covers start -> no class 1 step."""
    T = 73
    doy = np.arange(1, 1 + 5 * T, 5)
    obs = np.ones(T, dtype=int)

    # Construct a curve where peak is very close to s so r0 == s
    # e.g., s = 10, peak = 10, e = 30
    ndvi = np.full(T, 0.1)
    ndvi[10] = 0.8  # sharp peak at left edge of season
    ndvi[11:31] = np.linspace(0.7, 0.3, 20)
    ndvi[31:] = 0.1

    res = extract_milestones_and_diagnostics(ndvi, doy, obs)
    assert res["s"] == 10
    assert res["p"] == 10
    assert res["r0"] == 10  # r0 == s -> class 1 range [s, r0) is empty
    assert res["flag_no_class_1"] is True
    assert res["eligible"] is False
    assert res["undefined"] is True
    assert "no_class_1" in res["undefined_reason"]


def test_no_class_3_step():
    """Degenerate season: reproductive window covers end -> no class 3 step."""
    T = 73
    doy = np.arange(1, 1 + 5 * T, 5)
    obs = np.ones(T, dtype=int)

    # Curve where peak is at the right edge of season so r1 == e
    ndvi = np.full(T, 0.1)
    ndvi[10:30] = np.linspace(0.3, 0.7, 20)
    ndvi[30] = 0.8  # sharp peak at right edge of season
    ndvi[31:] = 0.1

    res = extract_milestones_and_diagnostics(ndvi, doy, obs)
    assert res["e"] == 30
    assert res["p"] == 30
    assert res["r1"] == 30  # r1 == e -> class 3 range (r1, e] is empty
    assert res["flag_no_class_3"] is True
    assert res["eligible"] is False
    assert res["undefined"] is True
    assert "no_class_3" in res["undefined_reason"]


def test_edge_censoring_and_decoder_undefined():
    """Season edge censoring: s == 0 -> SOS_A undefined; e == 72 -> EOS_A undefined."""
    T = 73
    doy = np.arange(1, 1 + 5 * T, 5)
    obs = np.ones(T, dtype=int)

    # Curve with s == 0
    ndvi_s0 = np.full(T, 0.1)
    ndvi_s0[0:30] = np.linspace(0.5, 0.9, 30)
    ndvi_s0[30:50] = np.linspace(0.9, 0.1, 20)

    res_s0 = extract_milestones_and_diagnostics(ndvi_s0, doy, obs)
    assert res_s0["s"] == 0
    assert res_s0["s_edge_censored"] is True
    assert res_s0["SOS_A"] is None

    # Curve with e == 72
    ndvi_e72 = np.full(T, 0.1)
    ndvi_e72[20:45] = np.linspace(0.1, 0.9, 25)
    ndvi_e72[45:73] = np.linspace(0.9, 0.5, 28)

    res_e72 = extract_milestones_and_diagnostics(ndvi_e72, doy, obs)
    assert res_e72["e"] == 72
    assert res_e72["e_edge_censored"] is True
    assert res_e72["EOS_A"] is None


def test_obs_window_and_run_edge_cases():
    """Verify get_obs_window_and_run for various gap patterns."""
    obs = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0])
    # idx = 0: obs is 0, run = 2 (indices 0, 1), window [0, 2] -> [0, 0, 1] -> share = 1/3
    share, run = get_obs_window_and_run(obs, 0)
    assert share == pytest.approx(1 / 3)
    assert run == 2.0

    # idx = 2: obs is 1, run = 0, window [0, 4] -> [0, 0, 1, 1, 0] -> share = 2/5
    share, run = get_obs_window_and_run(obs, 2)
    assert share == pytest.approx(2 / 5)
    assert run == 0.0

    # idx = 5: obs is 0, run = 3 (indices 4, 5, 6), window [3, 7] -> [1, 0, 0, 0, 1] -> share = 2/5
    share, run = get_obs_window_and_run(obs, 5)
    assert share == pytest.approx(2 / 5)
    assert run == 3.0

    # None / NaN
    share, run = get_obs_window_and_run(obs, None)
    assert np.isnan(share)
    assert np.isnan(run)


def test_loader_rule_equivalence_all_426_curves():
    """Verify on all 426 real curves that loader and c1 rule give 100% identical labels."""
    csv_path = ROOT_DIR / "data" / "external" / "s2" / "dw2_model_input.csv"
    assert csv_path.exists(), f"Missing input file {csv_path}"

    df = pd.read_csv(csv_path)
    assert len(df) == 426

    ndvi_cols = [f"ndvi_{t}" for t in range(73)]
    mismatches = 0
    for _, row in df.iterrows():
        ndvi = row[ndvi_cols].values.astype(float)
        l_loader = _derive_phenology_labels(ndvi)
        l_rule = generate_rule_diagnostics(ndvi)["labels"]
        if not np.array_equal(l_loader, l_rule):
            mismatches += 1

    assert mismatches == 0, f"Found {mismatches} label mismatches across 426 curves!"
