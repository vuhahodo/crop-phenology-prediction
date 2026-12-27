import pytest
import numpy as np
import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ext_sickle_grid import resample_and_smooth_sickle, build_73step_grid
from src.ext_sickle_decode import decode_sickle_events
from src.ext_sickle_pipeline import (
    compute_baseline_b3,
    compute_baseline_b2,
    holm_bonferroni,
)


def test_grid_builder_shape_and_smooth():
    """Verify that 5-day grid construction returns 73 points and correct shape."""
    season_start = datetime.date(2020, 1, 1)
    obs_dates = [season_start + datetime.timedelta(days=d) for d in [10, 20, 30, 45, 60, 90, 120, 150]]
    obs_ndvis = [0.2, 0.25, 0.45, 0.70, 0.80, 0.65, 0.35, 0.20]
    
    smoothed, grid_dates, grid_days, feats = resample_and_smooth_sickle(
        obs_dates, obs_ndvis, season_start, window=9, polyorder=2
    )
    assert len(grid_days) == 73
    assert len(smoothed) == 73
    assert len(grid_dates) == 73
    assert feats.shape == (73, 3)
    assert np.all(smoothed >= 0.0)
    assert np.all(smoothed <= 1.0)
    # Peak should be around day 60
    peak_day = grid_days[np.argmax(smoothed)]
    assert 50.0 <= peak_day <= 70.0


def test_grid_builder_features():
    """Verify 3-channel feature construction [NDVI, sin DOY, cos DOY]."""
    start_date = datetime.date(2019, 6, 1)
    obs_dates = [start_date + datetime.timedelta(days=d) for d in [0, 30, 60, 90, 120, 150]]
    obs_ndvis = [0.2, 0.4, 0.8, 0.7, 0.4, 0.2]
    
    smoothed, grid_dates, grid_days, feats = resample_and_smooth_sickle(
        obs_dates, obs_ndvis, start_date
    )
    assert feats.shape == (73, 3)
    assert len(grid_days) == 73
    assert len(grid_dates) == 73
    assert grid_dates[0] == start_date
    assert grid_dates[-1] == start_date + datetime.timedelta(days=72 * 5)
    
    # DOY cyclical properties
    sin_sq = feats[:, 1] ** 2
    cos_sq = feats[:, 2] ** 2
    np.testing.assert_allclose(sin_sq + cos_sq, 1.0, atol=1e-5)


def test_decode_sickle_events_normal_cycle():
    """Verify standard sequence 0 -> 1 -> 2 -> 3 -> 0 inside interval I."""
    # 73 steps, step=5
    preds = np.zeros(73, dtype=int)
    # class 1: vegetative (steps 5..8)
    preds[5:9] = 1
    # class 2: reproductive (steps 9..14)
    preds[9:15] = 2
    # class 3: ripening (steps 15..20)
    preds[15:21] = 3
    # class 0: fallow (steps 21..73)
    
    grid_days = np.arange(1, 73 * 5, 5, dtype=float)
    grid_dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=int(d)) for d in grid_days]
    interval_I = (grid_dates[2], grid_dates[25])  # inside I
    
    ev = decode_sickle_events(preds, grid_dates, grid_days, interval_I)
    assert ev["detected"] is True
    # Harvest transition is 3->0 at step 21 -> grid_days[21]
    assert ev["harvest_day"] == grid_days[21]
    # SOS transition is 0->1 at step 5 -> grid_days[5]
    assert ev["sos_day"] == grid_days[5]


def test_decode_sickle_events_boundary_discard():
    """Verify that transitions at interval boundaries are discarded as edge artifacts."""
    preds = np.zeros(73, dtype=int)
    preds[5:10] = 2
    preds[10:15] = 3
    
    grid_days = np.arange(1, 73 * 5, 5, dtype=float)
    grid_dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=int(d)) for d in grid_days]
    
    # Set interval I ending right at step 15 (where 3->0 occurs at boundary)
    interval_I = (grid_dates[2], grid_dates[15])
    ev = decode_sickle_events(preds, grid_dates, grid_days, interval_I)
    assert ev["detected"] is False
    assert np.isnan(ev["harvest_day"])


def test_decode_sickle_events_no_class2():
    """Verify that 3->0 without preceding class 2 is rejected."""
    preds = np.zeros(73, dtype=int)
    preds[5:10] = 3  # Jumps straight to 3 without 2
    preds[10:] = 0
    
    grid_days = np.arange(1, 73 * 5, 5, dtype=float)
    grid_dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=int(d)) for d in grid_days]
    interval_I = (grid_dates[0], grid_dates[30])
    ev = decode_sickle_events(preds, grid_dates, grid_days, interval_I)
    assert ev["detected"] is False
    assert np.isnan(ev["harvest_day"])


def test_baseline_b3_amplitude_rule():
    """Verify Baseline B3 amplitude crossing calculation."""
    grid_days = np.arange(1, 73 * 5, 5, dtype=float)
    grid_dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=int(d)) for d in grid_days]
    interval_I = (grid_dates[5], grid_dates[30])
    
    # Smooth bell curve
    smoothed = np.zeros(73, dtype=float)
    for k in range(5, 31):
        smoothed[k] = 0.2 + 0.6 * np.exp(-((k - 15) ** 2) / 20.0)
    
    # Peak at step 15 (day 76), value = 0.8, base = 0.2, threshold = 0.2 + 0.5 * 0.6 = 0.5
    b3_val = compute_baseline_b3(smoothed, grid_days, grid_dates, interval_I)
    assert not np.isnan(b3_val)
    assert b3_val > grid_days[15]  # Must be after peak
    
    # Flat curve test (amplitude < 0.1) -> should return np.nan
    flat_sm = np.full(73, 0.25)
    assert np.isnan(compute_baseline_b3(flat_sm, grid_days, grid_dates, interval_I))


def test_holm_bonferroni_monotonicity():
    """Verify Holm-Bonferroni step-down monotonicity and bound at 1.0."""
    p_raw = [0.001, 0.04, 0.03, 0.8]
    p_adj = holm_bonferroni(p_raw)
    assert len(p_adj) == 4
    # rank 0: 0.001 * 4 = 0.004
    assert pytest.approx(p_adj[0]) == 0.004
    # rank 1 (0.03): 0.03 * 3 = 0.09
    assert pytest.approx(p_adj[2]) == 0.09
    # rank 2 (0.04): 0.04 * 2 = 0.08, but cum_max = 0.09 -> 0.09
    assert pytest.approx(p_adj[1]) == 0.09
    # rank 3 (0.8): 0.8 * 1 = 0.8, cum_max = 0.8
    assert pytest.approx(p_adj[3]) == 0.8
    assert all(0.0 <= p <= 1.0 for p in p_adj)
