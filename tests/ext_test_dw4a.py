"""Unit and property tests for DW4A weather data pipeline.

Tests:
1. Hand-checked G(d) and monthly means on a small synthetic series including leap year (2020)
2. Merge precedence: recent overrides historical on overlap; disagreement counting
3. Gap rule: linear interpolation only for gaps <= 3 days; gaps > 3 days remain NaN
4. The 30 km rule: distance threshold enforcement and actual station distribution
5. Label-blindness: mapping and features depend strictly on coordinates/weather, not on labels
"""

import numpy as np
import pandas as pd
import pytest

from src.ext_dw4_weather import (
    compute_weather_features_for_station_year,
    haversine_km,
    interpolate_small_gaps,
    map_phenology_to_climate,
    merge_historical_and_recent,
)


def test_synthetic_features_leap_year():
    """Hand-checked G(d) and monthly means on a known synthetic series for leap year 2020."""
    # 2020 has 366 days
    dates = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    assert len(dates) == 366
    
    # Construct a simple known temperature profile:
    # Day 1..31 (Jan): constant -2.0 C -> GDD = 0
    # Day 32..60 (Feb, 29 days in 2020): constant 2.0 C -> GDD = 29 * 2.0 = 58.0
    # Day 61..91 (Mar, 31 days): constant 4.0 C -> GDD = 31 * 4.0 = 124.0
    # Day 92..121 (Apr, 30 days): constant 6.0 C -> GDD = 30 * 6.0 = 180.0
    # Day 122..152 (May, 31 days): constant 8.0 C -> GDD = 31 * 8.0 = 248.0
    # Rest of year: constant 10.0 C
    
    vals = np.zeros(366)
    vals[0:31] = -2.0       # Jan (31 days)
    vals[31:60] = 2.0       # Feb (29 days, DOY 32..60)
    vals[60:91] = 4.0       # Mar (31 days, DOY 61..91)
    vals[91:121] = 6.0      # Apr (30 days, DOY 92..121)
    vals[121:152] = 8.0     # May (31 days, DOY 122..152)
    vals[152:] = 10.0
    
    series = pd.Series(vals, index=dates)
    feats = compute_weather_features_for_station_year(series, 2020)
    
    # Hand calculations:
    # G(60): Jan (31 * 0) + Feb (29 * 2) = 58.0
    assert pytest.approx(feats["G_60"], 1e-4) == 58.0
    
    # G(90): DOY 1..90. Jan (0) + Feb (58) + Mar first 30 days (30 * 4 = 120) = 178.0
    # Note: Mar 30 is DOY 90 in leap year!
    assert pytest.approx(feats["G_90"], 1e-4) == 178.0
    
    # G(120): DOY 1..120. G(90) + Mar 31 (4) + Apr first 29 days (29 * 6 = 174) = 178 + 4 + 174 = 356.0
    assert pytest.approx(feats["G_120"], 1e-4) == 356.0
    
    # G(150): DOY 1..150. G(120) + Apr 30 (6) + May first 29 days (29 * 8 = 232) = 356 + 6 + 232 = 594.0
    assert pytest.approx(feats["G_150"], 1e-4) == 594.0
    
    # Monthly means:
    assert pytest.approx(feats["tmk_mean_feb"], 1e-4) == 2.0
    assert pytest.approx(feats["tmk_mean_mar"], 1e-4) == 4.0
    assert pytest.approx(feats["tmk_mean_apr"], 1e-4) == 6.0
    assert pytest.approx(feats["tmk_mean_may"], 1e-4) == 8.0
    assert feats["n_missing_days"] == 0


def test_contributing_nan_makes_feature_nan():
    """A feature must be NaN if any contributing day is missing."""
    dates = pd.date_range("2020-01-01", "2020-12-31", freq="D")
    vals = np.ones(366) * 5.0
    # Put a NaN on DOY 15 (in January)
    vals[14] = np.nan
    # Put a NaN on March 10
    mar_10_idx = 31 + 29 + 9
    vals[mar_10_idx] = np.nan
    
    series = pd.Series(vals, index=dates)
    feats = compute_weather_features_for_station_year(series, 2020)
    
    # G(60), G(90), G(120), G(150) all include Jan 15, so all must be NaN
    assert np.isnan(feats["G_60"])
    assert np.isnan(feats["G_90"])
    assert np.isnan(feats["G_120"])
    assert np.isnan(feats["G_150"])
    
    # Feb has no NaNs -> should be 5.0
    assert pytest.approx(feats["tmk_mean_feb"], 1e-4) == 5.0
    
    # Mar has NaN on Mar 10 -> must be NaN
    assert np.isnan(feats["tmk_mean_mar"])
    
    # Apr and May have no NaNs -> 5.0
    assert pytest.approx(feats["tmk_mean_apr"], 1e-4) == 5.0
    assert pytest.approx(feats["tmk_mean_may"], 1e-4) == 5.0
    assert feats["n_missing_days"] == 2


def test_merge_precedence():
    """Recent overrides historical on overlap, and disagreements are counted."""
    dates = pd.date_range("2020-01-01", "2020-01-05", freq="D")
    
    # Historical covers Jan 1..Jan 4
    h_df = pd.DataFrame({
        "date": dates[:4],
        "tmk": [10.0, 11.0, 12.0, 13.0]
    })
    
    # Recent covers Jan 3..Jan 5, with Jan 3 agreeing (12.0) and Jan 4 disagreeing (14.0 vs 13.0)
    r_df = pd.DataFrame({
        "date": dates[2:],
        "tmk": [12.0, 14.0, 15.0]
    })
    
    merged, dis = merge_historical_and_recent(h_df, r_df)
    
    # Disagreement count: Jan 4 only -> 1 disagreement
    assert dis == 1
    
    # Merged series:
    # Jan 1: 10.0 (from hist)
    # Jan 2: 11.0 (from hist)
    # Jan 3: 12.0 (agreed)
    # Jan 4: 14.0 (recent overrides historical!)
    # Jan 5: 15.0 (from recent)
    expected_tmk = [10.0, 11.0, 12.0, 14.0, 15.0]
    np.testing.assert_allclose(merged["tmk"].values, expected_tmk)


def test_gap_rule():
    """Missing days are interpolated linearly ONLY when gap <= 3 days; > 3 days remain NaN."""
    s = pd.Series([
        10.0, np.nan, 20.0,                    # gap of 1 -> 15.0
        np.nan, np.nan, np.nan, 60.0,          # gap of 3 -> 30.0, 40.0, 50.0
        np.nan, np.nan, np.nan, np.nan, 100.0, # gap of 4 -> remains all NaN
        np.nan                                 # trailing NaN -> remains NaN
    ])
    
    out = interpolate_small_gaps(s, max_gap=3)
    
    expected = [
        10.0, 15.0, 20.0,
        30.0, 40.0, 50.0, 60.0,
        np.nan, np.nan, np.nan, np.nan, 100.0,
        np.nan
    ]
    
    for o, e in zip(out.tolist(), expected):
        if np.isnan(e):
            assert np.isnan(o)
        else:
            assert pytest.approx(o, 1e-5) == e


def test_30km_rule():
    """Climate station mapping enforces the 30 km distance threshold."""
    # Synthetic climate stations
    climate_df = pd.DataFrame({
        "id": [101, 102],
        "lat": [52.0, 52.0],
        "lon": [10.0, 10.0],
        "elev": [50.0, 50.0]
    })
    
    # Phenology stations:
    # P1: lat 52.1, lon 10.0 -> distance ~ 11.1 km (<= 30 km)
    # P2: lat 52.4, lon 10.0 -> distance ~ 44.5 km (> 30 km)
    pheno_df = pd.DataFrame({
        "station_id": [1, 2],
        "lat": [52.1, 52.4],
        "lon": [10.0, 10.0],
        "elevation": [60.0, 80.0]
    })
    
    # Without filter: both mapped
    all_map = map_phenology_to_climate(pheno_df, climate_df)
    assert len(all_map) == 2
    assert all_map.loc[0, "distance_km"] < 20.0
    assert all_map.loc[1, "distance_km"] > 40.0
    
    # With 30 km filter: only P1 is mapped
    filtered_map = map_phenology_to_climate(pheno_df, climate_df, max_dist_km=30.0)
    assert len(filtered_map) == 1
    assert filtered_map.loc[0, "phenology_station_id"] == 1
    assert filtered_map.loc[0, "distance_km"] <= 30.0


def test_mapping_label_blindness():
    """Mapping is a function of coordinates only and ignores any phenology labels."""
    climate_df = pd.DataFrame({
        "id": [101, 102],
        "lat": [52.0, 53.0],
        "lon": [10.0, 10.0],
        "elev": [50.0, 50.0]
    })
    
    # Base phenology dataframe with coordinates
    pheno_base = pd.DataFrame({
        "station_id": [1, 2],
        "lat": [52.1, 52.9],
        "lon": [10.0, 10.0],
        "elevation": [60.0, 70.0]
    })
    
    map1 = map_phenology_to_climate(pheno_base, climate_df)
    
    # Add arbitrary target labels and shuffle/change them
    pheno_with_labels = pheno_base.copy()
    pheno_with_labels["heading_doy"] = [140.0, 160.0]
    pheno_with_labels["stem_elongation_doy"] = [95.0, 110.0]
    map2 = map_phenology_to_climate(pheno_with_labels, climate_df)
    
    # Alter the labels completely
    pheno_altered = pheno_base.copy()
    pheno_altered["heading_doy"] = [999.0, -100.0]
    pheno_altered["stem_elongation_doy"] = [0.0, 0.0]
    map3 = map_phenology_to_climate(pheno_altered, climate_df)
    
    pd.testing.assert_frame_equal(map1, map2)
    pd.testing.assert_frame_equal(map1, map3)
    
    # Ensure no label columns leak into the station mapping
    for col in map1.columns:
        assert not col.endswith("_doy")
        assert "label" not in col.lower()
        assert "target" not in col.lower()
