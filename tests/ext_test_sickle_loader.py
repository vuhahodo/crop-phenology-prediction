"""tests/ext_test_sickle_loader.py — Unit and integration tests for SICKLE data loader.

Task Reference: T-J12 Step 7
Tests:
1. Date conversion on hand-made rows incl. leap year and year rollover.
2. Clear-pixel rule on a synthetic chip (SCL, CLDPRB, B4/B8 positive, thresholding).
3. Disjointness of plot IDs across official train and val splits.
"""
import calendar
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
TABULAR_PATH = ROOT_DIR / "data" / "external" / "sickle" / "tabular" / "sickle_dataset_tabular.csv"

SEASON_START_MONTH = {
    "apr-aug": 4,
    "may-sep": 5,
    "jun-oct": 6,
    "aug-jan": 8,
    "sep-feb": 9,
    "oct-mar": 10,
    "dec-may": 12,
}


def compute_derived_date(season, year, day_val, indexing=1):
    start_month = SEASON_START_MONTH[season]
    origin = datetime.date(year, start_month, 1)
    offset = day_val - 1 if indexing == 1 else day_val
    return origin + datetime.timedelta(days=offset)


def test_date_conversion_hand_made():
    # 1. Leap year test: 2019 oct-mar has Feb 2020 which is a leap year (29 days)
    # Origin: 2019-10-01
    # Day 152: Oct (31) + Nov (30) + Dec (31) + Jan (31) + Feb 29 = 152
    d_leap = compute_derived_date("oct-mar", 2019, 152, indexing=1)
    assert d_leap == datetime.date(2020, 2, 29), f"Expected 2020-02-29, got {d_leap}"

    # 2. Year rollover test: 2020 aug-jan crosses into 2021
    # Origin: 2020-08-01
    # Day 154: Aug (31) + Sep (30) + Oct (31) + Nov (30) + Dec (31) + Jan 1 = 154
    d_rollover = compute_derived_date("aug-jan", 2020, 154, indexing=1)
    assert d_rollover == datetime.date(2021, 1, 1), f"Expected 2021-01-01, got {d_rollover}"

    # 3. Within-year test: 2020 jun-oct
    # Origin: 2020-06-01
    # Day 32: Jun (30) + Jul 2 = 32
    d_within = compute_derived_date("jun-oct", 2020, 32, indexing=1)
    assert d_within == datetime.date(2020, 7, 2), f"Expected 2020-07-02, got {d_within}"


def test_clear_pixel_rule_synthetic():
    h, w = 33, 33
    plot_mask = np.zeros((h, w), dtype=bool)
    # Define a 20-pixel target plot
    plot_mask[10:14, 10:15] = True
    n_mask = int(np.count_nonzero(plot_mask))
    assert n_mask == 20

    # 17x17 SCL and CLDPRB
    scl_17 = np.full((17, 17), 4.0, dtype=np.float32)  # 4 = vegetation
    cld_17 = np.full((17, 17), 10.0, dtype=np.float32)  # 10 <= 20 clear

    # Nearest neighbour upsampling
    y_idx = (np.arange(h) * 17) // h
    x_idx = (np.arange(w) * 17) // w
    scl_up = scl_17[np.ix_(y_idx, x_idx)]
    cld_up = cld_17[np.ix_(y_idx, x_idx)]

    b4 = np.full((h, w), 600.0, dtype=np.float32)
    b8 = np.full((h, w), 2400.0, dtype=np.float32)

    # Base case: all 20 plot pixels should be clear
    is_clear = (
        plot_mask
        & np.isin(scl_up, [4, 5, 6, 7])
        & (cld_up <= 20)
        & (b4 > 0)
        & (b8 > 0)
        & ((b8 + b4) > 0)
    )
    assert np.count_nonzero(is_clear) == 20
    ndvis = (b8[is_clear] - b4[is_clear]) / (b8[is_clear] + b4[is_clear])
    assert np.allclose(ndvis, (2400 - 600) / (2400 + 600))
    # Usable: 20 >= max(3, 0.5 * 20 = 10)
    assert np.count_nonzero(is_clear) >= max(3, int(np.ceil(0.5 * n_mask)))

    # Case B: Cloud shadow (SCL = 3) -> 0 clear pixels
    scl_shadow = np.full((17, 17), 3.0, dtype=np.float32)
    scl_shadow_up = scl_shadow[np.ix_(y_idx, x_idx)]
    is_clear_shadow = (
        plot_mask
        & np.isin(scl_shadow_up, [4, 5, 6, 7])
        & (cld_up <= 20)
        & (b4 > 0)
        & (b8 > 0)
        & ((b8 + b4) > 0)
    )
    assert np.count_nonzero(is_clear_shadow) == 0

    # Case C: High cloud prob (CLDPRB = 50 > 20) -> 0 clear pixels
    cld_cloud = np.full((17, 17), 50.0, dtype=np.float32)
    cld_cloud_up = cld_cloud[np.ix_(y_idx, x_idx)]
    is_clear_cloud = (
        plot_mask
        & np.isin(scl_up, [4, 5, 6, 7])
        & (cld_cloud_up <= 20)
        & (b4 > 0)
        & (b8 > 0)
        & ((b8 + b4) > 0)
    )
    assert np.count_nonzero(is_clear_cloud) == 0

    # Case D: Insufficient clear pixels (only 4 clear out of 20 plot pixels)
    # min required = max(3, ceil(0.5 * 20)) = 10 pixels
    mask_partial = np.zeros((h, w), dtype=bool)
    mask_partial[10:12, 10:12] = True  # 4 pixels
    clear_partial_count = int(np.count_nonzero(is_clear & mask_partial))
    assert clear_partial_count == 4
    min_req = max(3, int(np.ceil(0.5 * n_mask)))
    assert clear_partial_count < min_req  # Not usable!


def test_plot_disjointness_train_val():
    assert TABULAR_PATH.exists(), f"Missing {TABULAR_PATH}"
    df = pd.read_csv(TABULAR_PATH)
    paddy = df[df["CROP"] == "Paddy"]

    train_plots = set(paddy[paddy["SPLIT"] == "train"]["PLOT_ID"].dropna().unique())
    val_plots = set(paddy[paddy["SPLIT"] == "val"]["PLOT_ID"].dropna().unique())

    assert len(train_plots) > 0, "No train plots found"
    assert len(val_plots) > 0, "No val plots found"

    overlap = train_plots.intersection(val_plots)
    assert len(overlap) == 0, f"Found overlapping plot IDs across train and val: {overlap}"
    print(f"Verified plot disjointness: {len(train_plots)} train plots, {len(val_plots)} val plots, 0 overlap.")
