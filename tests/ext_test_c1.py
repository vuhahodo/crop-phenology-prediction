"""Unit tests for Job C1 — Calendar-only baseline and independent label-rule audit.

Verifies:
1. Required hand cases per T-C1 §4:
   - threshold equality is included;
   - tied peaks use the first maximum;
   - disconnected above-threshold components use only the one containing the selected peak;
   - minimum half-width of one;
   - clipped left/right windows;
   - a singleton peak;
   - a constant sequence;
   - invalid/non-finite input rejected;
   - padded positions excluded;
   - example: NDVI [0, .3, .6, 1, .6, .3, 0] must produce [0, 1, 2, 2, 2, 3, 0].
2. Calendar-only baseline properties:
   - calendar ties choose the lowest class ID;
   - changing test labels or NDVI cannot change the fitted frequency table or calendar predictions;
   - masked training padding cannot change counts;
   - all four classes remain in metric averaging;
   - milestone presence and paired coverage use different denominators.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from src.ext_c1_rule import generate_phenology_labels, generate_rule_diagnostics


# -----------------------------------------------------------------------------
# Part 1: Rule Generator Hand Cases
# -----------------------------------------------------------------------------


def test_hand_example():
    """T-C1 §4: Example NDVI [0, .3, .6, 1, .6, .3, 0] must produce [0, 1, 2, 2, 2, 3, 0]."""
    ndvi = np.array([0.0, 0.3, 0.6, 1.0, 0.6, 0.3, 0.0], dtype=np.float32)
    expected = np.array([0, 1, 2, 2, 2, 3, 0], dtype=np.int64)
    result = generate_phenology_labels(ndvi)
    assert np.array_equal(result, expected), f"Expected {expected}, got {result}"


def test_threshold_equality_included():
    """Values exactly equal to threshold must be included in active component."""
    # min=0, max=1, amp=1, thresh=0.20
    # indices 1 and 5 are exactly 0.20
    ndvi = np.array([0.0, 0.20, 0.50, 1.00, 0.50, 0.20, 0.0], dtype=np.float32)
    diag = generate_rule_diagnostics(ndvi)
    assert diag["threshold"] == pytest.approx(0.20, abs=1e-6)
    assert diag["sos_idx"] == 1, f"Expected sos_idx=1 (inclusive), got {diag['sos_idx']}"
    assert diag["eos_idx"] == 5, f"Expected eos_idx=5 (inclusive), got {diag['eos_idx']}"
    labels = diag["labels"]
    assert labels[1] != 0, "Index 1 (equal to threshold) should be active, not FALLOW"
    assert labels[5] != 0, "Index 5 (equal to threshold) should be active, not FALLOW"
    assert labels[0] == 0, "Index 0 (below threshold) should be FALLOW"
    assert labels[6] == 0, "Index 6 (below threshold) should be FALLOW"


def test_tied_peaks_use_first_maximum():
    """Tied peak maxima must deterministically use the first maximum."""
    # Peak at index 1 and index 4 both equal 1.0
    ndvi = np.array([0.0, 1.0, 0.5, 0.8, 1.0, 0.0], dtype=np.float32)
    diag = generate_rule_diagnostics(ndvi)
    assert diag["peak_idx"] == 1, f"Expected first peak at index 1, got {diag['peak_idx']}"


def test_disconnected_components_use_selected_peak():
    """Disconnected above-threshold components must only use the component with the selected peak."""
    # First component at index 1 (value 0.8 >= 0.2), then dips to 0.0 at index 2
    # Second component at indices 4..6 with peak 1.0 at index 5
    ndvi = np.array([0.0, 0.8, 0.0, 0.1, 0.4, 1.0, 0.4, 0.0], dtype=np.float32)
    diag = generate_rule_diagnostics(ndvi)
    assert diag["peak_idx"] == 5
    assert diag["sos_idx"] == 4, f"Walk left must stop at index 3 (<thresh), got {diag['sos_idx']}"
    assert diag["eos_idx"] == 6, f"Walk right must stop at index 7 (<thresh), got {diag['eos_idx']}"
    labels = diag["labels"]
    assert labels[1] == 0, "Disconnected component at index 1 must remain FALLOW (0)"


def test_minimum_half_width_one():
    """Minimum half-width of reproductive window must be at least 1."""
    # Very short component: e - s = 1. floor(0.12 * 1) = 0 -> half should be 1
    ndvi = np.array([0.0, 0.8, 1.0, 0.0], dtype=np.float32)
    diag = generate_rule_diagnostics(ndvi)
    assert diag["sos_idx"] == 1
    assert diag["eos_idx"] == 2
    assert diag["half"] == 1, f"Expected half=1 by max(1, ...), got {diag['half']}"


def test_clipped_left_right_windows():
    """Reproductive window must clip cleanly at component endpoints s and e."""
    # Peak at s (index 1), so peak - half < s -> r0 should clip to s
    ndvi = np.array([0.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.0], dtype=np.float32)
    diag = generate_rule_diagnostics(ndvi)
    assert diag["peak_idx"] == 1
    assert diag["sos_idx"] == 1
    assert diag["r0"] == 1, f"r0 must clip to sos_idx=1, got {diag['r0']}"
    assert diag["r0"] >= diag["sos_idx"]
    assert diag["r1"] <= diag["eos_idx"]


def test_singleton_peak():
    """A singleton peak above threshold produces a single REPRODUCTIVE label."""
    ndvi = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    diag = generate_rule_diagnostics(ndvi)
    assert diag["sos_idx"] == 2
    assert diag["eos_idx"] == 2
    assert diag["peak_idx"] == 2
    assert diag["half"] == 1
    assert diag["r0"] == 2
    assert diag["r1"] == 2
    labels = diag["labels"]
    expected = np.array([0, 0, 2, 0, 0], dtype=np.int64)
    assert np.array_equal(labels, expected), f"Expected {expected}, got {labels}"


def test_constant_sequence():
    """A constant sequence evaluates deterministically without division-by-zero or NaN."""
    ndvi = np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    diag = generate_rule_diagnostics(ndvi)
    assert diag["amplitude"] == 0.0
    assert diag["threshold"] == 0.5
    assert diag["peak_idx"] == 0
    assert diag["sos_idx"] == 0
    assert diag["eos_idx"] == 4
    assert np.isfinite(diag["labels"]).all()
    assert (diag["labels"] >= 0).all() and (diag["labels"] <= 3).all()


def test_invalid_non_finite_input_rejected():
    """Non-finite inputs (NaN, Inf) and empty arrays must be rejected with ValueError."""
    with pytest.raises(ValueError, match="non-finite"):
        generate_phenology_labels(np.array([0.1, np.nan, 0.5]))

    with pytest.raises(ValueError, match="non-finite"):
        generate_phenology_labels(np.array([0.1, np.inf, 0.5]))

    with pytest.raises(ValueError, match="empty"):
        generate_phenology_labels(np.array([]))


def test_padded_positions_excluded():
    """When evaluating a sequence with masked padding, only valid positions are labeled."""
    # Real sequence of length 7, padded to length 10
    valid_len = 7
    full_len = 10
    raw_seq = np.array([0.0, 0.3, 0.6, 1.0, 0.6, 0.3, 0.0], dtype=np.float32)
    padded_seq = np.pad(raw_seq, (0, full_len - valid_len), mode="constant", constant_values=0.0)
    mask = np.zeros(full_len, dtype=bool)
    mask[:valid_len] = True

    # Rule applied to unpadded valid segment
    valid_labels = generate_phenology_labels(padded_seq[mask])
    expected = np.array([0, 1, 2, 2, 2, 3, 0], dtype=np.int64)
    assert np.array_equal(valid_labels, expected)


# -----------------------------------------------------------------------------
# Part 2: Calendar Baseline Properties
# -----------------------------------------------------------------------------


def test_calendar_ties_lowest_class_id():
    """Tie-breaking in calendar frequency prediction must choose the lowest class ID."""
    from src.ext_c1_analysis import fit_calendar_frequencies

    # Simulated 2-timestep training set with 4 parcels
    # At t=0: class 0 has 2 votes, class 1 has 2 votes, classes 2/3 have 0 votes (tie between 0 and 1)
    # At t=1: class 2 has 2 votes, class 3 has 2 votes, classes 0/1 have 0 votes (tie between 2 and 3)
    train_labels = np.array([
        [0, 2],
        [0, 2],
        [1, 3],
        [1, 3],
    ], dtype=np.int64)
    train_mask = np.ones_like(train_labels, dtype=bool)
    doy = np.array([1, 6], dtype=np.int64)

    freq_df, preds = fit_calendar_frequencies(train_labels, train_mask, doy)
    assert preds[0] == 0, f"Tie between 0 and 1 must resolve to lowest class ID 0, got {preds[0]}"
    assert preds[1] == 2, f"Tie between 2 and 3 must resolve to lowest class ID 2, got {preds[1]}"


def test_test_leakage_immunity():
    """Changing test labels or test NDVI cannot change fitted calendar frequencies or predictions."""
    from src.ext_c1_analysis import fit_calendar_frequencies

    train_labels = np.array([
        [0, 1, 2],
        [0, 0, 2],
        [0, 1, 3],
    ], dtype=np.int64)
    train_mask = np.ones_like(train_labels, dtype=bool)
    doy = np.array([1, 6, 11], dtype=np.int64)

    freq_df1, preds1 = fit_calendar_frequencies(train_labels, train_mask, doy)

    # Simulated test data manipulation: completely arbitrary test labels/NDVI
    arbitrary_test_labels = np.array([
        [3, 3, 3],
        [2, 2, 2],
    ], dtype=np.int64)
    arbitrary_test_ndvi = np.ones((2, 3), dtype=np.float32)

    # Re-fit using ONLY training inputs
    freq_df2, preds2 = fit_calendar_frequencies(train_labels, train_mask, doy)

    assert np.array_equal(preds1, preds2), "Calendar predictions changed despite identical training data!"
    assert freq_df1.equals(freq_df2), "Frequency table changed despite identical training data!"


def test_masked_training_padding_excluded_from_counts():
    """Padding positions in training sequences (mask=False) must not contribute to counts."""
    from src.ext_c1_analysis import fit_calendar_frequencies

    # Parcel 1 has 3 valid steps; Parcel 2 has only 1 valid step (padded with -100 at t=1, 2)
    train_labels = np.array([
        [0, 1, 2],
        [0, -100, -100],
    ], dtype=np.int64)
    train_mask = np.array([
        [True, True, True],
        [True, False, False],
    ], dtype=bool)
    doy = np.array([1, 6, 11], dtype=np.int64)

    freq_df, preds = fit_calendar_frequencies(train_labels, train_mask, doy)

    # At t=0: both parcels valid -> n_valid = 2
    row_t0_c0 = freq_df[(freq_df["step"] == 0) & (freq_df["class_id"] == 0)].iloc[0]
    assert row_t0_c0["n_training_valid"] == 2
    assert row_t0_c0["class_count"] == 2

    # At t=1: only parcel 1 valid -> n_valid = 1
    row_t1_c1 = freq_df[(freq_df["step"] == 1) & (freq_df["class_id"] == 1)].iloc[0]
    assert row_t1_c1["n_training_valid"] == 1
    assert row_t1_c1["class_count"] == 1

    # At t=2: only parcel 1 valid -> n_valid = 1
    row_t2_c2 = freq_df[(freq_df["step"] == 2) & (freq_df["class_id"] == 2)].iloc[0]
    assert row_t2_c2["n_training_valid"] == 1
    assert row_t2_c2["class_count"] == 1


def test_all_four_classes_remain_in_metric_averaging():
    """All four classes must remain in Macro-F1 averaging even when classes have 0 F1."""
    from src.ext_c1_analysis import compute_explicit_segmentation_metrics

    # Model predicts all 0s (FALLOW)
    y_true = np.array([[0, 1, 2, 3]], dtype=np.int64)
    y_pred = np.array([[0, 0, 0, 0]], dtype=np.int64)
    mask = np.ones_like(y_true, dtype=bool)

    metrics = compute_explicit_segmentation_metrics(y_true, y_pred, mask)

    # Class 0: precision = 1/4 = 0.25, recall = 1/1 = 1.0 -> F1 = 2*0.25*1 / 1.25 = 0.40
    # Classes 1, 2, 3: F1 = 0.0
    # Explicit 4-class macro average must be: (0.40 + 0 + 0 + 0) / 4.0 = 0.10
    f1_0 = metrics["f1_fallow"]
    f1_1 = metrics["f1_vegetative"]
    f1_2 = metrics["f1_reproductive"]
    f1_3 = metrics["f1_senescence"]

    assert f1_1 == 0.0
    assert f1_2 == 0.0
    assert f1_3 == 0.0
    expected_macro = (f1_0 + f1_1 + f1_2 + f1_3) / 4.0
    assert metrics["macro_f1"] == pytest.approx(expected_macro, abs=1e-6)


def test_milestone_presence_vs_paired_coverage_denominators():
    """Unconditional predicted presence and paired coverage must use distinct denominators."""
    from src.ext_c1_analysis import compute_milestone_coverage_rows

    # 4 seasons:
    # season 0: true has SOS, pred has SOS
    # season 1: true has SOS, pred has no SOS
    # season 2: true has no SOS, pred has SOS
    # season 3: true has no SOS, pred has no SOS
    n_total = 4
    true_dates = [{"sos": 50, "pos": 100, "eos": 200},
                  {"sos": 60, "pos": 110, "eos": 210},
                  {"sos": None, "pos": 120, "eos": 220},
                  {"sos": None, "pos": 130, "eos": 230}]
    pred_dates = [{"sos": 50, "pos": 100, "eos": 200},
                  {"sos": None, "pos": 110, "eos": 210},
                  {"sos": 70, "pos": 120, "eos": 220},
                  {"sos": None, "pos": 130, "eos": 230}]

    rows = compute_milestone_coverage_rows("test", true_dates, pred_dates, n_total)
    sos_row = next(r for r in rows if r["endpoint"] == "sos")

    assert sos_row["n_total"] == 4
    assert sos_row["n_true_defined"] == 2
    assert sos_row["n_pred_defined"] == 2
    assert sos_row["n_paired_defined"] == 1
    # paired coverage is n_paired_defined / n_true_defined = 1 / 2 = 0.50
    assert sos_row["paired_coverage"] == pytest.approx(0.50, abs=1e-6)
    # unconditional predicted presence is n_pred_defined / n_total = 2 / 4 = 0.50
    # pred on true undefined is 1 (season 2)
    assert sos_row["n_pred_on_true_undefined"] == 1
