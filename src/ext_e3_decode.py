"""ext_e3_decode.py — Frozen Transition Decoder T for E3 (prereg_E revision 3 [G4a]).

Protocol:
- Sequence y of predicted classes in {0, 1, 2, 3} over the regular 73-step DOY grid.
- POS = DOY at first index t with y[t-1] == 1 and y[t] == 2 (first 1 -> 2 transition).
- SEN = DOY at first index t with y[t-1] == 2 and y[t] == 3 (first 2 -> 3 transition).
- EOS = DOY at first index t with y[t-1] == 3 and y[t] == 0 (first 3 -> 0 transition).
- SOS (secondary) = DOY at first index t with y[t-1] == 0 and y[t] == 1 (first 0 -> 1 transition).
- An event is undefined (np.nan) if the specified transition never occurs in the sequence.

Note:
This is distinct from the paper's Protocol A (which uses argmax NDVI over classes {1,2} for POS)
and Protocol B (which uses argmax NDVI over {2,3}).
"""
from __future__ import annotations

import numpy as np


def decode_transition_events(y_seq: np.ndarray, doy_grid: np.ndarray) -> dict[str, float]:
    """Decodes phenological milestones from predicted sequence using frozen Transition Decoder T.

    Parameters
    ----------
    y_seq : np.ndarray, shape (T,)
        Integer class sequence in {0, 1, 2, 3}.
    doy_grid : np.ndarray, shape (T,)
        Corresponding Day-of-Year values.

    Returns
    -------
    dict[str, float]
        Dictionary with keys 'SOS', 'POS', 'SEN', 'EOS'. Values are DOY floats or np.nan.
    """
    sos = np.nan
    pos = np.nan
    sen = np.nan
    eos = np.nan

    T = len(y_seq)
    for t in range(1, T):
        prev_cls = y_seq[t - 1]
        curr_cls = y_seq[t]

        # SOS: first 0 -> 1 transition
        if np.isnan(sos) and prev_cls == 0 and curr_cls == 1:
            sos = float(doy_grid[t])

        # POS: first 1 -> 2 transition
        if np.isnan(pos) and prev_cls == 1 and curr_cls == 2:
            pos = float(doy_grid[t])

        # SEN: first 2 -> 3 transition
        if np.isnan(sen) and prev_cls == 2 and curr_cls == 3:
            sen = float(doy_grid[t])

        # EOS: first 3 -> 0 transition
        if np.isnan(eos) and prev_cls == 3 and curr_cls == 0:
            eos = float(doy_grid[t])

    return {
        "SOS": sos,
        "POS": pos,
        "SEN": sen,
        "EOS": eos,
    }


def run_unit_tests():
    """Unit tests on hand-made synthetic sequences."""
    grid = np.arange(1, 74) * 5  # 5, 10, 15, ..., 365

    # Test 1: Ideal canonical sequence
    # 0, 0, 1, 1, 2, 2, 3, 3, 0, 0
    y1 = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 0] + [0] * 63)
    ev1 = decode_transition_events(y1, grid)
    assert ev1["SOS"] == grid[2], f"Expected SOS={grid[2]}, got {ev1['SOS']}"
    assert ev1["POS"] == grid[4], f"Expected POS={grid[4]}, got {ev1['POS']}"
    assert ev1["SEN"] == grid[6], f"Expected SEN={grid[6]}, got {ev1['SEN']}"
    assert ev1["EOS"] == grid[8], f"Expected EOS={grid[8]}, got {ev1['EOS']}"

    # Test 2: Missing transitions
    # Only 0 -> 1 and 1 -> 2, stays at 2 forever (no SEN, no EOS)
    y2 = np.array([0, 1, 2] + [2] * 70)
    ev2 = decode_transition_events(y2, grid)
    assert ev2["SOS"] == grid[1]
    assert ev2["POS"] == grid[2]
    assert np.isnan(ev2["SEN"])
    assert np.isnan(ev2["EOS"])

    # Test 3: Multiple oscillations (must take the FIRST occurrence)
    # 0 -> 1 -> 2 -> 1 -> 2
    y3 = np.array([0, 1, 2, 1, 2] + [2] * 68)
    ev3 = decode_transition_events(y3, grid)
    assert ev3["POS"] == grid[2]  # first 1->2 is at index 2, not 4

    # Test 4: Skipping a class (0 -> 2, 2 -> 0)
    # Direct jump: 0 -> 2 has no 0->1 and no 1->2!
    y4 = np.array([0, 0, 2, 2, 0, 0] + [0] * 67)
    ev4 = decode_transition_events(y4, grid)
    assert np.isnan(ev4["SOS"])
    assert np.isnan(ev4["POS"])
    assert np.isnan(ev4["SEN"])
    assert np.isnan(ev4["EOS"])

    # Test 5: Constant sequence
    y5 = np.zeros(73, dtype=int)
    ev5 = decode_transition_events(y5, grid)
    assert np.isnan(ev5["SOS"]) and np.isnan(ev5["POS"]) and np.isnan(ev5["SEN"]) and np.isnan(ev5["EOS"])

    print("ext_e3_decode: All 5 unit test suites PASSED!")


if __name__ == "__main__":
    run_unit_tests()
