"""src/ext_sickle_decode.py — Restricted transition decoder for SICKLE harvest-date evaluation.

Task Reference: T-J13 Step 2
Bound by: ops/tasks/T-J13.md, ops/prereg_S.md section 4

Rules:
- Restricted to the event-search interval I = [first_usable_date, last_usable_date].
- Harvest = first 3 -> 0 transition that follows the first class-2 segment inside I.
- Transitions at the first or last grid step of I are discarded as boundary transitions.
- Otherwise undetected (np.nan).
- Also returns SOS (first 0 -> 1 transition inside I, interior to I).
"""
import datetime
from pathlib import Path
import numpy as np

def decode_sickle_events(
    y_seq: np.ndarray,
    grid_dates: list[datetime.date],
    grid_days: np.ndarray,
    interval_I: tuple[datetime.date, datetime.date],
) -> dict[str, float]:
    """Decodes Harvest (3->0 after class 2) and SOS (0->1) inside interval I.
    
    Parameters:
        y_seq: (T,) int array of predicted classes {0, 1, 2, 3}
        grid_dates: list of T datetime.date objects
        grid_days: (T,) array of 1-based days since origin
        interval_I: (d_first, d_last) observed scene range
        
    Returns:
        dict: {
            'harvest_day': float or np.nan,
            'harvest_grid_idx': int or -1,
            'sos_day': float or np.nan,
            'sos_grid_idx': int or -1,
            'detected': bool (True if harvest detected),
        }
    """
    d_first, d_last = interval_I
    T = len(y_seq)
    
    # 1. Indices of grid steps that fall inside I
    idx_in_I = [k for k in range(T) if d_first <= grid_dates[k] <= d_last]
    if len(idx_in_I) < 3:
        return {
            "harvest_day": np.nan,
            "harvest_grid_idx": -1,
            "sos_day": np.nan,
            "sos_grid_idx": -1,
            "detected": False,
        }
        
    k_start = idx_in_I[0]
    k_end = idx_in_I[-1]

    # Interior transition range: k_start < t < k_end
    # Transitions at the first grid step (t == k_start) or last grid step (t == k_end) are discarded.
    interior_indices = range(k_start + 1, k_end)

    # 2. Decode SOS: first 0 -> 1 transition in interior of I
    sos_day = np.nan
    sos_idx = -1
    for t in interior_indices:
        if y_seq[t - 1] == 0 and y_seq[t] == 1:
            sos_day = float(grid_days[t])
            sos_idx = t
            break

    # 3. Decode Harvest: first 3 -> 0 following the first class-2 segment inside I
    # Find first step inside I with class == 2
    first_c2_idx = -1
    for k in idx_in_I:
        if y_seq[k] == 2:
            first_c2_idx = k
            break

    harvest_day = np.nan
    harvest_idx = -1

    if first_c2_idx != -1:
        # Search for first 3 -> 0 transition occurring after first_c2_idx
        for t in interior_indices:
            if t > first_c2_idx:
                if y_seq[t - 1] == 3 and y_seq[t] == 0:
                    harvest_day = float(grid_days[t])
                    harvest_idx = t
                    break

    detected = not np.isnan(harvest_day)
    return {
        "harvest_day": harvest_day,
        "harvest_grid_idx": harvest_idx,
        "sos_day": sos_day,
        "sos_grid_idx": sos_idx,
        "detected": detected,
    }

def run_unit_tests():
    """Unit tests on hand-made synthetic sequences as required by T-J13 Step 2."""
    origin = datetime.date(2020, 10, 1)
    grid_dates = [origin + datetime.timedelta(days=5 * k) for k in range(73)]
    grid_days = np.array([1 + 5 * k for k in range(73)], dtype=float)

    # Interval I: grid steps 10 to 40 (days 51 to 201)
    d_first = grid_dates[10]
    d_last = grid_dates[40]
    interval_I = (d_first, d_last)

    # Test 1: Canonical single season inside I
    # Steps: 0..11: 0; 12..15: 1; 16..20: 2; 21..25: 3; 26..72: 0
    y1 = np.zeros(73, dtype=int)
    y1[12:16] = 1
    y1[16:21] = 2
    y1[21:26] = 3
    ev1 = decode_sickle_events(y1, grid_dates, grid_days, interval_I)
    assert ev1["detected"] is True
    assert ev1["harvest_day"] == grid_days[26]
    assert ev1["sos_day"] == grid_days[12]

    # Test 2: No class 2 segment inside I
    # 0 -> 1 -> 3 -> 0 (skips 2)
    y2 = np.zeros(73, dtype=int)
    y2[12:18] = 1
    y2[18:25] = 3
    ev2 = decode_sickle_events(y2, grid_dates, grid_days, interval_I)
    assert ev2["detected"] is False
    assert np.isnan(ev2["harvest_day"])

    # Test 3: 3 -> 0 at interval edge (t == k_end = 40)
    # Discarded as boundary transition
    y3 = np.zeros(73, dtype=int)
    y3[15:20] = 2
    y3[20:40] = 3
    # at t=40, y[39]=3, y[40]=0 -> boundary transition at k_end!
    ev3 = decode_sickle_events(y3, grid_dates, grid_days, interval_I)
    assert ev3["detected"] is False
    assert np.isnan(ev3["harvest_day"])

    # Test 4: Two cycles (must pick the FIRST 3->0 following the first class 2)
    # Cycle 1: c2 at 15..18, 3 at 19..22, 0 at 23
    # Cycle 2: c2 at 28..30, 3 at 31..33, 0 at 34
    y4 = np.zeros(73, dtype=int)
    y4[15:19] = 2
    y4[19:23] = 3
    y4[28:31] = 2
    y4[31:34] = 3
    ev4 = decode_sickle_events(y4, grid_dates, grid_days, interval_I)
    assert ev4["detected"] is True
    assert ev4["harvest_day"] == grid_days[23]  # first cycle, not second (34)

    # Test 5: Never reaches 3 (0 -> 1 -> 2 -> 0)
    y5 = np.zeros(73, dtype=int)
    y5[12:16] = 1
    y5[16:22] = 2
    # drops directly from 2 to 0
    ev5 = decode_sickle_events(y5, grid_dates, grid_days, interval_I)
    assert ev5["detected"] is False
    assert np.isnan(ev5["harvest_day"])
    assert ev5["sos_day"] == grid_days[12]

    # Test 6: 3 -> 0 occurs BEFORE class 2 (e.g. leftover from prior season at step 11)
    # Prior 3->0 at 11, then c2 at 20, but no subsequent 3->0
    y6 = np.zeros(73, dtype=int)
    y6[9:11] = 3  # step 10 is 3, step 11 is 0
    y6[18:24] = 2 # class 2 comes later
    ev6 = decode_sickle_events(y6, grid_dates, grid_days, interval_I)
    assert ev6["detected"] is False
    assert np.isnan(ev6["harvest_day"])

    print("[OK] All decoder unit tests in ext_sickle_decode.py PASSED.")

if __name__ == "__main__":
    run_unit_tests()
