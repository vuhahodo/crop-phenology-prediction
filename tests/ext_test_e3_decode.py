import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
from src.ext_e3_decode import decode_transition_events


def test_canonical_transitions():
    grid = np.arange(1, 74) * 5
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3, 0, 0] + [0] * 63)
    ev = decode_transition_events(y, grid)
    assert ev["SOS"] == grid[2]
    assert ev["POS"] == grid[4]
    assert ev["SEN"] == grid[6]
    assert ev["EOS"] == grid[8]


def test_missing_transitions():
    grid = np.arange(1, 74) * 5
    y = np.array([0, 1, 2] + [2] * 70)
    ev = decode_transition_events(y, grid)
    assert ev["SOS"] == grid[1]
    assert ev["POS"] == grid[2]
    assert np.isnan(ev["SEN"])
    assert np.isnan(ev["EOS"])


def test_first_transition_selected():
    grid = np.arange(1, 74) * 5
    y = np.array([0, 1, 2, 1, 2] + [2] * 68)
    ev = decode_transition_events(y, grid)
    assert ev["POS"] == grid[2]


def test_no_skipped_transitions():
    grid = np.arange(1, 74) * 5
    y = np.array([0, 0, 2, 2, 0, 0] + [0] * 67)
    ev = decode_transition_events(y, grid)
    assert np.isnan(ev["SOS"])
    assert np.isnan(ev["POS"])
    assert np.isnan(ev["SEN"])
    assert np.isnan(ev["EOS"])
