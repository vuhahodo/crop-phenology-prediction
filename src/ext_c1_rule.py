"""Independent implementation of the classical threshold phenology label generator.

Frozen specification per T-C1 §3:
For each stored smoothed NDVI sequence:
1. Preserve its array dtype.
2. Find minimum, maximum, and the first argmax.
3. Threshold = minimum + 0.20 * amplitude.
4. Select the contiguous >= threshold component containing that argmax.
5. Let its endpoints be s/e.
6. half = max(1, floor(0.12 * max(e - s, 1))).
7. r0 = max(s, peak - half), r1 = min(e, peak + half).
8. Assign 0 outside s/e, 1 on [s, r0), 2 on [r0, r1], 3 on (r1, e].

Constraints:
- Must NOT import or call the production label generator.
- Importing this module must not execute analysis or create outputs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def generate_phenology_labels(
    ndvi: np.ndarray,
    amplitude_threshold: float = 0.20,
    reproductive_frac: float = 0.12,
) -> np.ndarray:
    """Generate 4-class phenology stage labels from a 1D smoothed NDVI sequence.

    Classes:
        0: FALLOW (outside [s, e])
        1: VEGETATIVE ([s, r0))
        2: REPRODUCTIVE ([r0, r1])
        3: SENESCENCE ((r1, e])

    Parameters
    ----------
    ndvi : np.ndarray
        1D array of smoothed NDVI values. Must be finite.
    amplitude_threshold : float, default=0.20
        Fraction of seasonal amplitude above minimum required for active season.
    reproductive_frac : float, default=0.12
        Fraction of active season length to determine half-width of reproductive window.

    Returns
    -------
    labels : np.ndarray
        1D array of int64 labels with same length as ndvi.
    """
    diag = generate_rule_diagnostics(
        ndvi=ndvi,
        amplitude_threshold=amplitude_threshold,
        reproductive_frac=reproductive_frac,
    )
    return diag["labels"]


def generate_rule_diagnostics(
    ndvi: np.ndarray,
    amplitude_threshold: float = 0.20,
    reproductive_frac: float = 0.12,
) -> dict[str, Any]:
    """Execute the independent label rule and return full diagnostic parameters.

    Returns dict containing:
        - labels: (T,) int64 array
        - ndvi_min: float
        - ndvi_max: float
        - amplitude: float
        - threshold: float
        - peak_idx: int
        - sos_idx (s): int
        - eos_idx (e): int
        - half: int
        - r0: int
        - r1: int
    """
    if not isinstance(ndvi, np.ndarray):
        ndvi = np.asarray(ndvi)

    if ndvi.ndim != 1:
        raise ValueError(f"Expected 1D NDVI sequence, got ndim={ndvi.ndim}")

    if len(ndvi) == 0:
        raise ValueError("NDVI sequence is empty")

    if not np.isfinite(ndvi).all():
        raise ValueError("NDVI sequence contains non-finite values (NaN or Inf)")

    # 1. Preserve array dtype
    # (Computations of scalar min/max/threshold maintain high precision)
    orig_dtype = ndvi.dtype

    # 2. Find minimum, maximum, and the first argmax
    ndvi_min = float(np.min(ndvi))
    ndvi_max = float(np.max(ndvi))
    amplitude = ndvi_max - ndvi_min

    # np.argmax returns the index of the first occurrence on ties
    peak_idx = int(np.argmax(ndvi))

    # 3. Threshold = minimum + 0.20 * amplitude
    threshold = ndvi_min + float(amplitude_threshold) * amplitude

    # 4. Select contiguous >= threshold component containing that argmax
    above = (ndvi >= threshold)  # threshold equality is included

    # Walk left from peak_idx
    sos_idx = peak_idx
    for t in range(peak_idx, -1, -1):
        if not above[t]:
            break
        sos_idx = t

    # Walk right from peak_idx
    eos_idx = peak_idx
    for t in range(peak_idx, len(ndvi)):
        if not above[t]:
            break
        eos_idx = t

    # 5. Let endpoints be s/e
    s = sos_idx
    e = eos_idx

    # 6. half = max(1, floor(0.12 * max(e - s, 1)))
    season_len = max(e - s, 1)
    half = max(1, int(math.floor(float(reproductive_frac) * season_len)))

    # 7. r0 = max(s, peak - half), r1 = min(e, peak + half)
    r0 = max(s, peak_idx - half)
    r1 = min(e, peak_idx + half)

    # 8. Assign 0 outside s/e, 1 on [s, r0), 2 on [r0, r1], 3 on (r1, e]
    labels = np.zeros(len(ndvi), dtype=np.int64)
    labels[s:r0] = 1
    labels[r0:r1 + 1] = 2
    labels[r1 + 1:e + 1] = 3

    return {
        "labels": labels,
        "ndvi_min": ndvi_min,
        "ndvi_max": ndvi_max,
        "amplitude": amplitude,
        "threshold": threshold,
        "peak_idx": peak_idx,
        "sos_idx": s,
        "eos_idx": e,
        "half": half,
        "r0": r0,
        "r1": r1,
        "orig_dtype": str(orig_dtype),
    }
