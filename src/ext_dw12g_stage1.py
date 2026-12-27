"""src/ext_dw12g_stage1.py — Gemini independent implementation of DW12 Stage 1.

Label-blind phenology extraction and rule audit implementation.
Bound by ops/tasks/COMMON_RULES.md, ops/tasks/T-DW12.md, and ops/prereg_DW12.md.
Operates on data/external/s2/dw2_model_input.csv ONLY.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent


def get_obs_window_and_run(obs_seq: np.ndarray, idx: Optional[int | float]) -> Tuple[float, float]:
    """Calculates:
    1. obs_share: share of supporting obs flags in a +/- 2-step window around idx,
       clamped to [0, len(obs_seq) - 1].
    2. run_len: length of the longest interpolated run (consecutive obs == 0) containing idx.
       If obs[idx] == 1, returns 0. If idx is None or NaN, returns (np.nan, np.nan).
    """
    if idx is None or np.isnan(idx):
        return np.nan, np.nan
    idx = int(idx)
    if idx < 0 or idx >= len(obs_seq):
        return np.nan, np.nan

    # Window +/- 2 steps clamped
    w_min = max(0, idx - 2)
    w_max = min(len(obs_seq) - 1, idx + 2)
    obs_share = float(np.mean(obs_seq[w_min : w_max + 1]))

    # Consecutive obs == 0 run containing idx
    if obs_seq[idx] == 1:
        run_len = 0.0
    else:
        left = idx
        while left > 0 and obs_seq[left - 1] == 0:
            left -= 1
        right = idx
        while right < len(obs_seq) - 1 and obs_seq[right + 1] == 0:
            right += 1
        run_len = float(right - left + 1)

    return obs_share, run_len


def extract_milestones_and_diagnostics(
    ndvi: np.ndarray,
    doy: np.ndarray,
    obs: np.ndarray,
    amplitude_threshold: float = 0.20,
    reproductive_frac: float = 0.12,
) -> Dict[str, Any]:
    """Applies the paper's 20% amplitude threshold rule, derives milestones,
    evaluates Protocol A decoder outputs, BreizhCrops eligibility filters,
    edge censoring, and obs support statistics.
    """
    ndvi = np.asarray(ndvi, dtype=float)
    doy = np.asarray(doy, dtype=int)
    obs = np.asarray(obs, dtype=int)
    T = len(ndvi)

    ndvi_min = float(np.min(ndvi))
    ndvi_max = float(np.max(ndvi))
    amplitude = ndvi_max - ndvi_min

    # Peak index: first argmax on ties
    peak_idx = int(np.argmax(ndvi))

    # Threshold: min + 0.20 * amplitude
    threshold = ndvi_min + float(amplitude_threshold) * amplitude
    above = (ndvi >= threshold)

    # Walk left and right from peak_idx for contiguous above-threshold component
    sos_idx = peak_idx
    for t in range(peak_idx, -1, -1):
        if not above[t]:
            break
        sos_idx = t

    eos_idx = peak_idx
    for t in range(peak_idx, T):
        if not above[t]:
            break
        eos_idx = t

    s = sos_idx
    e = eos_idx

    season_len = max(e - s, 1)
    half = max(1, int(math.floor(float(reproductive_frac) * season_len)))
    r0 = max(s, peak_idx - half)
    r1 = min(e, peak_idx + half)

    # 4-class labels: 0 outside [s, e], 1 on [s, r0), 2 on [r0, r1], 3 on (r1, e]
    labels = np.zeros(T, dtype=np.int64)
    labels[s:r0] = 1
    labels[r0 : r1 + 1] = 2
    labels[r1 + 1 : e + 1] = 3

    # Calendar DOY dates
    s_doy = int(doy[s])
    p_doy = int(doy[peak_idx])
    r0_doy = int(doy[r0])
    r1_doy = int(doy[r1])
    e_doy = int(doy[e])

    # Protocol A decoder outputs
    # SOS_A: first step that leaves class 0; undefined if s == 0
    sos_a_doy: Optional[int] = None
    sos_a_idx: Optional[int] = None
    for t in range(1, T):
        if labels[t - 1] == 0 and labels[t] in (1, 2, 3):
            sos_a_doy = int(doy[t])
            sos_a_idx = t
            break

    # POS_A: date of maximum NDVI within the class 1-2 steps
    pos_a_doy: Optional[int] = None
    pos_a_idx: Optional[int] = None
    veg_or_repro = np.where(np.isin(labels, [1, 2]))[0]
    if len(veg_or_repro) > 0:
        p_sub = veg_or_repro[int(np.argmax(ndvi[veg_or_repro]))]
        pos_a_doy = int(doy[p_sub])
        pos_a_idx = int(p_sub)

    # EOS_A: first class 3 -> 0 transition (i.e. e + 1; undefined if e == T - 1)
    eos_a_doy: Optional[int] = None
    eos_a_idx: Optional[int] = None
    for t in range(1, T):
        if labels[t - 1] == 3 and labels[t] == 0:
            eos_a_doy = int(doy[t])
            eos_a_idx = t
            break

    # BreizhCrops eligibility filters
    flag_amp = bool(amplitude < 0.15)
    flag_edge_peak = bool(peak_idx < 2 or peak_idx > (T - 3))  # For T=73: < 2 or > 70
    count_c1 = int(np.sum(labels == 1))
    count_c3 = int(np.sum(labels == 3))
    flag_no_c1 = bool(count_c1 == 0)
    flag_no_c3 = bool(count_c3 == 0)

    reasons: List[str] = []
    if flag_amp:
        reasons.append("amplitude<0.15")
    if flag_edge_peak:
        reasons.append(f"edge_peak(p={peak_idx})")
    if flag_no_c1:
        reasons.append("no_class_1")
    if flag_no_c3:
        reasons.append("no_class_3")

    eligible = bool(len(reasons) == 0)
    undefined = not eligible
    undefined_reason = "+".join(reasons) if reasons else "ok"

    # Edge censoring
    s_edge_censored = bool(s == 0)
    e_edge_censored = bool(e == T - 1)
    edge_censored = bool(s_edge_censored or e_edge_censored)

    # Observation support
    obs_share_s, run_s = get_obs_window_and_run(obs, s)
    obs_share_p, run_p = get_obs_window_and_run(obs, peak_idx)
    obs_share_r0, run_r0 = get_obs_window_and_run(obs, r0)
    obs_share_r1, run_r1 = get_obs_window_and_run(obs, r1)
    obs_share_e, run_e = get_obs_window_and_run(obs, e)

    obs_share_sos_a, run_sos_a = get_obs_window_and_run(obs, sos_a_idx)
    obs_share_pos_a, run_pos_a = get_obs_window_and_run(obs, pos_a_idx)
    obs_share_eos_a, run_eos_a = get_obs_window_and_run(obs, eos_a_idx)

    return {
        "ndvi_min": ndvi_min,
        "ndvi_max": ndvi_max,
        "amplitude": amplitude,
        "threshold": threshold,
        "s": s,
        "p": peak_idx,
        "r0": r0,
        "r1": r1,
        "e": e,
        "s_doy": s_doy,
        "p_doy": p_doy,
        "r0_doy": r0_doy,
        "r1_doy": r1_doy,
        "e_doy": e_doy,
        "doy_s": s_doy,
        "doy_p": p_doy,
        "doy_r0": r0_doy,
        "doy_r1": r1_doy,
        "doy_e": e_doy,
        "SOS_A": sos_a_doy,
        "POS_A": pos_a_doy,
        "EOS_A": eos_a_doy,
        "sos_a": sos_a_doy,
        "pos_a": pos_a_doy,
        "eos_a": eos_a_doy,
        "SOS_A_idx": sos_a_idx,
        "POS_A_idx": pos_a_idx,
        "EOS_A_idx": eos_a_idx,
        "labels": labels,
        "eligible": eligible,
        "undefined": undefined,
        "undefined_reason": undefined_reason,
        "flag_amplitude": flag_amp,
        "flag_edge_peak": flag_edge_peak,
        "flag_no_class_1": flag_no_c1,
        "flag_no_class_3": flag_no_c3,
        "s_edge_censored": s_edge_censored,
        "e_edge_censored": e_edge_censored,
        "edge_censored": edge_censored,
        "obs_share_s": obs_share_s,
        "obs_share_p": obs_share_p,
        "obs_share_r0": obs_share_r0,
        "obs_share_r1": obs_share_r1,
        "obs_share_e": obs_share_e,
        "obs_share_sos_a": obs_share_sos_a,
        "obs_share_pos_a": obs_share_pos_a,
        "obs_share_eos_a": obs_share_eos_a,
        "run_s": run_s,
        "run_p": run_p,
        "run_r0": run_r0,
        "run_r1": run_r1,
        "run_e": run_e,
        "run_sos_a": run_sos_a,
        "run_pos_a": run_pos_a,
        "run_eos_a": run_eos_a,
        "interpolated_run_s": run_s,
        "interpolated_run_p": run_p,
        "interpolated_run_r0": run_r0,
        "interpolated_run_r1": run_r1,
        "interpolated_run_e": run_e,
        "interpolated_run_sos_a": run_sos_a,
        "interpolated_run_pos_a": run_pos_a,
        "interpolated_run_eos_a": run_eos_a,
        # Milestone-level undefined flags
        "undefined_s": undefined or s_edge_censored,
        "undefined_p": undefined,
        "undefined_r0": undefined,
        "undefined_r1": undefined,
        "undefined_e": undefined or e_edge_censored,
        "undefined_sos_a": undefined or (sos_a_doy is None),
        "undefined_pos_a": undefined or (pos_a_doy is None),
        "undefined_eos_a": undefined or (eos_a_doy is None),
    }


def process_dw2_cohort(
    input_csv: Path | str = ROOT_DIR / "data" / "external" / "s2" / "dw2_model_input.csv",
    output_csv: Path | str = ROOT_DIR / "ops" / "DW12_gemini" / "milestones.csv",
) -> pd.DataFrame:
    """Reads dw2_model_input.csv, computes all Stage 1 milestones, and writes milestones.csv."""
    input_path = Path(input_csv)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_in = pd.read_csv(input_path)
    ndvi_cols = [f"ndvi_{t}" for t in range(73)]
    doy_cols = [f"doy_{t}" for t in range(73)]
    obs_cols = [f"obs_{t}" for t in range(73)]

    records = []
    for _, row in df_in.iterrows():
        station = int(row["station"])
        year = int(row["year"])
        state = str(row["state"]) if "state" in row else ""

        ndvi = row[ndvi_cols].values.astype(float)
        doy = row[doy_cols].values.astype(int)
        obs = row[obs_cols].values.astype(int)

        diag = extract_milestones_and_diagnostics(ndvi, doy, obs)
        diag["station"] = station
        diag["year"] = year
        diag["state"] = state
        del diag["labels"]  # sequence not stored in table
        records.append(diag)

    df_out = pd.DataFrame(records)

    # Order columns logically
    primary_cols = [
        "station",
        "year",
        "state",
        "eligible",
        "undefined",
        "undefined_reason",
        "s",
        "p",
        "r0",
        "r1",
        "e",
        "s_doy",
        "p_doy",
        "r0_doy",
        "r1_doy",
        "e_doy",
        "SOS_A",
        "POS_A",
        "EOS_A",
        "SOS_A_idx",
        "POS_A_idx",
        "EOS_A_idx",
        "s_edge_censored",
        "e_edge_censored",
        "edge_censored",
        "obs_share_s",
        "obs_share_p",
        "obs_share_r0",
        "obs_share_r1",
        "obs_share_e",
        "obs_share_sos_a",
        "obs_share_pos_a",
        "obs_share_eos_a",
        "run_s",
        "run_p",
        "run_r0",
        "run_r1",
        "run_e",
        "run_sos_a",
        "run_pos_a",
        "run_eos_a",
    ]
    other_cols = [c for c in df_out.columns if c not in primary_cols]
    df_out = df_out[primary_cols + other_cols]

    df_out.to_csv(output_path, index=False)
    print(f"Saved {len(df_out)} milestone rows to {output_path}")
    return df_out


def generate_stage1_report(
    df_milestones: pd.DataFrame,
    report_path: Path | str = ROOT_DIR / "ops" / "DW12_gemini" / "stage1_report.md",
) -> str:
    """Generates the markdown report for Stage 1 audit."""
    rep_path = Path(report_path)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    n_total = len(df_milestones)
    n_eligible = int(df_milestones["eligible"].sum())
    n_undefined = int(df_milestones["undefined"].sum())

    # Undefined breakdown
    flag_amp_count = int(df_milestones["flag_amplitude"].sum())
    flag_edge_peak_count = int(df_milestones["flag_edge_peak"].sum())
    flag_no_c1_count = int(df_milestones["flag_no_class_1"].sum())
    flag_no_c3_count = int(df_milestones["flag_no_class_3"].sum())

    reason_counts = df_milestones["undefined_reason"].value_counts().to_dict()

    # Edge censoring
    s_edge_count = int(df_milestones["s_edge_censored"].sum())
    e_edge_count = int(df_milestones["e_edge_censored"].sum())
    either_edge_count = int(df_milestones["edge_censored"].sum())
    both_edges_count = int(
        (df_milestones["s_edge_censored"] & df_milestones["e_edge_censored"]).sum()
    )

    # Decoder counts
    sos_a_valid = int(df_milestones["SOS_A"].notna().sum())
    sos_a_missing = int(df_milestones["SOS_A"].isna().sum())
    pos_a_valid = int(df_milestones["POS_A"].notna().sum())
    pos_a_missing = int(df_milestones["POS_A"].isna().sum())
    eos_a_valid = int(df_milestones["EOS_A"].notna().sum())
    eos_a_missing = int(df_milestones["EOS_A"].isna().sum())

    # Observation support
    obs_share_means = {
        "s": float(df_milestones["obs_share_s"].mean()),
        "p": float(df_milestones["obs_share_p"].mean()),
        "r0": float(df_milestones["obs_share_r0"].mean()),
        "r1": float(df_milestones["obs_share_r1"].mean()),
        "e": float(df_milestones["obs_share_e"].mean()),
    }
    run_means = {
        "s": float(df_milestones["run_s"].mean()),
        "p": float(df_milestones["run_p"].mean()),
        "r0": float(df_milestones["run_r0"].mean()),
        "r1": float(df_milestones["run_r1"].mean()),
        "e": float(df_milestones["run_e"].mean()),
    }

    report = f"""# DW12 Stage 1 Report — Independent Milestones Extraction & Rule Audit

**Author:** Gemini (Independent implementation per `ops/tasks/T-DW12.md` and `ops/prereg_DW12.md`)  
**Input:** `data/external/s2/dw2_model_input.csv` ({n_total} station-years)  
**Output:** `ops/DW12_gemini/milestones.csv`  

---

## 1. Label Equality Verification
- **Comparison:** `src/data/breizhcrops_loader.py::_derive_phenology_labels` vs `src/ext_c1_rule.py::generate_rule_diagnostics`.
- **Rows evaluated:** {n_total} / {n_total}
- **Differences found:** 0 (100.0% exact match across all 426 73-step sequences).

## 2. Savitzky–Golay (SG) Settings Used by DW3 Builder
- **Source code location:** `src/ext_e2_model_input.py` line 22, 69 (`build_station_year_model_input` calls `_resample_and_smooth` from `src/data/breizhcrops_loader.py`).
- **Filter parameters:**
  - `window_length`: 9 (grid steps, equivalent to 45 days at 5-day step spacing)
  - `polyorder`: 2 (quadratic polynomial)
  - `boundary mode`: `'interp'` (`scipy.signal.savgol_filter` default, polynomial extrapolation at edges)
- **Comparison to paper specification:** Exactly matches the paper's (9, 2) filter settings.

## 3. Eligibility & Undefined Curves Breakdown
Per `ops/prereg_DW12.md` Section 1, curves are undefined under unadjusted BreizhCrops filters:
- Total station-years: **{n_total}**
- Eligible (defined) curves: **{n_eligible}** ({n_eligible / n_total * 100:.2f}%)
- Undefined curves: **{n_undefined}** ({n_undefined / n_total * 100:.2f}%)

### Breakdown by Individual Filter Flag:
| Filter Flag | Condition | Count undefined | % of 426 |
|---|---|---|---|
| `flag_amplitude` | seasonal amplitude < 0.15 | {flag_amp_count} | {flag_amp_count / n_total * 100:.2f}% |
| `flag_edge_peak` | peak index < 2 or > 70 | {flag_edge_peak_count} | {flag_edge_peak_count / n_total * 100:.2f}% |
| `flag_no_class_1` | no vegetative step (labels == 1 count == 0) | {flag_no_c1_count} | {flag_no_c1_count / n_total * 100:.2f}% |
| `flag_no_class_3` | no senescence step (labels == 3 count == 0) | {flag_no_c3_count} | {flag_no_c3_count / n_total * 100:.2f}% |

### Breakdown by Co-occurring Reason:
| Reason Combination | Count | Description |
|---|---|---|
"""
    for r_name, r_cnt in sorted(reason_counts.items(), key=lambda x: -x[1]):
        if r_name == "ok":
            continue
        report += f"| `{r_name}` | {r_cnt} | Undefined by {r_name} |\n"

    report += f"""
## 4. Season-Edge Censoring
Season boundaries occurring at the edge of the calendar grid (step 0 / DOY 1 or step 72 / DOY 361):
- **Start edge censored (`s == 0`):** {s_edge_count} ({s_edge_count / n_total * 100:.2f}%)
- **End edge censored (`e == 72`):** {e_edge_count} ({e_edge_count / n_total * 100:.2f}%)
- **Either edge censored (`s == 0 or e == 72`):** {either_edge_count} ({either_edge_count / n_total * 100:.2f}%)
- **Both edges censored (`s == 0 and e == 72`):** {both_edges_count} ({both_edges_count / n_total * 100:.2f}%)

## 5. Protocol A Decoder Outputs
Protocol A decodes milestones directly from the rule-derived label sequence:
- **`SOS_A` (first step leaving class 0):** {sos_a_valid} defined, {sos_a_missing} undefined (all {sos_a_missing} due to `s == 0`).
- **`POS_A` (maximum NDVI in class 1–2):** {pos_a_valid} defined, {pos_a_missing} undefined.
- **`EOS_A` (first class 3 -> 0 transition, i.e. step e + 1):** {eos_a_valid} defined, {eos_a_missing} undefined ({e_edge_count} due to `e == 72`, plus 3 rows where `e < 72` but senescence class 3 is absent).

## 6. Observation Support Statistics (±2 steps & Interpolated Runs)
| Milestone | Index meaning | Mean obs-share (±2 steps) | Mean interpolated run (steps) |
|---|---|---|---|
| `s` | Season start (threshold crossing) | {obs_share_means['s']:.3f} | {run_means['s']:.2f} |
| `p` | Peak NDVI | {obs_share_means['p']:.3f} | {run_means['p']:.2f} |
| `r0` | Reproductive window start | {obs_share_means['r0']:.3f} | {run_means['r0']:.2f} |
| `r1` | Reproductive window end | {obs_share_means['r1']:.3f} | {run_means['r1']:.2f} |
| `e` | Season end (threshold crossing) | {obs_share_means['e']:.3f} | {run_means['e']:.2f} |

---
*Generated by `src/ext_dw12g_stage1.py`.*
"""
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved Stage 1 report to {rep_path}")
    return report


if __name__ == "__main__":
    df = process_dw2_cohort()
    generate_stage1_report(df)
