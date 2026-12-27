"""# NOT RUN – DATA NOT OBTAINED

src/ext_sickle_stub.py — SICKLE Benchmark Readiness Stub & Evaluation Pipeline.

Task Reference: T-J10 (Job J10)
Bound by: ops/tasks/T-J8-J9-J10.md, ops/tasks/COMMON_RULES.md, ops/SICKLE_PROTOCOL.md

DISCLAIMER:
SICKLE data has NOT been obtained (access requires Google-Form approval).
NO empirical SICKLE results are claimed.
This module provides a schema-agnostic readiness pipeline and unit tests helper
functions on SYNTHETIC data only.

Dataset facts (from public literature/README):
- 351 paddy rice samples across 145 unique agricultural plots in Cauvery Delta, Tamil Nadu, India.
- Sowing, transplanting, and harvest dates (farmer-recalled survey dates, noisy).
- Multi-modal satellite series: Sentinel-1 (VV, VH), Sentinel-2 (optical), Landsat-8.
"""
from dataclasses import dataclass
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
OPS_DIR = ROOT_DIR / "ops"
(OPS_DIR / "done").mkdir(parents=True, exist_ok=True)


@dataclass
class SickleRecord:
    """Schema-agnostic container for SICKLE field observations."""
    plot_id: str
    sample_id: str
    season_name: str  # Kuruvai, Samba, or Thaladi
    doy_seq: np.ndarray  # (T,) day of year
    ndvi_seq: np.ndarray  # (T,) NDVI optical profile
    sar_vv: Optional[np.ndarray] = None  # (T,) Sentinel-1 VV backscatter
    sar_vh: Optional[np.ndarray] = None  # (T,) Sentinel-1 VH backscatter
    sowing_doy: Optional[float] = None
    transplanting_doy: Optional[float] = None
    harvest_doy: Optional[float] = None


def split_by_plot(
    records: List[SickleRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[SickleRecord], List[SickleRecord], List[SickleRecord]]:
    """Partition records by physical plot_id to prevent spatial autocorrelation leakage.
    
    Enforces strict zero-overlap assertion between splits:
      train_plots ∩ val_plots = ∅
      train_plots ∩ test_plots = ∅
      val_plots ∩ test_plots = ∅
    """
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0)
    rng = np.random.default_rng(seed)
    
    unique_plots = sorted(list({r.plot_id for r in records}))
    n_plots = len(unique_plots)
    shuffled_plots = rng.permutation(unique_plots)
    
    n_train = int(np.round(n_plots * train_ratio))
    n_val = int(np.round(n_plots * val_ratio))
    
    train_plots = set(shuffled_plots[:n_train])
    val_plots = set(shuffled_plots[n_train : n_train + n_val])
    test_plots = set(shuffled_plots[n_train + n_val :])
    
    # Strict spatial disjointness assertions
    assert len(train_plots & val_plots) == 0, "Spatial leakage between train and val!"
    assert len(train_plots & test_plots) == 0, "Spatial leakage between train and test!"
    assert len(val_plots & test_plots) == 0, "Spatial leakage between val and test!"
    
    train_recs = [r for r in records if r.plot_id in train_plots]
    val_recs = [r for r in records if r.plot_id in val_plots]
    test_recs = [r for r in records if r.plot_id in test_plots]
    
    return train_recs, val_recs, test_recs


def evaluate_event_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    plot_ids: Optional[List[str]] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute regression metrics: MAE, RMSE, Acc within ±7 days, Acc within ±15 days.
    
    Optionally computes plot-clustered bootstrap confidence intervals if plot_ids provided.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    valid_mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[valid_mask]
    yp = y_pred[valid_mask]
    n = len(yt)
    
    if n == 0:
        return {"mae": np.nan, "rmse": np.nan, "acc_7d": np.nan, "acc_15d": np.nan, "n": 0}
        
    diffs = np.abs(yp - yt)
    mae = float(np.mean(diffs))
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
    acc_7d = float(np.mean(diffs <= 7.0) * 100.0)
    acc_15d = float(np.mean(diffs <= 15.0) * 100.0)
    
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "acc_7d_pct": acc_7d,
        "acc_15d_pct": acc_15d,
        "n_samples": n,
    }
    
    # Plot-clustered bootstrap
    if plot_ids is not None and n_bootstrap > 0:
        valid_plots = np.asarray(plot_ids)[valid_mask]
        unique_plots = np.unique(valid_plots)
        rng = np.random.default_rng(seed)
        
        boot_maes = []
        for _ in range(n_bootstrap):
            resampled_plots = rng.choice(unique_plots, size=len(unique_plots), replace=True)
            # Gather indices of selected plots
            idx_list = []
            for p in resampled_plots:
                idx_list.extend(np.where(valid_plots == p)[0])
            if len(idx_list) > 0:
                boot_maes.append(float(np.mean(diffs[idx_list])))
                
        if boot_maes:
            metrics["mae_ci95_lo"] = float(np.percentile(boot_maes, 2.5))
            metrics["mae_ci95_hi"] = float(np.percentile(boot_maes, 97.5))
            
    return metrics


class RegionalMeanBaseline:
    """Baseline predicting regional mean event date per season from training data."""
    def __init__(self):
        self.season_means: Dict[str, Dict[str, float]] = {}

    def fit(self, train_recs: List[SickleRecord]):
        grouped: Dict[str, Dict[str, List[float]]] = {}
        for r in train_recs:
            if r.season_name not in grouped:
                grouped[r.season_name] = {"sowing": [], "transplanting": [], "harvest": []}
            if r.sowing_doy is not None:
                grouped[r.season_name]["sowing"].append(r.sowing_doy)
            if r.transplanting_doy is not None:
                grouped[r.season_name]["transplanting"].append(r.transplanting_doy)
            if r.harvest_doy is not None:
                grouped[r.season_name]["harvest"].append(r.harvest_doy)
                
        for s_name, events in grouped.items():
            self.season_means[s_name] = {
                evt: float(np.mean(vals)) if vals else np.nan for evt, vals in events.items()
            }

    def predict(self, rec: SickleRecord, event_type: str) -> float:
        if rec.season_name in self.season_means:
            return self.season_means[rec.season_name].get(event_type, np.nan)
        return np.nan


class NDVIThresholdBaseline:
    """Baseline extracting transplanting and harvest from relative NDVI amplitude crossings."""
    def __init__(self, threshold: float = 0.20):
        self.threshold = threshold

    def predict(self, rec: SickleRecord) -> Dict[str, Optional[float]]:
        ndvi = rec.ndvi_seq
        doy = rec.doy_seq
        if len(ndvi) < 5:
            return {"transplanting_doy": None, "harvest_doy": None}
            
        min_v = float(np.min(ndvi))
        max_v = float(np.max(ndvi))
        amp = max_v - min_v
        if amp < 0.15:
            return {"transplanting_doy": None, "harvest_doy": None}
            
        peak_idx = int(np.argmax(ndvi))
        thresh_val = min_v + self.threshold * amp
        
        # Transplanting: first crossing upward before peak
        t_doy = None
        for i in range(1, peak_idx + 1):
            if ndvi[i - 1] <= thresh_val <= ndvi[i]:
                t_doy = float(doy[i])
                break
                
        # Harvest: crossing downward after peak
        h_doy = None
        for i in range(peak_idx, len(ndvi) - 1):
            if ndvi[i] >= thresh_val >= ndvi[i + 1]:
                h_doy = float(doy[i + 1])
                break
                
        return {"transplanting_doy": t_doy, "harvest_doy": h_doy}


def mask_causal(record: SickleRecord, eval_doy: float) -> SickleRecord:
    """Causal evaluation helper: mask all observations occurring after eval_doy."""
    valid_idx = np.where(record.doy_seq <= eval_doy)[0]
    return SickleRecord(
        plot_id=record.plot_id,
        sample_id=record.sample_id,
        season_name=record.season_name,
        doy_seq=record.doy_seq[valid_idx],
        ndvi_seq=record.ndvi_seq[valid_idx],
        sar_vv=record.sar_vv[valid_idx] if record.sar_vv is not None else None,
        sar_vh=record.sar_vh[valid_idx] if record.sar_vh is not None else None,
        sowing_doy=record.sowing_doy,
        transplanting_doy=record.transplanting_doy,
        harvest_doy=record.harvest_doy,
    )


# ---------------------------------------------------------------------------
# Synthetic Unit Tests (Validation on synthetic data only)
# ---------------------------------------------------------------------------
def run_synthetic_unit_tests():
    """Unit test all helper functions on synthetic dummy records."""
    print("=" * 70)
    print("RUNNING SICKLE READINESS UNIT TESTS (SYNTHETIC DATA ONLY)")
    print("=" * 70)
    
    # 1. Generate 30 synthetic records across 10 plots
    dummy_records = []
    seasons = ["Kuruvai", "Samba", "Thaladi"]
    for p_idx in range(10):
        plot_name = f"plot_{p_idx:03d}"
        for s_idx in range(3):
            sample_name = f"sample_{p_idx}_{s_idx}"
            s_name = seasons[s_idx]
            
            # Synthetic 36-step time series (10-day step)
            doy_arr = np.arange(1, 361, 10)
            t_center = 100 + s_idx * 90
            ndvi_arr = 0.15 + 0.65 * np.exp(-((doy_arr - t_center) / 35.0) ** 2)
            
            sowing = float(t_center - 45)
            transplant = float(t_center - 25)
            harvest = float(t_center + 45)
            
            dummy_records.append(
                SickleRecord(
                    plot_id=plot_name,
                    sample_id=sample_name,
                    season_name=s_name,
                    doy_seq=doy_arr,
                    ndvi_seq=ndvi_arr,
                    sowing_doy=sowing,
                    transplanting_doy=transplant,
                    harvest_doy=harvest,
                )
            )
            
    assert len(dummy_records) == 30
    
    # 2. Test plot-level split
    tr, va, te = split_by_plot(dummy_records, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=123)
    tr_p = {r.plot_id for r in tr}
    va_p = {r.plot_id for r in va}
    te_p = {r.plot_id for r in te}
    
    assert len(tr_p & va_p) == 0, "Train-val plot overlap!"
    assert len(tr_p & te_p) == 0, "Train-test plot overlap!"
    assert len(va_p & te_p) == 0, "Val-test plot overlap!"
    print(f"[PASS] Split by plot verified: Train={len(tr_p)} plots, Val={len(va_p)} plots, Test={len(te_p)} plots.")
    
    # 3. Test RegionalMeanBaseline
    base_mean = RegionalMeanBaseline()
    base_mean.fit(tr)
    pred_t = base_mean.predict(te[0], "transplanting")
    assert not np.isnan(pred_t)
    print(f"[PASS] RegionalMeanBaseline prediction: {pred_t:.1f} DOY")
    
    # 4. Test NDVIThresholdBaseline
    base_thresh = NDVIThresholdBaseline(threshold=0.20)
    res = base_thresh.predict(te[0])
    assert res["transplanting_doy"] is not None
    assert res["harvest_doy"] is not None
    print(f"[PASS] NDVIThresholdBaseline prediction: Transplant={res['transplanting_doy']:.1f}, Harvest={res['harvest_doy']:.1f}")
    
    # 5. Test metric evaluation with clustered bootstrap
    y_true_synth = np.array([120.0, 130.0, 210.0, 220.0])
    y_pred_synth = np.array([122.0, 135.0, 208.0, 235.0])
    plot_ids_synth = ["p1", "p1", "p2", "p2"]
    
    m_dict = evaluate_event_metrics(y_true_synth, y_pred_synth, plot_ids=plot_ids_synth, n_bootstrap=200)
    assert np.isclose(m_dict["mae"], 6.0)
    assert "mae_ci95_lo" in m_dict
    assert "mae_ci95_hi" in m_dict
    print(f"[PASS] Clustered bootstrap metrics: MAE={m_dict['mae']:.2f}d (95% CI: [{m_dict['mae_ci95_lo']:.2f}, {m_dict['mae_ci95_hi']:.2f}])")
    
    # 6. Test causal masking
    causal_rec = mask_causal(dummy_records[0], eval_doy=120.0)
    assert np.max(causal_rec.doy_seq) <= 120.0
    print(f"[PASS] Causal masking verified: max DOY is {np.max(causal_rec.doy_seq)} <= 120.0.")
    
    print("\nALL SICKLE STUB UNIT TESTS PASSED SUCCESSFULLY (SYNTHETIC DATA ONLY)!\n")


def write_j10_json():
    """Write ops/done/J10.json."""
    time.sleep(1.0)
    out_done = OPS_DIR / "done" / "J10.json"
    
    files_to_hash = [
        "src/ext_sickle_stub.py",
        "ops/SICKLE_PROTOCOL.md",
    ]
    
    file_entries = []
    for rel_p in files_to_hash:
        fp = ROOT_DIR / rel_p
        assert fp.exists(), f"Missing required file: {fp}"
        content = fp.read_bytes()
        h = hashlib.sha256(content).hexdigest()
        lines_cnt = len(content.decode("utf-8", errors="replace").splitlines())
        file_entries.append({
            "path": rel_p,
            "sha256": h,
            "rows_or_lines": lines_cnt,
        })
        
    done_dict = {
        "job": "J10",
        "status": "NOT RUN - DATA NOT OBTAINED",
        "files": file_entries,
        "data_status": "SICKLE dataset requires Google-Form access application; data has not been obtained or downloaded. No empirical claims regarding SICKLE are made.",
        "stub_readiness": "Schema-agnostic skeleton implemented with plot-level spatial CV splitter, clustered bootstrap metrics (MAE, RMSE, Acc ±7d/15d), regional mean and dynamic threshold baselines, and causal masking.",
        "unit_test_status": "All helper functions unit tested on synthetic dummy records with 100% assertions passed.",
        "blocked": ["SICKLE_DATA_ACCESS: requires Google Form approval from dataset authors"],
        "unverified": [],
    }
    
    with open(out_done, "w", encoding="utf-8") as f:
        json.dump(done_dict, f, indent=2)
    print(f"[OK] Saved {out_done}")


def main():
    run_synthetic_unit_tests()
    write_j10_json()


if __name__ == "__main__":
    main()
