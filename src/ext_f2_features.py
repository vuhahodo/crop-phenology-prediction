"""Feature extraction and frozen logit caching for Job F2 (Step 2 of prereg_F1).

Per prereg_F1 §2:
- Frozen Transformer backbone in permanent eval mode.
- Precomputes and saves frozen logits once to:
  results/preds/ext_F2_frozen_logits_{split}_{seed}.npz
- Features extracted from smoothed NDVI input x_t (length T=73):
  u_t = (x_t - min) / max(max - min, 1e-6)
  Du-_t = u_t - u_{t-1} with Du-_0 = 0
  Du+_t = u_{t+1} - u_t with Du+_{72} = 0
  d_t = (t - p) / 72.0 with p = first argmax of x
- Configurations:
  Diag-Amp (k=3): [u, Du-, Du+]
  Diag-Peak (k=1): [d]
  Diag-Both (k=4): [u, Du-, Du+, d]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import NDVISequenceDataset, SeasonRecord
from src.models.transformer import NDVITransformer
from src.train import load_records

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "results" / "models_b0c"
PREDS_DIR = ROOT_DIR / "results" / "preds"

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
CONFIG_K = {
    "Diag-Amp": 3,
    "Diag-Peak": 1,
    "Diag-Both": 4,
}


def extract_features_single_sequence(
    x: np.ndarray,
    config: str,
) -> np.ndarray:
    """Extract temporal features from a single smoothed NDVI sequence.

    Parameters
    ----------
    x : np.ndarray
        1D array of smoothed NDVI values, shape (T,).
    config : str
        One of 'Diag-Amp', 'Diag-Peak', 'Diag-Both'.

    Returns
    -------
    np.ndarray
        Feature array of shape (T, k).
    """
    T = len(x)
    assert T == 73, f"Expected length 73, got {T}"

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    denom = max(x_max - x_min, 1e-6)
    u = (x - x_min) / denom

    # Backward differences: Du-_0 = 0, Du-_t = u_t - u_{t-1}
    du_minus = np.zeros(T, dtype=np.float32)
    du_minus[1:] = u[1:] - u[:-1]

    # Forward differences: Du+_{72} = 0, Du+_t = u_{t+1} - u_t
    du_plus = np.zeros(T, dtype=np.float32)
    du_plus[:-1] = u[1:] - u[:-1]

    # First argmax
    p = int(np.argmax(x))
    d = (np.arange(T, dtype=np.float32) - float(p)) / 72.0

    if config == "Diag-Amp":
        return np.stack([u.astype(np.float32), du_minus, du_plus], axis=-1)  # (T, 3)
    elif config == "Diag-Peak":
        return d[:, np.newaxis].astype(np.float32)  # (T, 1)
    elif config == "Diag-Both":
        return np.stack([u.astype(np.float32), du_minus, du_plus, d], axis=-1)  # (T, 4)
    else:
        raise ValueError(f"Unknown config: {config}. Must be Diag-Amp, Diag-Peak, or Diag-Both.")


def extract_features_dataset(
    ndvi_array: np.ndarray,
    config: str,
) -> np.ndarray:
    """Extract features for all seasons in a dataset.

    Parameters
    ----------
    ndvi_array : np.ndarray
        Array of shape (N, T).
    config : str
        Configuration name.

    Returns
    -------
    np.ndarray
        Array of shape (N, T, k).
    """
    N, T = ndvi_array.shape
    feats = [extract_features_single_sequence(ndvi_array[i], config) for i in range(N)]
    return np.stack(feats, axis=0)


def precompute_and_save_frozen_logits(
    splits: list[str] = ["train", "val", "test"],
    seeds: list[int] = SEEDS,
) -> dict[str, Any]:
    """Compute and save frozen Transformer logits for all splits and seeds."""
    PREDS_DIR.mkdir(parents=True, exist_ok=True)

    saved_files = []
    split_meta = {}

    for split in splits:
        print(f"Loading {split} records...")
        records = load_records(split)
        ds = NDVISequenceDataset(records, max_len=73)
        loader = DataLoader(ds, batch_size=64, shuffle=False)

        trues, doys, ndvis, masks, ids = [], [], [], [], []
        for b in loader:
            trues.append(b["y"].numpy())
            doys.append(b["doy"].numpy())
            ndvis.append(b["ndvi"].numpy())
            masks.append(b["mask"].numpy())
            ids.extend(b["season_id"])

        meta = {
            "loader": loader,
            "y_true": np.concatenate(trues),
            "doy": np.concatenate(doys),
            "ndvi": np.concatenate(ndvis),
            "mask": np.concatenate(masks),
            "season_ids": np.array(ids),
        }
        split_meta[split] = meta

        print(f"Computing frozen logits for {split} split across {len(seeds)} seeds...")
        for s in seeds:
            out_file = PREDS_DIR / f"ext_F2_frozen_logits_{split}_{s}.npz"
            if out_file.exists():
                print(f"  [cached] {out_file.name}")
                saved_files.append(out_file)
                continue

            model = NDVITransformer(in_channels=3)
            ckpt = MODELS_DIR / f"transformer_{s}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()

            batch_logits = []
            with torch.no_grad():
                for b in loader:
                    logits = model(b["x"])
                    batch_logits.append(logits.numpy())

            logits_arr = np.concatenate(batch_logits, axis=0)

            np.savez_compressed(
                out_file,
                logits=logits_arr.astype(np.float32),
                y_true=meta["y_true"].astype(np.int64),
                mask=meta["mask"].astype(bool),
                doy=meta["doy"].astype(np.int64),
                ndvi=meta["ndvi"].astype(np.float32),
                season_ids=meta["season_ids"],
            )
            print(f"  [saved] {out_file.name} (shape {logits_arr.shape})")
            saved_files.append(out_file)

    return {"saved_files": saved_files, "split_meta": split_meta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute frozen logits and test feature extraction.")
    args = parser.parse_args()
    res = precompute_and_save_frozen_logits()
    print(f"Successfully cached frozen logits: {len(res['saved_files'])} files.")
