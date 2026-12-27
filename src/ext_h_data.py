"""src/ext_h_data.py — Immutable data packs and secure loaders for Job H1.

Responsibilities:
- In preflight only: loads records from existing data/frh01_cache.pkl, asserts data integrity
  (1857/399/399 sizes, 3 channels, 73 steps, disjoint identifiers, finite values),
  and writes immutable packs:
    data/external/h/ext_H_train.npz
    data/external/h/ext_H_val.npz
    data/external/h/ext_H_test_sealed.npz
- In training/screening: loads train/val packs only. Explicitly raises PermissionError if any
  training worker attempts to load the test pack or access test data.

This module is strictly import-safe.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent


class HPackDataset(Dataset):
    """PyTorch Dataset wrapping an immutable H .npz pack."""

    def __init__(self, pack_path: str | Path):
        self.pack_path = Path(pack_path)
        data = np.load(self.pack_path, allow_pickle=False)
        self.x = torch.from_numpy(data["x"].astype(np.float32))
        self.y = torch.from_numpy(data["y"].astype(np.int64))
        self.mask = torch.from_numpy(data["mask"].astype(bool))
        self.doy = torch.from_numpy(data["doy"].astype(np.int64))
        self.ndvi = torch.from_numpy(data["ndvi"].astype(np.float32))
        self.season_ids = [str(sid) for sid in data["season_ids"]]
        self.n_samples = len(self.x)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "x": self.x[idx],
            "y": self.y[idx],
            "mask": self.mask[idx],
            "doy": self.doy[idx],
            "ndvi": self.ndvi[idx],
            "season_id": self.season_ids[idx],
        }


def load_pack(
    pack_path: str | Path,
    allow_test: bool = False,
) -> HPackDataset:
    """Load an immutable .npz pack with strict screening access enforcement."""
    p = Path(pack_path)
    p_str = str(p).lower().replace("\\", "/")

    if not allow_test:
        if "test" in p_str or "sealed" in p_str:
            raise PermissionError(
                f"ACCESS DENIED: Training and screening workers are strictly prohibited "
                f"from accessing test data ({p})."
            )

    if not p.exists():
        raise FileNotFoundError(f"Data pack does not exist: {p}")

    return HPackDataset(p)


def prepare_immutable_packs(
    target_dir: str | Path = ROOT_DIR / "data" / "external" / "h",
) -> dict[str, Path]:
    """Preflight helper to create immutable train, val, and sealed-test packs."""
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    cache_path = ROOT_DIR / "data" / "frh01_cache.pkl"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Pre-existing cache data/frh01_cache.pkl missing! Cannot proceed."
        )

    # Reuse shared loader and dataset in preflight only
    from src.train import load_records
    from src.data.dataset import NDVISequenceDataset

    train_recs = load_records("train")
    val_recs = load_records("val")
    test_recs = load_records("test")

    # 1. Assert split sizes
    assert len(train_recs) == 1857, f"Expected 1857 train seasons, got {len(train_recs)}"
    assert len(val_recs) == 399, f"Expected 399 val seasons, got {len(val_recs)}"
    assert len(test_recs) == 399, f"Expected 399 test seasons, got {len(test_recs)}"

    # 2. Assert disjoint identifiers
    train_ids = set(r.season_id for r in train_recs)
    val_ids = set(r.season_id for r in val_recs)
    test_ids = set(r.season_id for r in test_recs)

    assert train_ids.isdisjoint(val_ids), "Train and Val splits share season identifiers!"
    assert train_ids.isdisjoint(test_ids), "Train and Test splits share season identifiers!"
    assert val_ids.isdisjoint(test_ids), "Val and Test splits share season identifiers!"

    # Also assert parcel IDs are disjoint (parcel_id is season_id without suffix)
    train_parcels = set(sid.rsplit("_", 1)[0] for sid in train_ids)
    val_parcels = set(sid.rsplit("_", 1)[0] for sid in val_ids)
    test_parcels = set(sid.rsplit("_", 1)[0] for sid in test_ids)
    assert train_parcels.isdisjoint(val_parcels), "Train and Val share parcel identifiers!"
    assert train_parcels.isdisjoint(test_parcels), "Train and Test share parcel identifiers!"
    assert val_parcels.isdisjoint(test_parcels), "Val and Test share parcel identifiers!"

    pack_paths = {}
    splits = [
        ("train", train_recs, target_path / "ext_H_train.npz"),
        ("val", val_recs, target_path / "ext_H_val.npz"),
        ("test", test_recs, target_path / "ext_H_test_sealed.npz"),
    ]

    for split_name, recs, out_file in splits:
        ds = NDVISequenceDataset(recs, max_len=73)
        assert ds.n_channels == 3, f"Expected 3 channels, got {ds.n_channels}"

        all_x, all_y, all_mask, all_doy, all_ndvi, all_ids = [], [], [], [], [], []
        for i in range(len(ds)):
            item = ds[i]
            x_arr = item["x"].numpy()
            y_arr = item["y"].numpy()
            m_arr = item["mask"].numpy()
            d_arr = item["doy"].numpy()
            n_arr = item["ndvi"].numpy()

            # Assert 73 steps
            assert x_arr.shape == (73, 3), f"Shape error: {x_arr.shape}"
            assert y_arr.shape == (73,)
            assert m_arr.shape == (73,)

            # Assert finite inputs
            assert np.isfinite(x_arr).all(), f"Non-finite input detected in {split_name}!"
            assert np.isfinite(d_arr).all()
            assert np.isfinite(n_arr).all()

            all_x.append(x_arr)
            all_y.append(y_arr)
            all_mask.append(m_arr)
            all_doy.append(d_arr)
            all_ndvi.append(n_arr)
            all_ids.append(recs[i].season_id)

        x_pack = np.stack(all_x).astype(np.float32)
        y_pack = np.stack(all_y).astype(np.int64)
        m_pack = np.stack(all_mask).astype(bool)
        d_pack = np.stack(all_doy).astype(np.int64)
        n_pack = np.stack(all_ndvi).astype(np.float32)
        s_pack = np.array(all_ids, dtype="U50")

        np.savez_compressed(
            out_file,
            x=x_pack,
            y=y_pack,
            mask=m_pack,
            doy=d_pack,
            ndvi=n_pack,
            season_ids=s_pack,
        )
        pack_paths[split_name] = out_file
        print(f"Prepared immutable pack {out_file} ({len(x_pack)} seasons, shape {x_pack.shape})")

    return pack_paths
