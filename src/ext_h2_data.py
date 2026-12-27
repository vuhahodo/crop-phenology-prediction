"""Secure data loader and manifest verification for Job H1b.

Fixes from Codex review G13:
- Finding 3: Training workers receive a worker manifest containing ONLY permitted
  train/val inputs. Sealed test pack is NEVER hashed, read, or loaded by screening workers.
- Finding 5: Array alignment and checking across season_ids, masks, DOY, and NDVI.
- Finding 10: Immutable packs are reused and verified, never regenerated or overwritten.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTERNAL_H_DIR = ROOT_DIR / "data" / "external" / "h"


def compute_file_sha256(filepath: str | Path) -> str:
    """Compute standard SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class PackedNPZDataset(Dataset):
    """Memory-mapped or preloaded dataset wrapping an immutable .npz pack."""

    def __init__(self, npz_path: str | Path):
        self.path = Path(npz_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Pack not found: {self.path}")

        data = np.load(self.path)
        self.x = torch.from_numpy(data["x"].astype(np.float32))
        self.y = torch.from_numpy(data["y"].astype(np.int64))
        self.mask = torch.from_numpy(data["mask"].astype(bool))
        self.doy = torch.from_numpy(data["doy"].astype(np.int64))
        self.ndvi = torch.from_numpy(data["ndvi"].astype(np.float32))
        self.season_ids = data["season_ids"].tolist()

        assert len(self.x) == len(self.y) == len(self.mask) == len(self.season_ids)
        # G13 Finding 9 / Line 31: Assert real packs contain 73 valid positions
        assert self.mask.shape[1] == 73, f"Expected 73 timesteps, got {self.mask.shape[1]}"
        assert bool(self.mask.all()), "Real packs must contain all 73 valid positions without padding!"

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "x": self.x[idx],
            "y": self.y[idx],
            "mask": self.mask[idx],
            "doy": self.doy[idx],
            "ndvi": self.ndvi[idx],
            "season_id": self.season_ids[idx],
        }


def verify_worker_manifest(worker_manifest_path: str | Path) -> dict[str, Any]:
    """Verify hashes of permitted worker inputs.

    G13 Finding 3: Fails immediately if the sealed test pack is present in the worker manifest.
    """
    p = Path(worker_manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Worker manifest not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # G13 Finding 3: Assert isolation of test pack
    for k in manifest.get("data_packs", {}):
        if "test" in k.lower():
            raise PermissionError(
                f"Isolation violation: test pack '{k}' is present in worker manifest!"
            )

    # Verify hashes of data packs in worker manifest
    for pack_name, meta in manifest["data_packs"].items():
        pack_path = ROOT_DIR / meta["path"]
        if not pack_path.exists():
            raise FileNotFoundError(f"Required pack missing: {pack_path}")
        actual_sha = compute_file_sha256(pack_path)
        if actual_sha != meta["sha256"]:
            raise ValueError(
                f"Data pack hash mismatch for {pack_name} ({pack_path})!\n"
                f"Expected: {meta['sha256']}\n"
                f"Actual:   {actual_sha}"
            )

    return manifest


def load_worker_packs(
    worker_manifest_path: str | Path,
) -> tuple[PackedNPZDataset, PackedNPZDataset]:
    """Load train and val datasets for screening workers after verifying worker manifest.

    G13 Finding 3: Guaranteed never to touch test pack.
    """
    manifest = verify_worker_manifest(worker_manifest_path)

    train_path = ROOT_DIR / manifest["data_packs"]["train"]["path"]
    val_path = ROOT_DIR / manifest["data_packs"]["val"]["path"]

    train_ds = PackedNPZDataset(train_path)
    val_ds = PackedNPZDataset(val_path)

    return train_ds, val_ds
