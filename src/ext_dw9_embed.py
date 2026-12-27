"""src/ext_dw9_embed.py - Frozen-encoder sequence embedding table builder (DW9).

Implements embedding extraction according to prereg_DW9 (v1) sections 1 and 3:
- Pretrained RS1-NP checkpoint: results/models/ext_RS1_NP_followup_241001.pt
- Input sequence: 73-step smoothed NDVI from data/external/s2/dw2_model_input.csv
- Channels: 4 NP channels [u, D-u, D+u, d] via src/ext_rs1_features.py
- Architecture: input_proj -> positional encoding -> encoder layers -> mean pooling over 73 steps
- Output: results/tables/ext_DW9_embeddings.csv (station_id, year, z0..z63)
- Label-blind: NO target columns.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.transformer import NDVITransformer
from src.ext_rs1_features import compute_rs1_features_batch

TABLES_DIR = ROOT / "results" / "tables"
MODELS_DIR = ROOT / "results" / "models"
DATA_DIR = ROOT / "data" / "external" / "s2"

CKPT_PATH = MODELS_DIR / "ext_RS1_NP_followup_241001.pt"
SEQ_INPUT_PATH = DATA_DIR / "dw2_model_input.csv"
COHORT_PATH = TABLES_DIR / "ext_DW2_cohort.csv"
OUT_PATH = TABLES_DIR / "ext_DW9_embeddings.csv"


def compute_file_sha256(path: pathlib.Path) -> str:
    """Computes sha256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_input_hashes() -> Dict[str, str]:
    """Returns sha256 hashes of the frozen inputs for T-DW9 reporting."""
    return {
        "checkpoint_sha256": compute_file_sha256(CKPT_PATH),
        "sequence_input_sha256": compute_file_sha256(SEQ_INPUT_PATH),
        "preprocessing_code_sha256": compute_file_sha256(ROOT / "src" / "ext_rs1_features.py"),
    }


def _np_input(xs: np.ndarray) -> torch.Tensor:
    """Builds the 4 NP channels [u, D-u, D+u, d] for a batch of 73-step NDVI series."""
    x = torch.tensor(np.asarray(xs, dtype=np.float32))
    f = compute_rs1_features_batch(x, torch.ones_like(x, dtype=torch.bool))
    return torch.stack([f["u"], f["D-u"], f["D+u"], f["d"]], dim=-1)  # (B, 73, 4)


def load_frozen_encoder() -> Tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    """Loads the frozen RS1 encoder modules (input_proj, pos_enc, encoder).
    
    Implements prereg_DW9 section 1:
    - Base NDVITransformer(in_channels=4, num_classes=4, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1)
    - Loads checkpoint state dict, filtering out classifier weights.
    - Asserts no unexpected keys and only classifier weights missing.
    - Sets modules to evaluation mode.
    """
    base = NDVITransformer(
        in_channels=4,
        num_classes=4,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1,
    )
    sd = torch.load(CKPT_PATH, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
    missing, unexpected = base.load_state_dict(sd, strict=False)
    assert all(k.startswith("classifier.") for k in missing), f"Unexpected missing keys: {missing}"
    assert not unexpected, f"Unexpected keys in checkpoint: {unexpected}"

    input_proj = base.input_proj
    pos_enc = base.pos_enc
    encoder = base.encoder

    input_proj.eval()
    pos_enc.eval()
    encoder.eval()

    return input_proj, pos_enc, encoder


def extract_embeddings_for_sequences(
    x_batch: np.ndarray,
    input_proj: torch.nn.Module,
    pos_enc: torch.nn.Module,
    encoder: torch.nn.Module,
) -> np.ndarray:
    """Extracts 64-dimensional mean-pooled embeddings for a batch of sequences.
    
    Forward path: input_proj -> pos_enc -> encoder -> mean over 73 steps.
    """
    with torch.no_grad():
        x_np = _np_input(x_batch)
        proj = input_proj(x_np)
        pos = pos_enc(proj)
        h = encoder(pos)
        emb = h.mean(dim=1)  # (B, 64)
    return emb.cpu().numpy()


def build_dw9_embeddings() -> pd.DataFrame:
    """Builds the label-blind ext_DW9_embeddings.csv for all 426 cohort station-years."""
    hashes = get_input_hashes()
    print("Frozen input hashes:")
    for k, v in hashes.items():
        print(f"  {k}: {v}")

    cohort = pd.read_csv(COHORT_PATH)
    seq_df = pd.read_csv(SEQ_INPUT_PATH)

    # Map sequences: key is (station, year)
    cols = [f"ndvi_{i}" for i in range(73)]
    seq_dict = {
        (int(r.station), int(r.year)): np.array([getattr(r, c) for c in cols], dtype=np.float32)
        for r in seq_df.itertuples()
    }

    input_proj, pos_enc, encoder = load_frozen_encoder()

    # Build ordered array of 426 sequences matching cohort order
    seq_list = []
    meta_rows = []
    for r in cohort.itertuples():
        sid = int(r.station_id)
        yr = int(r.year)
        key = (sid, yr)
        assert key in seq_dict, f"Missing sequence for station {sid}, year {yr}"
        seq_list.append(seq_dict[key])
        meta_rows.append((sid, yr))

    X_all = np.stack(seq_list, axis=0)  # (426, 73)
    emb_all = extract_embeddings_for_sequences(X_all, input_proj, pos_enc, encoder)  # (426, 64)

    assert not np.isnan(emb_all).any(), "NaN found in computed embeddings!"

    # Create DataFrame with columns station_id, year, z0..z63
    z_cols = [f"z{i}" for i in range(64)]
    df_out = pd.DataFrame(emb_all, columns=z_cols)
    df_out.insert(0, "station_id", [s for s, _ in meta_rows])
    df_out.insert(1, "year", [y for _, y in meta_rows])

    # Enforce label-blindness
    forbidden = [
        "heading", "heading_doy", "yellow_ripeness", "yellow_ripeness_doy",
        "harvest", "harvest_doy", "stem_elongation", "stem_elongation_doy",
        "date_heading", "date_yellow_ripeness", "date_harvest",
        "quality_level_heading", "quality_byte_heading"
    ]
    for c in forbidden:
        assert c not in df_out.columns, f"Forbidden label column {c} found in output!"

    df_out.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df_out)} embeddings to {OUT_PATH}")
    return df_out


if __name__ == "__main__":
    df_emb = build_dw9_embeddings()
    z_cols = [f"z{i}" for i in range(64)]
    print("\nEmbeddings summary (first 5 dims):")
    print(df_emb[z_cols[:5]].describe().T[["count", "mean", "std", "min", "50%", "max"]])
