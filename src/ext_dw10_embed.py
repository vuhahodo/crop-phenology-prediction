"""src/ext_dw10_embed.py - Frozen-encoder sequence embedding tables for checkpoints 2..10 (DW10).

Implements embedding extraction according to prereg_DW10 (v1) sections 1 and 3:
- Pretrained RS1-NP checkpoints: results/models/ext_RS1_NP_followup_241002.pt .. 241010.pt (k = 2..10)
- Input sequence: 73-step smoothed NDVI from data/external/s2/dw2_model_input.csv
- Channels: 4 NP channels [u, D-u, D+u, d] via src/ext_rs1_features.py
- Architecture: input_proj -> positional encoding -> encoder layers -> mean pooling over 73 steps
- Key mapping asserted: only classifier.* missing, no unexpected keys.
- Output: results/tables/ext_DW10_embeddings.csv (station_id, year, ckpt, z0..z63)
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

SEQ_INPUT_PATH = DATA_DIR / "dw2_model_input.csv"
COHORT_PATH = TABLES_DIR / "ext_DW2_cohort.csv"
OUT_PATH = TABLES_DIR / "ext_DW10_embeddings.csv"

CHECKPOINTS = {k: MODELS_DIR / f"ext_RS1_NP_followup_{241000 + k}.pt" for k in range(2, 11)}


def compute_file_sha256(path: pathlib.Path) -> str:
    """Computes sha256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_input_hashes() -> Dict[str, str]:
    """Returns sha256 hashes of all checkpoints, sequence input, and preprocessing code."""
    hashes = {}
    for k in range(2, 11):
        hashes[f"checkpoint_{k}_sha256"] = compute_file_sha256(CHECKPOINTS[k])
    hashes["sequence_input_sha256"] = compute_file_sha256(SEQ_INPUT_PATH)
    hashes["preprocessing_code_sha256"] = compute_file_sha256(ROOT / "src" / "ext_rs1_features.py")
    return hashes


def _np_input(xs: np.ndarray) -> torch.Tensor:
    """Builds the 4 NP channels [u, D-u, D+u, d] for a batch of 73-step NDVI series."""
    x = torch.tensor(np.asarray(xs, dtype=np.float32))
    f = compute_rs1_features_batch(x, torch.ones_like(x, dtype=torch.bool))
    return torch.stack([f["u"], f["D-u"], f["D+u"], f["d"]], dim=-1)  # (B, 73, 4)


def load_frozen_encoder(ckpt_path: pathlib.Path) -> Tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    """Loads frozen RS1 encoder modules (input_proj, pos_enc, encoder) from a checkpoint.
    
    Implements prereg_DW10 section 1:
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
    sd = torch.load(ckpt_path, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
    missing, unexpected = base.load_state_dict(sd, strict=False)
    assert all(k.startswith("classifier.") for k in missing), f"Unexpected missing keys: {missing}"
    assert not unexpected, f"Unexpected keys in checkpoint {ckpt_path}: {unexpected}"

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


def extract_cohort_embeddings_for_ckpt(k: int) -> pd.DataFrame:
    """Extracts 64-d embeddings for all 426 cohort rows for checkpoint k."""
    ckpt_path = MODELS_DIR / f"ext_RS1_NP_followup_{241000 + k}.pt"
    cohort = pd.read_csv(COHORT_PATH)
    seq_df = pd.read_csv(SEQ_INPUT_PATH)

    cols = [f"ndvi_{i}" for i in range(73)]
    seq_dict = {
        (int(r.station), int(r.year)): np.array([getattr(r, c) for c in cols], dtype=np.float32)
        for r in seq_df.itertuples()
    }

    input_proj, pos_enc, encoder = load_frozen_encoder(ckpt_path)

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
    assert not np.isnan(emb_all).any(), f"NaN found in embeddings for ckpt {k}!"

    z_cols = [f"z{i}" for i in range(64)]
    df_k = pd.DataFrame(emb_all, columns=z_cols)
    df_k.insert(0, "station_id", [s for s, _ in meta_rows])
    df_k.insert(1, "year", [y for _, y in meta_rows])
    df_k.insert(2, "ckpt", k)
    return df_k


def build_dw10_embeddings() -> pd.DataFrame:
    """Builds the label-blind ext_DW10_embeddings.csv for all 9 checkpoints (k = 2..10)."""
    hashes = get_input_hashes()
    print("Frozen input hashes (recorded BEFORE extraction):")
    for k_name, v_hash in hashes.items():
        print(f"  {k_name}: {v_hash}")

    dfs = []
    for k in range(2, 11):
        print(f"Extracting embeddings for checkpoint k={k}...")
        df_k = extract_cohort_embeddings_for_ckpt(k)
        dfs.append(df_k)

    df_out = pd.concat(dfs, ignore_index=True)
    assert len(df_out) == 9 * 426, f"Expected {9 * 426} rows, got {len(df_out)}"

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
    df_dw10 = build_dw10_embeddings()
    z_cols = [f"z{i}" for i in range(64)]
    print("\nEmbeddings summary across all 9 checkpoints:")
    print(df_dw10.groupby("ckpt")[z_cols[:3]].mean())
