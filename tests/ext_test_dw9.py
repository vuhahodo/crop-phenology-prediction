"""tests/ext_test_dw9.py - Tests for frozen RS1 encoder embeddings (DW9).

Test suite verifying requirements in T-DW9.md and prereg_DW9 sections 1 and 3:
1. Encoder output equals RS1 checkpoint's encoder output on one batch to 1e-6.
2. Repeat run is bit-identical.
3. Embedding of a row unchanged to 1e-6 when other rows are in the batch and bit-identical for fixed batch.
4. No label columns in results/tables/ext_DW9_embeddings.csv.
5. 426 rows and no NaN.
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.transformer import NDVITransformer
from src.ext_dw9_embed import (
    load_frozen_encoder,
    extract_embeddings_for_sequences,
    _np_input,
    CKPT_PATH,
    SEQ_INPUT_PATH,
    TABLES_DIR,
)


@pytest.fixture(scope="module")
def sample_sequences():
    seq_df = pd.read_csv(SEQ_INPUT_PATH)
    cols = [f"ndvi_{i}" for i in range(73)]
    return np.array([[getattr(r, c) for c in cols] for r in seq_df.head(10).itertuples()], dtype=np.float32)


def test_encoder_output_equals_rs1_checkpoint_to_1e6(sample_sequences):
    # Reference model loaded directly from checkpoint
    base_ref = NDVITransformer(
        in_channels=4, num_classes=4, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1
    )
    sd = torch.load(CKPT_PATH, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
    base_ref.load_state_dict(sd, strict=False)
    base_ref.eval()

    # Extracted encoder modules
    input_proj, pos_enc, encoder = load_frozen_encoder()

    with torch.no_grad():
        x_np = _np_input(sample_sequences)

        # Reference forward pass
        ref_proj = base_ref.input_proj(x_np)
        ref_pos = base_ref.pos_enc(ref_proj)
        ref_h = base_ref.encoder(ref_pos)
        ref_emb = ref_h.mean(dim=1).cpu().numpy()

        # Extracted modules forward pass
        test_emb = extract_embeddings_for_sequences(sample_sequences, input_proj, pos_enc, encoder)

    max_diff = np.max(np.abs(ref_emb - test_emb))
    assert max_diff < 1e-6, f"Max diff {max_diff} exceeded 1e-6"


def test_repeat_run_bit_identical(sample_sequences):
    input_proj, pos_enc, encoder = load_frozen_encoder()

    emb1 = extract_embeddings_for_sequences(sample_sequences, input_proj, pos_enc, encoder)
    emb2 = extract_embeddings_for_sequences(sample_sequences, input_proj, pos_enc, encoder)

    assert np.array_equal(emb1, emb2), "Repeat runs are not bit-identical!"


def test_embedding_independent_of_batch_composition(sample_sequences):
    input_proj, pos_enc, encoder = load_frozen_encoder()

    # Single-item batch
    emb_single = extract_embeddings_for_sequences(sample_sequences[:1], input_proj, pos_enc, encoder)

    # Multi-item batch (row 0 + other 9 rows)
    emb_multi = extract_embeddings_for_sequences(sample_sequences, input_proj, pos_enc, encoder)

    # Within 1e-6 due to potential floating point reduction order across batch
    diff = np.max(np.abs(emb_single[0] - emb_multi[0]))
    assert diff < 1e-6, f"Batch-dependent difference {diff} exceeded 1e-6"

    # Fixed batch repeat run is bit-identical
    emb_multi2 = extract_embeddings_for_sequences(sample_sequences, input_proj, pos_enc, encoder)
    assert np.array_equal(emb_multi, emb_multi2), "Fixed batch repeat run is not bit-identical!"


def test_no_label_columns():
    out_path = TABLES_DIR / "ext_DW9_embeddings.csv"
    assert out_path.exists(), f"File {out_path} does not exist"
    df = pd.read_csv(out_path)

    forbidden = [
        "heading", "heading_doy", "yellow_ripeness", "yellow_ripeness_doy",
        "harvest", "harvest_doy", "stem_elongation", "stem_elongation_doy",
        "date_heading", "date_yellow_ripeness", "date_harvest",
        "quality_level_heading", "quality_byte_heading"
    ]
    for col in forbidden:
        assert col not in df.columns, f"Forbidden label column {col} in ext_DW9_embeddings.csv!"


def test_embeddings_shape_and_no_nan():
    out_path = TABLES_DIR / "ext_DW9_embeddings.csv"
    df = pd.read_csv(out_path)

    # Exactly 426 cohort rows
    assert len(df) == 426, f"Expected 426 rows, got {len(df)}"

    # Exactly station_id, year, z0..z63 (66 columns)
    expected_cols = ["station_id", "year"] + [f"z{i}" for i in range(64)]
    assert list(df.columns) == expected_cols, "Column names mismatch"

    # No NaN in any column
    total_nans = int(df.isna().sum().sum())
    assert total_nans == 0, f"Found {total_nans} NaNs in ext_DW9_embeddings.csv"
