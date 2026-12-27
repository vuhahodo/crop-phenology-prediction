"""tests/ext_test_dw10.py - Tests for DW10 multi-checkpoint frozen embeddings.

Test suite verifying requirements in T-DW10.md and prereg_DW10 sections 1 and 3:
1. For each checkpoint (k = 2..10), encoder output on one batch equals the checkpoint's own encoder output to 1e-6.
2. For k = 1 (DW9 checkpoint, run as an extra control), function reproduces ext_DW9_embeddings.csv to 1e-6.
3. Repeat run is bit-identical.
4. Embeddings of different checkpoints differ.
5. Exactly 9 * 426 = 3,834 rows, no NaN.
6. No label columns in results/tables/ext_DW10_embeddings.csv.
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
from src.ext_dw10_embed import (
    load_frozen_encoder,
    extract_embeddings_for_sequences,
    extract_cohort_embeddings_for_ckpt,
    _np_input,
    CHECKPOINTS,
    SEQ_INPUT_PATH,
    TABLES_DIR,
    MODELS_DIR,
)


@pytest.fixture(scope="module")
def sample_sequences():
    seq_df = pd.read_csv(SEQ_INPUT_PATH)
    cols = [f"ndvi_{i}" for i in range(73)]
    return np.array([[getattr(r, c) for c in cols] for r in seq_df.head(5).itertuples()], dtype=np.float32)


def test_encoder_output_equals_checkpoint_to_1e6(sample_sequences):
    for k in range(2, 11):
        ckpt_path = CHECKPOINTS[k]
        base_ref = NDVITransformer(
            in_channels=4, num_classes=4, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1
        )
        sd = torch.load(ckpt_path, map_location="cpu")
        sd = {name: v for name, v in sd.items() if not name.startswith("classifier.")}
        base_ref.load_state_dict(sd, strict=False)
        base_ref.eval()

        input_proj, pos_enc, encoder = load_frozen_encoder(ckpt_path)

        with torch.no_grad():
            x_np = _np_input(sample_sequences)
            ref_proj = base_ref.input_proj(x_np)
            ref_pos = base_ref.pos_enc(ref_proj)
            ref_h = base_ref.encoder(ref_pos)
            ref_emb = ref_h.mean(dim=1).cpu().numpy()

            test_emb = extract_embeddings_for_sequences(sample_sequences, input_proj, pos_enc, encoder)

        max_diff = np.max(np.abs(ref_emb - test_emb))
        assert max_diff < 1e-6, f"Checkpoint {k} max diff {max_diff} exceeded 1e-6"


def test_control_k1_reproduces_dw9_embeddings_to_1e6():
    # Extra control test: running k=1 reproduces ext_DW9_embeddings.csv
    df_k1 = extract_cohort_embeddings_for_ckpt(1)
    df_dw9 = pd.read_csv(TABLES_DIR / "ext_DW9_embeddings.csv")

    assert len(df_k1) == len(df_dw9) == 426
    z_cols = [f"z{i}" for i in range(64)]

    max_diff = np.max(np.abs(df_k1[z_cols].values - df_dw9[z_cols].values))
    assert max_diff < 1e-6, f"Control k=1 vs DW9 max diff {max_diff} exceeded 1e-6"


def test_repeat_run_bit_identical(sample_sequences):
    ckpt_path = CHECKPOINTS[2]
    input_proj, pos_enc, encoder = load_frozen_encoder(ckpt_path)

    emb1 = extract_embeddings_for_sequences(sample_sequences, input_proj, pos_enc, encoder)
    emb2 = extract_embeddings_for_sequences(sample_sequences, input_proj, pos_enc, encoder)

    assert np.array_equal(emb1, emb2), "Repeat runs are not bit-identical!"


def test_embeddings_differ_across_checkpoints(sample_sequences):
    embs = {}
    for k in range(2, 6):
        ckpt_path = CHECKPOINTS[k]
        input_proj, pos_enc, encoder = load_frozen_encoder(ckpt_path)
        embs[k] = extract_embeddings_for_sequences(sample_sequences, input_proj, pos_enc, encoder)

    # Pairwise comparison
    for k1 in range(2, 5):
        for k2 in range(k1 + 1, 6):
            diff = np.max(np.abs(embs[k1] - embs[k2]))
            assert diff > 0.1, f"Checkpoints {k1} and {k2} produced nearly identical embeddings: max diff {diff}"


def test_output_table_structure_and_no_nan():
    out_path = TABLES_DIR / "ext_DW10_embeddings.csv"
    assert out_path.exists(), f"File {out_path} does not exist"
    df = pd.read_csv(out_path)

    # Exactly 9 * 426 = 3,834 rows
    assert len(df) == 9 * 426, f"Expected {9 * 426} rows, got {len(df)}"

    # Exactly station_id, year, ckpt, z0..z63 (67 columns)
    expected_cols = ["station_id", "year", "ckpt"] + [f"z{i}" for i in range(64)]
    assert list(df.columns) == expected_cols, "Column names mismatch"

    # All ckpts 2..10 present with 426 rows each
    ckpt_counts = df["ckpt"].value_counts().to_dict()
    assert set(ckpt_counts.keys()) == set(range(2, 11))
    for k, cnt in ckpt_counts.items():
        assert cnt == 426, f"Checkpoint {k} has count {cnt} != 426"

    # No NaN in any column
    total_nans = int(df.isna().sum().sum())
    assert total_nans == 0, f"Found {total_nans} NaNs in ext_DW10_embeddings.csv"


def test_no_label_columns():
    out_path = TABLES_DIR / "ext_DW10_embeddings.csv"
    df = pd.read_csv(out_path)

    forbidden = [
        "heading", "heading_doy", "yellow_ripeness", "yellow_ripeness_doy",
        "harvest", "harvest_doy", "stem_elongation", "stem_elongation_doy",
        "date_heading", "date_yellow_ripeness", "date_harvest",
        "quality_level_heading", "quality_byte_heading"
    ]
    for col in forbidden:
        assert col not in df.columns, f"Forbidden label column {col} in ext_DW10_embeddings.csv!"
