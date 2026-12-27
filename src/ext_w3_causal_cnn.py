"""src/ext_w3_causal_cnn.py — Truly causal 1D-CNN for Setting A (Job W3).

Architecture:
- CausalNDVICNN1D: Fully-convolutional sequence-to-sequence 1D-CNN with strictly causal
  left-padding only. Unlike src/models/cnn1d.py which uses symmetric 'same' padding
  (padding = (k-1)*d // 2), CausalConvBlock pads (k-1)*d timesteps on the LEFT and 0
  on the right before nn.Conv1d(..., padding=0).
- Timestep t output depends ONLY on timesteps <= t.
- Receptive field at layer l: leftward only; future timesteps have zero influence.
- BatchNorm1d is retained to match the baseline configuration (evaluated in eval mode
  with frozen running statistics).

Training:
- AdamW (lr=1e-3, weight_decay=1e-5), batch size 32, max 150 epochs.
- Early stopping patience 15 on validation macro-F1.
- Evaluated on 399 test seasons under Protocol A (decode_milestones).
- Multi-seed execution: 10 seeds [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77].
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.dataset import NDVISequenceDataset
from src.evaluation.metrics import Timer, segmentation_metrics
from src.train import load_records

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
MODELS_DIR = ROOT_DIR / "results" / "models"
PREDS_DIR = ROOT_DIR / "results" / "preds"
TABLES_DIR = ROOT_DIR / "results" / "tables"


class CausalConvBlock(nn.Module):
    """Dilated truly-causal 1D convolution block.
    
    Pads (kernel_size - 1) * dilation on the LEFT and 0 on the right, ensuring
    strictly zero information leakage from future timesteps.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=0, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, C_in, T)
        padded = F.pad(x, (self.pad_left, 0))
        out = self.drop(self.act(self.bn(self.conv(padded))))
        return out + self.residual(x)


class CausalNDVICNN1D(nn.Module):
    """Fully causal sequence-to-sequence 1D CNN.
    
    Input:  x (batch, T, C)
    Output: logits (batch, T, num_classes)
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 4,
        channels: tuple[int, ...] = (64, 64, 80),
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.1,
    ):
        super().__init__()
        assert len(channels) == len(dilations)
        blocks = []
        prev = in_channels
        for ch, dil in zip(channels, dilations):
            blocks.append(
                CausalConvBlock(
                    prev, ch, kernel_size=5, dilation=dil, dropout=dropout
                )
            )
            prev = ch
        self.blocks = nn.ModuleList(blocks)
        self.classifier = nn.Conv1d(prev, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, T, C) -> transpose to (batch, C, T) for Conv1d
        h = x.transpose(1, 2)
        for block in self.blocks:
            h = block(h)
        logits = self.classifier(h)  # (batch, num_classes, T)
        return logits.transpose(1, 2)  # (batch, T, num_classes)


def _evaluate_val_macro_f1(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    all_true, all_pred, all_mask = [], [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["x"].to(device))
            all_true.append(batch["y"].numpy())
            all_pred.append(logits.argmax(dim=-1).cpu().numpy())
            all_mask.append(batch["mask"].numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    mask = np.concatenate(all_mask)
    return segmentation_metrics(y_true, y_pred, mask)["macro_f1"]


def train_causal_cnn_seed(
    seed: int,
    device: str = "cpu",
    max_epochs: int = 150,
    patience: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    channels: tuple[int, ...] = (64, 64, 80),
    dilations: tuple[int, ...] = (1, 2, 4),
    dropout: float = 0.1,
    force: bool = False,
) -> dict[str, Any]:
    """Train CausalNDVICNN1D for a single seed with early stopping."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)

    pred_path = PREDS_DIR / f"causal_cnn1d_{seed}.npz"
    model_path = MODELS_DIR / f"causal_cnn1d_{seed}.pt"

    if pred_path.exists() and model_path.exists() and not force:
        print(f"[Seed {seed}] Existing predictions and checkpoint found; skipping.", flush=True)
        return {"seed": seed, "status": "skipped", "path": str(pred_path)}

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_records = load_records("train")
    val_records = load_records("val")
    test_records = load_records("test")

    max_len = max(len(r.ndvi_smoothed) for r in train_records + val_records + test_records)
    train_ds = NDVISequenceDataset(train_records, max_len=max_len)
    val_ds = NDVISequenceDataset(val_records, max_len=max_len)
    test_ds = NDVISequenceDataset(test_records, max_len=max_len)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    in_channels = train_ds.n_channels
    model = CausalNDVICNN1D(
        in_channels=in_channels,
        channels=channels,
        dilations=dilations,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(ignore_index=NDVISequenceDataset.PAD_LABEL)

    best_val_f1 = -1.0
    best_state = None
    epochs_no_improve = 0
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(max_epochs):
        model.train()
        for batch in train_loader:
            x, y = batch["x"].to(device), batch["y"].to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            optimizer.step()

        val_f1 = _evaluate_val_macro_f1(model, val_loader, device)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            best_epoch = epoch
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    train_elapsed = time.perf_counter() - t0
    print(
        f"[Seed {seed}] Done training: best val_f1={best_val_f1:.4f} at epoch {best_epoch} "
        f"({train_elapsed:.1f}s)",
        flush=True,
    )

    # Save best checkpoint
    model.load_state_dict(best_state)
    torch.save(best_state, model_path)

    # Test set inference
    model.eval()
    all_true, all_pred, all_doy, all_ndvi, all_mask, all_season_ids = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    with torch.no_grad():
        for batch in test_loader:
            logits = model(batch["x"].to(device))
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_true.append(batch["y"].numpy())
            all_pred.append(preds)
            all_doy.append(batch["doy"].numpy())
            all_ndvi.append(batch["ndvi"].numpy())
            all_mask.append(batch["mask"].numpy())
            all_season_ids.extend(batch["season_id"])

    np.savez(
        pred_path,
        y_true=np.concatenate(all_true),
        y_pred=np.concatenate(all_pred),
        doy=np.concatenate(all_doy),
        ndvi=np.concatenate(all_ndvi),
        mask=np.concatenate(all_mask),
        season_ids=np.array(all_season_ids),
    )
    print(f"[Seed {seed}] Saved predictions to {pred_path}", flush=True)

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "train_seconds": train_elapsed,
        "status": "completed",
    }


def run_seeds(seeds: list[int], num_threads: int = 4):
    """Run seeds sequentially in this worker process."""
    torch.set_num_threads(num_threads)
    print(f"Worker process started for seeds {seeds} (torch threads: {num_threads})", flush=True)
    for s in seeds:
        train_causal_cnn_seed(seed=s, device="cpu")
    print(f"Worker finished seeds {seeds}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train causal 1D-CNN")
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    run_seeds(args.seeds, num_threads=args.threads)
