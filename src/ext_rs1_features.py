"""ext_rs1_features.py - Input representations and model builder for prereg_RS1.

Implements:
1. Per-season reference and batch-vectorized feature extraction for:
   - u: seasonal min-max normalized NDVI over valid timesteps
   - D-u: backward difference of u (endpoint diff 0)
   - D+u: forward difference of u (endpoint diff 0)
   - d: peak-relative position (t - p) / 72 where p is first global NDVI maximum
2. Arms C, A, N, NP:
   - C: [x, sin DOY, cos DOY], no augmentation (67,460 params)
   - A: [x', sin DOY, cos DOY], AU1 augmentation during training (67,460 params)
   - N: [u, sin DOY, cos DOY], no augmentation (67,460 params)
   - NP: [u, D-u, D+u, d], no DOY channels, no augmentation (67,524 params)
3. Shared backbone initialization under run seed, with differing input projections
   for NP created inside an RNG fork.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn

from src.models.transformer import NDVITransformer


def compute_rs1_features_season(
    x_season: np.ndarray,
    mask_season: np.ndarray
) -> dict[str, np.ndarray]:
    """Per-season reference implementation for RS1 features.

    Parameters
    ----------
    x_season : np.ndarray
        1D smoothed NDVI array of shape (T,).
    mask_season : np.ndarray
        1D boolean mask of shape (T,) indicating valid timesteps.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with keys 'u', 'D-u', 'D+u', 'd', each of shape (T,) and dtype float32.
        Padded positions (mask == False) are zeroed.
    """
    x = np.asarray(x_season, dtype=np.float32)
    m = np.asarray(mask_season, dtype=bool)
    T = len(x)

    u = np.zeros(T, dtype=np.float32)
    d_minus = np.zeros(T, dtype=np.float32)
    d_plus = np.zeros(T, dtype=np.float32)
    d = np.zeros(T, dtype=np.float32)

    valid_idx = np.where(m)[0]
    if len(valid_idx) == 0:
        return {"u": u, "D-u": d_minus, "D+u": d_plus, "d": d}

    xv = x[valid_idx]
    min_x = float(np.min(xv))
    max_x = float(np.max(xv))
    denom = max(max_x - min_x, 1e-6)

    # u_t = (x_t - min x)/max(max x - min x, 1e-6)
    # Flat sequences give u = 0.0
    u[valid_idx] = (xv - min_x) / denom

    # Differences over valid positions with endpoint differences 0
    uv = u[valid_idx]
    if len(valid_idx) > 1:
        # D-u_t = u_t - u_{t-1} for t > t_0, D-u_{t_0} = 0
        d_minus[valid_idx[1:]] = uv[1:] - uv[:-1]
        # D+u_t = u_{t+1} - u_t for t < t_{end}, D+u_{t_{end}} = 0
        d_plus[valid_idx[:-1]] = uv[1:] - uv[:-1]

    # Peak-relative position: p is first global maximum of x (ties broken to first)
    peak_in_valid = int(np.argmax(xv))
    p = int(valid_idx[peak_in_valid])
    # d_t = (t - p) / 72.0
    d[valid_idx] = (valid_idx - p) / 72.0

    return {"u": u, "D-u": d_minus, "D+u": d_plus, "d": d}


def compute_rs1_features_batch(
    x_batch: torch.Tensor,
    mask_batch: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Vectorized PyTorch batch implementation for RS1 features.

    Parameters
    ----------
    x_batch : torch.Tensor
        Tensor of shape (B, T) representing smoothed NDVI.
    mask_batch : torch.Tensor
        Boolean tensor of shape (B, T) where True indicates valid timesteps.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with keys 'u', 'D-u', 'D+u', 'd', each of shape (B, T).
        Padded positions are 0.0.
    """
    device = x_batch.device
    dtype = x_batch.dtype
    B, T = x_batch.shape

    # Masked min/max calculation
    masked_for_min = torch.where(mask_batch, x_batch, torch.full_like(x_batch, float("inf")))
    masked_for_max = torch.where(mask_batch, x_batch, torch.full_like(x_batch, float("-inf")))

    min_x = masked_for_min.amin(dim=1, keepdim=True)
    max_x = masked_for_max.amax(dim=1, keepdim=True)

    # In case a row has no valid positions
    has_valid = mask_batch.any(dim=1, keepdim=True)
    min_x = torch.where(has_valid, min_x, torch.zeros_like(min_x))
    max_x = torch.where(has_valid, max_x, torch.zeros_like(max_x))

    denom = torch.clamp(max_x - min_x, min=1e-6)
    u = torch.where(mask_batch, (x_batch - min_x) / denom, torch.zeros_like(x_batch))

    # Differences over valid pairs
    diff = u[:, 1:] - u[:, :-1]
    valid_pairs = mask_batch[:, 1:] & mask_batch[:, :-1]

    d_minus = torch.zeros_like(u)
    d_minus[:, 1:] = torch.where(valid_pairs, diff, torch.zeros_like(diff))
    d_minus = torch.where(mask_batch, d_minus, torch.zeros_like(d_minus))

    d_plus = torch.zeros_like(u)
    d_plus[:, :-1] = torch.where(valid_pairs, diff, torch.zeros_like(diff))
    d_plus = torch.where(mask_batch, d_plus, torch.zeros_like(d_plus))

    # First global maximum index (ties: argmax picks first occurrence)
    p = masked_for_max.argmax(dim=1, keepdim=True)
    t_grid = torch.arange(T, device=device, dtype=dtype).unsqueeze(0)
    d = torch.where(mask_batch, (t_grid - p.to(dtype)) / 72.0, torch.zeros_like(x_batch))

    return {"u": u, "D-u": d_minus, "D+u": d_plus, "d": d}


def build_rs1_model(arm: str, seed: int) -> NDVITransformer:
    """Instantiate Standard Transformer backbone for arm under seed.

    Ensures shared backbone initialization:
    - Common backbone (encoder, classifier) initialized under run seed.
    - Differing input projections (Arm NP 4th channel) initialized inside an RNG fork.

    Arms:
    - 'C', 'A', 'N': in_channels=3 -> 67,460 parameters
    - 'NP': in_channels=4 -> 67,524 parameters
    """
    arm_clean = arm.upper()
    if arm_clean not in ("C", "A", "N", "NP"):
        raise ValueError(f"Unknown arm '{arm}'. Allowed arms: C, A, N, NP.")

    # Base model initialized with run seed
    torch.manual_seed(seed)
    base_model = NDVITransformer(
        in_channels=3,
        num_classes=4,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1
    )

    if arm_clean in ("C", "A", "N"):
        return base_model

    # Arm NP: 4 input channels [u, D-u, D+u, d]
    np_model = NDVITransformer(
        in_channels=4,
        num_classes=4,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1
    )

    # Copy shared backbone weights & biases exactly
    np_model.encoder.load_state_dict(base_model.encoder.state_dict())
    np_model.classifier.load_state_dict(base_model.classifier.state_dict())

    with torch.no_grad():
        # First 3 input columns and bias copy base_model.input_proj exactly
        np_model.input_proj.weight[:, :3].copy_(base_model.input_proj.weight[:, :3])
        np_model.input_proj.bias.copy_(base_model.input_proj.bias)

        # 4th column initialized inside an independent RNG fork
        rng_state = torch.random.get_rng_state()
        fork_seed = seed * 1000 + 444
        torch.manual_seed(fork_seed)
        col4 = torch.empty(64, 1)
        nn.init.kaiming_uniform_(col4, a=math.sqrt(5))
        np_model.input_proj.weight[:, 3:4].copy_(col4)
        torch.random.set_rng_state(rng_state)

    return np_model


def make_inputs(
    arm: str,
    batch: dict[str, Any],
    is_train: bool = False,
    aug_rng: np.random.RandomState | None = None
) -> torch.Tensor:
    """Construct model input tensor for specified arm from batch data.

    Parameters
    ----------
    arm : str
        One of 'C', 'A', 'N', 'NP'.
    batch : dict[str, Any]
        Dictionary containing:
        - 'x': Tensor (B, T, 3) [raw ndvi, sin_doy, cos_doy]
        - 'mask': Tensor (B, T) bool
    is_train : bool, default=False
        Whether in training mode (for Arm A augmentation).
    aug_rng : np.random.RandomState | None, default=None
        Dedicated RandomState for Aug-Affine augmentation stream.

    Returns
    -------
    torch.Tensor
        Input tensor of shape (B, T, 3) for C, A, N or (B, T, 4) for NP.
    """
    arm_clean = arm.upper()
    x = batch["x"].clone()  # (B, T, 3)
    mask = batch["mask"]    # (B, T)
    B, T, _ = x.shape

    # Apply AU1 augmentation if Arm A in training
    if arm_clean == "A" and is_train:
        if aug_rng is None:
            raise ValueError("aug_rng must be provided for Arm A training augmentation!")
        # Draw a ~ U(0.70, 1.30), b ~ U(-0.05, 0.05) per season
        a = aug_rng.uniform(0.70, 1.30, size=B).astype(np.float32)
        b = aug_rng.uniform(-0.05, 0.05, size=B).astype(np.float32)
        a_t = torch.from_numpy(a).to(x.device).unsqueeze(1)  # (B, 1)
        b_t = torch.from_numpy(b).to(x.device).unsqueeze(1)  # (B, 1)

        aug_channel0 = a_t * x[:, :, 0] + b_t
        x[:, :, 0] = torch.where(mask, aug_channel0, x[:, :, 0])

    if arm_clean in ("C", "A"):
        # Channels: [ndvi, sin DOY, cos DOY]
        return x

    # For Arm N and NP, extract features from raw smoothed NDVI
    # Notice: features come from raw smoothed NDVI x[:, :, 0]
    feats = compute_rs1_features_batch(x[:, :, 0], mask)

    if arm_clean == "N":
        # Channels: [u, sin DOY, cos DOY]
        inp_n = torch.empty_like(x)
        inp_n[:, :, 0] = feats["u"]
        inp_n[:, :, 1] = x[:, :, 1]  # sin DOY
        inp_n[:, :, 2] = x[:, :, 2]  # cos DOY
        return inp_n

    if arm_clean == "NP":
        # Channels: [u, D-u, D+u, d] (no DOY)
        inp_np = torch.stack([feats["u"], feats["D-u"], feats["D+u"], feats["d"]], dim=-1)
        return inp_np

    raise ValueError(f"Unknown arm '{arm}'. Allowed: C, A, N, NP.")
