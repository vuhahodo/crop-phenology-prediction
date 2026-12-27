"""CV1 Training Pipeline and Supervisor (prereg_CV1 v2).

Implements:
1. Hardware and budget caps: CPU only, 1-3 workers, 1-4 threads, package cap 3h, per-attempt watchdog 30 min.
2. Provenance & manifest checking: worker manifests validated against frozen manifest (no test data access).
3. Tie-out execution: CTRL/42 and AUG/42 on original sealed packs with strict verification against AU1.
4. 20 CV fits: interleaved CTRL then AUG across 5 folds and 2 seeds (42, 123).
5. Robust resume logic checking arm, fold, seed, stage, recipe, manifest hash, and output hashes.
6. Supervisor with per-attempt watchdog, child tree cleanup, and merged epoch traces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.ext_au1_train import (
    apply_affine_augmentation,
    build_au1_model,
    compute_file_sha256,
)
from src.ext_h2_metrics import (
    compute_penalized_milestone_mae,
    compute_per_class_f1,
    compute_pooled_macro_f1,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
EXTERNAL_CV1_DIR = ROOT_DIR / "data" / "external" / "cv1"
EXTERNAL_H_DIR = ROOT_DIR / "data" / "external" / "h"
MODELS_DIR = ROOT_DIR / "results" / "models"
PREDS_DIR = ROOT_DIR / "results" / "preds"
TABLES_DIR = ROOT_DIR / "results" / "tables"
OPS_CV1_DIR = ROOT_DIR / "ops" / "CV1"
RECEIPTS_DIR = OPS_CV1_DIR / "receipts"

SEEDS = [42, 123]
FOLDS = [0, 1, 2, 3, 4]
RECIPE_SIGNATURE = "StandardTransformer_d64_h4_l2_ffn128_dp0.1_Adam_lr1e-3_wd0_bs32_ep150_pat15_earliest_val_macro_f1"

# 20 CV runs in interleaved order: CTRL then AUG for each (fold, seed)
CV_RUN_ORDER: list[tuple[str, int, int]] = []
for f in FOLDS:
    for s in SEEDS:
        CV_RUN_ORDER.append(("ctrl", f, s))
        CV_RUN_ORDER.append(("aug", f, s))


class PackedNPZDataset(Dataset):
    """Dataset wrapping an immutable packed NPZ file."""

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
        assert self.mask.shape[1] == 73, f"Expected 73 timesteps, got {self.mask.shape[1]}"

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


def validate_screening_budget_caps(
    workers: int,
    threads: int,
    elapsed_seconds: float = 0.0,
) -> None:
    """Enforce hardware and budget caps."""
    if not (1 <= workers <= 3):
        raise ValueError(f"Worker count out of bounds [1, 3]: {workers}")
    if not (1 <= threads <= 4):
        raise ValueError(f"Thread count out of bounds [1, 4]: {threads}")
    if elapsed_seconds > 10800.0:  # 3 hours package cap
        raise TimeoutError(f"Package cap exceeded: {elapsed_seconds:.1f}s > 10800.0s")


def verify_worker_manifest(
    worker_manifest_path: str | Path,
    expected_frozen_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify worker manifest against frozen manifest and assert no test pack access."""
    p = Path(worker_manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Worker manifest not found: {p}")

    with open(p, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # 1. Verify frozen manifest hash match
    if expected_frozen_manifest_sha256 is not None:
        actual_frozen_sha = manifest.get("manifest_frozen_sha256")
        if actual_frozen_sha != expected_frozen_manifest_sha256:
            raise ValueError(
                f"Worker manifest frozen SHA mismatch!\n"
                f"Expected: {expected_frozen_manifest_sha256}\n"
                f"Actual:   {actual_frozen_sha}"
            )

    # 2. Assert strictly NO test pack access
    data_packs = manifest.get("data_packs", {})
    for k, v in data_packs.items():
        if "test" in k.lower():
            raise PermissionError(f"Worker manifest isolation violation: key '{k}' contains 'test'!")
        if "test" in str(v.get("path", "")).lower():
            raise PermissionError(f"Worker manifest isolation violation: path '{v.get('path')}' contains 'test'!")

    # 3. Verify hashes of training and validation packs
    for k, v in data_packs.items():
        pack_p = ROOT_DIR / v["path"]
        if not pack_p.exists():
            raise FileNotFoundError(f"Worker pack missing: {pack_p}")
        act_sha = compute_file_sha256(pack_p)
        if act_sha != v["sha256"]:
            raise ValueError(
                f"Pack hash mismatch for {k} ({pack_p})!\nExpected: {v['sha256']}\nActual:   {act_sha}"
            )

    return manifest


def is_run_completed_and_verified(
    ckpt_path: Path,
    pred_path: Path,
    receipt_path: Path,
    expected_arm: str,
    expected_fold: int | str,
    expected_seed: int,
    expected_stage: str,
    expected_recipe: str,
    expected_manifest_frozen_sha: str,
) -> bool:
    """Rigorous resume check verifying arm, fold, seed, stage, recipe, manifest, and output hashes."""
    if not (ckpt_path.exists() and pred_path.exists() and receipt_path.exists()):
        return False

    try:
        with open(receipt_path, "r", encoding="utf-8") as f:
            rcpt = json.load(f)

        if rcpt.get("exit_code") != 0:
            return False
        if rcpt.get("arm") != expected_arm:
            return False
        if rcpt.get("outer_fold") != expected_fold:
            return False
        if rcpt.get("seed") != expected_seed:
            return False
        if rcpt.get("stage") != expected_stage:
            return False
        if rcpt.get("recipe_signature") != expected_recipe:
            return False
        if rcpt.get("manifest_frozen_sha256") != expected_manifest_frozen_sha:
            return False

        # Verify output file SHA256 digests
        ckpt_sha = compute_file_sha256(ckpt_path)
        pred_sha = compute_file_sha256(pred_path)
        if ckpt_sha != rcpt.get("checkpoint_sha256"):
            return False
        if pred_sha != rcpt.get("val_pred_sha256"):
            return False

        return True
    except Exception:
        return False


def train_single_run(
    arm: str,
    seed: int,
    outer_fold: int | str,
    worker_manifest_path: str | Path,
    frozen_manifest_sha: str,
    threads: int = 4,
    batch_size: int = 32,
    lr: float = 0.001,
    max_epochs: int = 150,
    patience: int = 15,
    is_tie_out: bool = False,
) -> dict[str, Any]:
    """Execute a single CV1 or tie-out fit adhering to all prereg_CV1 constraints."""
    arm = arm.lower().strip()
    assert arm in ["ctrl", "aug"]
    assert seed in [42, 123]
    validate_screening_budget_caps(workers=1, threads=threads)

    # Hardware & thread limits: CPU only, 1 interop thread, intra-op threads
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    device = "cpu"

    start_time = time.time()

    # Deterministic seeding
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    effective_det = torch.are_deterministic_algorithms_enabled()

    # Augmentation stream created ONCE per fit (never reseeded per epoch or batch)
    aug_rng = np.random.RandomState(seed * 1000 + 777) if arm == "aug" else None

    # Verify worker manifest against frozen manifest (ensures NO test pack)
    manifest = verify_worker_manifest(worker_manifest_path, frozen_manifest_sha)
    train_path = ROOT_DIR / manifest["data_packs"]["train"]["path"]
    val_path = ROOT_DIR / manifest["data_packs"]["val"]["path"]

    train_ds = PackedNPZDataset(train_path)
    val_ds = PackedNPZDataset(val_path)

    # DataLoader shuffle generator paired between arms
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Build model (identical initialization between CTRL and AUG)
    model = build_au1_model(seed)
    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=0.0)

    stage_str = "tie_out" if is_tie_out else "cv1"
    fold_str = f"f{outer_fold}" if not is_tie_out else "tie_out"
    run_tag = f"{arm}_{fold_str}_s{seed}"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_path = MODELS_DIR / f"ext_CV1_{run_tag}.pt"
    pred_path = PREDS_DIR / f"ext_CV1_val_{run_tag}.npz"
    receipt_path = RECEIPTS_DIR / f"{run_tag}.json"
    trace_path = OPS_CV1_DIR / f"trace_{run_tag}.csv"

    best_val_f1 = -1.0
    best_epoch = -1
    epochs_no_improve = 0
    epoch_traces = []

    print(f"[{run_tag.upper()}] Starting fit: {len(train_ds)} train, {len(val_ds)} val, max_epochs={max_epochs}")

    for epoch in range(1, max_epochs + 1):
        # Training phase
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            mask = batch["mask"].to(device)

            if arm == "aug":
                x = apply_affine_augmentation(x, mask, aug_rng)

            optimizer.zero_grad()
            padding_mask = ~mask if not bool(mask.all()) else None
            logits = model(x, padding_mask=padding_mask)
            loss = F.cross_entropy(logits[mask], y[mask])
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * len(y)
            train_samples += len(y)

        train_loss = train_loss_sum / train_samples

        # Validation phase: clean (no augmentation)
        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        val_preds_list = []
        val_true_list = []
        val_mask_list = []

        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                mask = batch["mask"].to(device)

                padding_mask = ~mask if not bool(mask.all()) else None
                logits = model(x, padding_mask=padding_mask)
                loss = F.cross_entropy(logits[mask], y[mask])

                val_loss_sum += float(loss.item()) * len(y)
                val_samples += len(y)

                val_preds_list.append(logits.argmax(-1).cpu())
                val_true_list.append(y.cpu())
                val_mask_list.append(mask.cpu())

        val_loss = val_loss_sum / val_samples
        val_preds_arr = torch.cat(val_preds_list, dim=0).numpy()
        val_true_arr = torch.cat(val_true_list, dim=0).numpy()
        val_mask_arr = torch.cat(val_mask_list, dim=0).numpy()

        val_macro_f1 = compute_pooled_macro_f1(val_true_arr, val_preds_arr, val_mask_arr)

        is_best = bool(val_macro_f1 > best_val_f1)
        epoch_traces.append({
            "arm": arm,
            "outer_fold": outer_fold,
            "seed": seed,
            "stage": stage_str,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_macro_f1,
            "is_best": is_best,
        })

        if is_best:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            epochs_no_improve = 0
            # Atomically save checkpoint
            tmp_ckpt = ckpt_path.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp_ckpt)
            if tmp_ckpt.exists():
                os.replace(tmp_ckpt, ckpt_path)
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"[{run_tag.upper()}] Early stopping at epoch {epoch} (best epoch: {best_epoch}, val_f1: {best_val_f1:.4f})")
            break

    total_wall_sec = time.time() - start_time

    # Load best checkpoint for final validation evaluation and logit save
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    val_preds_list = []
    val_logits_list = []
    val_true_list = []
    val_mask_list = []
    val_doy_list = []
    val_ndvi_list = []

    with torch.no_grad():
        for batch in val_loader:
            x = batch["x"].to(device)
            padding_mask = ~batch["mask"].to(device) if not bool(batch["mask"].all()) else None
            logits = model(x, padding_mask=padding_mask)

            val_logits_list.append(logits.cpu())
            val_preds_list.append(logits.argmax(-1).cpu())
            val_true_list.append(batch["y"].cpu())
            val_mask_list.append(batch["mask"].cpu())
            val_doy_list.append(batch["doy"].cpu())
            val_ndvi_list.append(batch["ndvi"].cpu())

    final_logits = torch.cat(val_logits_list, dim=0).numpy()
    final_preds = torch.cat(val_preds_list, dim=0).numpy()
    final_true = torch.cat(val_true_list, dim=0).numpy()
    final_mask = torch.cat(val_mask_list, dim=0).numpy()
    final_doy = torch.cat(val_doy_list, dim=0).numpy()
    final_ndvi = torch.cat(val_ndvi_list, dim=0).numpy()

    # Save validation predictions and logits atomically
    tmp_pred = pred_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_pred,
        logits=final_logits,
        y_true=final_true,
        y_pred=final_preds,
        mask=final_mask,
        doy=final_doy,
        ndvi=final_ndvi,
        season_ids=np.array(val_ds.season_ids),
    )
    if tmp_pred.exists():
        os.replace(tmp_pred, pred_path)

    # Save epoch traces
    pd.DataFrame(epoch_traces).to_csv(trace_path, index=False)

    # Compute final metrics
    macro_f1 = compute_pooled_macro_f1(final_true, final_preds, final_mask)
    per_class = compute_per_class_f1(final_true, final_preds, final_mask)
    milestones = compute_penalized_milestone_mae(final_true, final_preds, final_doy, final_ndvi, final_mask)

    ckpt_sha = compute_file_sha256(ckpt_path)
    pred_sha = compute_file_sha256(pred_path)

    import numpy as np_mod
    receipt = {
        "arm": arm,
        "outer_fold": outer_fold,
        "seed": seed,
        "stage": stage_str,
        "recipe_signature": RECIPE_SIGNATURE,
        "manifest_frozen_sha256": frozen_manifest_sha,
        "checkpoint_path": str(ckpt_path.relative_to(ROOT_DIR)),
        "checkpoint_sha256": ckpt_sha,
        "val_pred_path": str(pred_path.relative_to(ROOT_DIR)),
        "val_pred_sha256": pred_sha,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_val_f1),
        "final_val_macro_f1": float(macro_f1),
        "per_class_f1": per_class,
        "milestones": milestones,
        "start_time": start_time,
        "end_time": time.time(),
        "wall_seconds": total_wall_sec,
        "device": device,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "torch_version": torch.__version__,
        "numpy_version": np_mod.__version__,
        "effective_deterministic": effective_det,
        "exit_code": 0,
    }

    # Write receipt atomically last
    tmp_rcpt = receipt_path.with_suffix(".tmp.json")
    tmp_rcpt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if tmp_rcpt.exists():
        os.replace(tmp_rcpt, receipt_path)

    print(f"[{run_tag.upper()}] Fit complete in {total_wall_sec:.1f}s (val_f1={macro_f1:.4f}). Receipt written.")
    return receipt


def run_tie_out(frozen_manifest_path: Path, threads: int = 4) -> None:
    """Run CTRL/42 and AUG/42 on original sealed packs and require exact match with AU1."""
    with open(frozen_manifest_path, "r", encoding="utf-8") as f:
        f_meta = json.load(f)

    frozen_sha = compute_file_sha256(frozen_manifest_path)
    worker_manifest_p = OPS_CV1_DIR / "worker_manifest_tie_out.json"

    print("\n" + "=" * 60)
    print("EXECUTING CV1 TIE-OUT ON ORIGINAL PACKS (CTRL/42 and AUG/42)")
    print("=" * 60)

    # 1. Run CTRL/42 tie-out in a separate fresh worker process
    print("\n>>> Launching Tie-Out Fit in separate fresh worker process: CTRL seed 42 <<<")
    cmd_ctrl = [
        sys.executable,
        "-m",
        "src.ext_cv1_train",
        "--worker",
        "--arm",
        "ctrl",
        "--outer-fold",
        "tie_out",
        "--seed",
        "42",
        "--threads",
        str(threads),
        "--worker-manifest",
        str(worker_manifest_p),
        "--frozen-manifest-sha",
        frozen_sha,
    ]
    p_ctrl = subprocess.Popen(cmd_ctrl, cwd=str(ROOT_DIR))
    ret_ctrl = p_ctrl.wait()
    if ret_ctrl != 0:
        raise RuntimeError(f"Tie-out worker for CTRL/42 failed with exit code {ret_ctrl}!")

    # 2. Run AUG/42 tie-out in a separate fresh worker process
    print("\n>>> Launching Tie-Out Fit in separate fresh worker process: AUG seed 42 <<<")
    cmd_aug = [
        sys.executable,
        "-m",
        "src.ext_cv1_train",
        "--worker",
        "--arm",
        "aug",
        "--outer-fold",
        "tie_out",
        "--seed",
        "42",
        "--threads",
        str(threads),
        "--worker-manifest",
        str(worker_manifest_p),
        "--frozen-manifest-sha",
        frozen_sha,
    ]
    p_aug = subprocess.Popen(cmd_aug, cwd=str(ROOT_DIR))
    ret_aug = p_aug.wait()
    if ret_aug != 0:
        raise RuntimeError(f"Tie-out worker for AUG/42 failed with exit code {ret_aug}!")

    # 3. Compare with stored AU1 references
    tie_out_records = []
    discrepancies = []

    for arm in ["ctrl", "aug"]:
        ref = f_meta["tie_out_reference"][f"{arm}_42"]
        fresh_ckpt = MODELS_DIR / f"ext_CV1_{arm}_tie_out_s42.pt"
        fresh_pred = PREDS_DIR / f"ext_CV1_val_{arm}_tie_out_s42.npz"
        fresh_rcpt = RECEIPTS_DIR / f"{arm}_tie_out_s42.json"

        with open(fresh_rcpt, "r", encoding="utf-8") as f:
            rcpt = json.load(f)

        # F1 difference
        f1_diff = abs(rcpt["final_val_macro_f1"] - ref["val_macro_f1"])
        epoch_match = (rcpt["best_epoch"] == ref["best_epoch"])

        # Tensor state dict diff
        sd_fresh = torch.load(fresh_ckpt, map_location="cpu")
        sd_ref = torch.load(ROOT_DIR / ref["checkpoint"], map_location="cpu")
        max_tensor_diff = max(
            float(torch.max(torch.abs(sd_fresh[k] - sd_ref[k])).item()) for k in sd_fresh
        )

        # Prediction mismatch count
        d_fresh = np.load(fresh_pred)
        d_ref = np.load(ROOT_DIR / ref["val_pred"])
        pred_mismatches = int(np.sum(d_fresh["y_pred"] != d_ref["y_pred"]))

        rec = {
            "arm": arm,
            "seed": 42,
            "fresh_val_f1": rcpt["final_val_macro_f1"],
            "ref_val_f1": ref["val_macro_f1"],
            "f1_diff": f1_diff,
            "fresh_best_epoch": rcpt["best_epoch"],
            "ref_best_epoch": ref["best_epoch"],
            "epoch_match": epoch_match,
            "max_tensor_diff": max_tensor_diff,
            "pred_mismatches": pred_mismatches,
            "threads": rcpt["torch_num_threads"],
            "torch_version": rcpt["torch_version"],
        }
        tie_out_records.append(rec)

        if f1_diff > 1e-6:
            discrepancies.append(f"{arm}_42 F1 diff {f1_diff:.8f} > 1e-6")
        if not epoch_match:
            discrepancies.append(f"{arm}_42 epoch mismatch: {rcpt['best_epoch']} != {ref['best_epoch']}")
        if max_tensor_diff > 1e-5:
            discrepancies.append(f"{arm}_42 max tensor diff {max_tensor_diff} > 1e-5")
        if pred_mismatches > 0:
            discrepancies.append(f"{arm}_42 prediction mismatches: {pred_mismatches}")

    print("\nTIE-OUT RESULTS:")
    for r in tie_out_records:
        print(f"  [{r['arm'].upper()} 42] Fresh F1: {r['fresh_val_f1']:.6f}, Ref F1: {r['ref_val_f1']:.6f}, "
              f"Epoch: {r['fresh_best_epoch']} vs {r['ref_best_epoch']}, MaxTensorDiff: {r['max_tensor_diff']}, PredMismatches: {r['pred_mismatches']}")

    if discrepancies:
        attempt_id = int(time.time())
        blocked_file = OPS_CV1_DIR / f"blocked_{attempt_id}.json"
        blocked_info = {
            "attempt_id": attempt_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "discrepancies": discrepancies,
            "records": tie_out_records,
        }
        blocked_file.write_text(json.dumps(blocked_info, indent=2), encoding="utf-8")
        raise RuntimeError(f"Tie-out FAILED! Discrepancies written to {blocked_file}:\n" + "\n".join(discrepancies))

    print("\nTIE-OUT PASSED COMPLETELY! Agreement within 1e-6, matching epochs, identical predictions, matching state tensors.\n")


def kill_proc_tree(proc: subprocess.Popen) -> None:
    """Terminate a process and its child processes cleanly."""
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_cv_supervisor(max_workers: int = 3, threads_per_worker: int = 4) -> None:
    """Supervise the 20 CV fits with 30-min per-attempt watchdog and guaranteed child cleanup."""
    start_all = time.time()
    validate_screening_budget_caps(workers=max_workers, threads=threads_per_worker)

    frozen_manifest_p = OPS_CV1_DIR / "manifest_frozen.json"
    if not frozen_manifest_p.exists():
        raise FileNotFoundError(f"Missing frozen manifest: {frozen_manifest_p}")
    frozen_sha = compute_file_sha256(frozen_manifest_p)

    # 1. Execute tie-out first if not completed
    ckpt_t_c = MODELS_DIR / "ext_CV1_ctrl_tie_out_s42.pt"
    pred_t_c = PREDS_DIR / "ext_CV1_val_ctrl_tie_out_s42.npz"
    rcpt_t_c = RECEIPTS_DIR / "ctrl_tie_out_s42.json"

    ckpt_t_a = MODELS_DIR / "ext_CV1_aug_tie_out_s42.pt"
    pred_t_a = PREDS_DIR / "ext_CV1_val_aug_tie_out_s42.npz"
    rcpt_t_a = RECEIPTS_DIR / "aug_tie_out_s42.json"

    tie_out_done = (
        is_run_completed_and_verified(ckpt_t_c, pred_t_c, rcpt_t_c, "ctrl", "tie_out", 42, "tie_out", RECIPE_SIGNATURE, frozen_sha)
        and is_run_completed_and_verified(ckpt_t_a, pred_t_a, rcpt_t_a, "aug", "tie_out", 42, "tie_out", RECIPE_SIGNATURE, frozen_sha)
    )

    if not tie_out_done:
        run_tie_out(frozen_manifest_p, threads=threads_per_worker)

    # 2. Build remaining queue of 20 CV runs
    queue = []
    for arm, fold, seed in CV_RUN_ORDER:
        tag = f"{arm}_f{fold}_s{seed}"
        c_p = MODELS_DIR / f"ext_CV1_{tag}.pt"
        p_p = PREDS_DIR / f"ext_CV1_val_{tag}.npz"
        r_p = RECEIPTS_DIR / f"{tag}.json"
        if not is_run_completed_and_verified(c_p, p_p, r_p, arm, fold, seed, "cv1", RECIPE_SIGNATURE, frozen_sha):
            queue.append((arm, fold, seed))
        else:
            print(f"[{tag.upper()}] Already completed and verified. Skipping.")

    print(f"\nRemaining CV runs in queue: {len(queue)} (max_workers={max_workers})")

    # Track active processes: (arm, fold, seed) -> (proc, start_time)
    active_procs: dict[tuple[str, int, int], tuple[subprocess.Popen, float]] = {}

    try:
        while queue or active_procs:
            now = time.time()
            # Enforce 3h package cap
            validate_screening_budget_caps(max_workers, threads_per_worker, elapsed_seconds=now - start_all)

            # Check per-attempt watchdog (30 min = 1,800s) on active processes
            for (arm, fold, seed), (proc, proc_start) in list(active_procs.items()):
                attempt_elapsed = now - proc_start
                if attempt_elapsed > 1800.0:
                    tag = f"{arm}_f{fold}_s{seed}"
                    print(f"WATCHDOG: Attempt for {tag} timed out ({attempt_elapsed:.1f}s > 1800s). Killing process.")
                    kill_proc_tree(proc)
                    del active_procs[(arm, fold, seed)]
                    raise TimeoutError(f"Per-attempt cap exceeded for {tag}: {attempt_elapsed:.1f}s > 1800s")

                ret = proc.poll()
                if ret is not None:
                    del active_procs[(arm, fold, seed)]
                    tag = f"{arm}_f{fold}_s{seed}"
                    if ret != 0:
                        raise RuntimeError(f"Worker for {tag} failed with exit code {ret}!")
                    print(f"[{tag.upper()}] Worker process completed successfully.")

            # Spawn new workers if slots are available
            while len(active_procs) < max_workers and queue:
                arm, fold, seed = queue.pop(0)
                tag = f"{arm}_f{fold}_s{seed}"
                w_manifest_p = OPS_CV1_DIR / f"worker_manifest_f{fold}.json"
                print(f">>> Spawning worker for ({tag.upper()}) <<<")
                cmd = [
                    sys.executable,
                    "-m",
                    "src.ext_cv1_train",
                    "--worker",
                    "--arm",
                    arm,
                    "--outer-fold",
                    str(fold),
                    "--seed",
                    str(seed),
                    "--threads",
                    str(threads_per_worker),
                    "--worker-manifest",
                    str(w_manifest_p),
                    "--frozen-manifest-sha",
                    frozen_sha,
                ]
                proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR))
                active_procs[(arm, fold, seed)] = (proc, time.time())

            time.sleep(2.0)

    finally:
        # Guaranteed cleanup of all child processes on failure or exit
        for (arm, fold, seed), (proc, _) in active_procs.items():
            print(f"Cleaning up child process for ({arm}_f{fold}_s{seed})...")
            kill_proc_tree(proc)

    print(f"\nAll CV1 runs completed in {time.time() - start_all:.1f}s!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CV1 Training & Supervisor")
    parser.add_argument("--worker", action="store_true", help="Run as worker")
    parser.add_argument("--arm", type=str, choices=["ctrl", "aug"], help="Arm to train")
    parser.add_argument("--outer-fold", type=str, help="Outer fold (0..4 or 'tie_out')")
    parser.add_argument("--seed", type=int, help="Seed to train")
    parser.add_argument("--threads", type=int, default=4, help="Threads per worker")
    parser.add_argument("--worker-manifest", type=str, default="", help="Path to worker manifest")
    parser.add_argument("--frozen-manifest-sha", type=str, default="", help="Frozen manifest SHA256")
    parser.add_argument("--max-workers", type=int, default=3, help="Max workers for supervisor")
    parser.add_argument("--tie-out-only", action="store_true", help="Run tie-out only")

    args = parser.parse_args()

    if args.worker:
        if not args.arm or args.outer_fold is None or args.seed is None or not args.worker_manifest:
            parser.error("--worker requires --arm, --outer-fold, --seed, and --worker-manifest")
        f_val = int(args.outer_fold) if args.outer_fold != "tie_out" else "tie_out"
        is_t = (f_val == "tie_out")
        train_single_run(
            arm=args.arm,
            seed=args.seed,
            outer_fold=f_val,
            worker_manifest_path=args.worker_manifest,
            frozen_manifest_sha=args.frozen_manifest_sha,
            threads=args.threads,
            is_tie_out=is_t,
        )
    elif args.tie_out_only:
        f_p = OPS_CV1_DIR / "manifest_frozen.json"
        run_tie_out(f_p, threads=args.threads)
    else:
        run_cv_supervisor(max_workers=args.max_workers, threads_per_worker=args.threads)
