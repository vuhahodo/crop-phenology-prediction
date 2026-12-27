"""ext_rs1_train.py - Worker training, supervisor, resume and provenance logic for prereg_RS1.

Implements:
1. Fresh worker process per fit (arm, seed, stage).
2. Worker-binding verification against frozen manifest:
   - Validates authorized pack hashes (ext_H_train.npz, ext_H_val.npz).
   - Rejects test data access (allowlist check).
   - Verifies arm/seed/stage membership in the manifest run plan.
3. 30-minute per-attempt watchdog for EVERY fit with descendant cleanup (kill_proc_tree).
4. Atomic writes for checkpoints, validation predictions, traces, and receipts (receipt last).
5. Robust resume verification: checks arm, seed, stage, derived recipe string, feature definition hash,
   frozen manifest hash, and all output file hashes.
6. Persistent attempt journal: ops/RS1/journal.jsonl recording every attempt.
7. Shared backbone initialization under run seed, with differing input projections inside an RNG fork.
8. Independent shuffle and augmentation RNG streams created once per fit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Enforce thread limits before importing numerical libraries
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Set torch intra-op and inter-op threads
torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass  # Already set or initialized

from src.ext_h2_metrics import compute_pooled_macro_f1
from src.ext_rs1_features import (
    build_rs1_model,
    compute_rs1_features_batch,
    make_inputs,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
OPS_RS1_DIR = ROOT_DIR / "ops" / "RS1"
FROZEN_MANIFEST_PATH = OPS_RS1_DIR / "manifest_frozen.json"
JOURNAL_PATH = OPS_RS1_DIR / "journal.jsonl"


def compute_file_sha256(filepath: str | Path) -> str:
    """Compute SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def kill_proc_tree(pid: int, timeout: float = 5.0):
    """Cleanly terminate an entire process tree including all descendants."""
    try:
        import psutil
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        parent.terminate()
        _, alive = psutil.wait_procs(children + [parent], timeout=timeout)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
    except Exception:
        # Fallback on Windows
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        except Exception:
            pass


def append_journal(entry: dict[str, Any], journal_path: Path = JOURNAL_PATH):
    """Append a structured JSON line to the persistent attempt journal."""
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    with open(journal_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def compute_recipe_string(lr: float, weight_decay: float, batch_size: int, max_epochs: int, patience: int) -> str:
    """Derive deterministic recipe signature string from actual arguments."""
    return f"Adam(lr={lr:.1e},wd={weight_decay})_batch{batch_size}_epochs{max_epochs}_pat{patience}_macrof1_earliest_max"


class RS1PackDataset(Dataset):
    """Dataset wrapping an immutable NPZ pack with worker access validation."""

    def __init__(self, npz_path: str | Path, allow_test: bool = False):
        self.path = Path(npz_path).resolve()
        if not allow_test and "test" in self.path.name.lower():
            raise PermissionError(f"PERMISSION DENIED: Worker is strictly forbidden from accessing test pack '{self.path.name}'!")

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


def verify_worker_environment(
    arm: str,
    seed: int,
    stage: str,
    manifest_path: Path = FROZEN_MANIFEST_PATH,
    smoke: bool = False
) -> dict[str, Any]:
    """Verify worker bindings against the frozen manifest."""
    if smoke:
        # In smoke test mode, bypass run-plan membership check
        return {"manifest_hash": "smoke_test_hash", "authorized_packs": {}}

    if not manifest_path.exists():
        raise FileNotFoundError(f"Frozen manifest not found: {manifest_path}")

    manifest_hash = compute_file_sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify run plan membership
    run_plan = manifest.get("run_plan", {})
    stage_runs = run_plan.get(stage, [])
    effective_arm = arm.upper()
    if stage == "followup" and effective_arm in ("N", "NP"):
        # Follow-up runs of the locked candidate: the manifest holds the placeholder LOCKED_CANDIDATE;
        # resolve it only through the hash-bound lock written after independent screen verification.
        lock_p = OPS_RS1_DIR / "lock.json"
        if not lock_p.exists():
            raise PermissionError("UNAUTHORIZED RUN: follow-up of a candidate requires ops/RS1/lock.json")
        lock = json.loads(lock_p.read_text(encoding="utf-8"))
        if str(lock.get("locked_candidate", "")).upper() != effective_arm:
            raise PermissionError(f"UNAUTHORIZED RUN: {effective_arm} is not the locked candidate in lock.json")
        effective_arm = "LOCKED_CANDIDATE"
    authorized = any(r.get("arm", "").upper() == effective_arm and r.get("seed") == seed for r in stage_runs)
    if not authorized:
        raise PermissionError(f"UNAUTHORIZED RUN: (arm={arm}, seed={seed}, stage={stage}) is not in frozen manifest run plan!")

    # Verify pack hashes
    auth_packs = manifest.get("authorized_packs", {})
    for rel_path, expected_hash in auth_packs.items():
        pack_p = ROOT_DIR / rel_path
        if not pack_p.exists():
            raise FileNotFoundError(f"Authorized pack missing: {pack_p}")
        actual_hash = compute_file_sha256(pack_p)
        if actual_hash != expected_hash:
            raise ValueError(f"Pack hash mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}")

    return {"manifest_hash": manifest_hash, "authorized_packs": auth_packs}


def check_resume(
    arm: str,
    seed: int,
    stage: str,
    recipe_str: str,
    feature_def_hash: str,
    manifest_hash: str,
    out_dir: Path
) -> bool:
    """Verify if a completed run can be safely resumed."""
    receipt_p = out_dir / "receipts" / f"{arm}_{stage}_{seed}.json"
    ckpt_p = out_dir / "models" / f"ext_RS1_{arm}_{stage}_{seed}.pt"
    preds_p = out_dir / "preds" / f"ext_RS1_val_{arm}_{stage}_{seed}.npz"
    trace_p = out_dir / "traces" / f"{arm}_{stage}_{seed}_trace.json"

    if not (receipt_p.exists() and ckpt_p.exists() and preds_p.exists() and trace_p.exists()):
        return False

    try:
        receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
        if receipt.get("arm", "").upper() != arm.upper():
            return False
        if receipt.get("seed") != seed or receipt.get("stage") != stage:
            return False
        if receipt.get("recipe") != recipe_str:
            return False
        if receipt.get("feature_def_hash") != feature_def_hash:
            return False
        if receipt.get("frozen_manifest_hash") != manifest_hash:
            return False

        # Verify output file hashes match receipt
        if compute_file_sha256(ckpt_p) != receipt.get("ckpt_sha256"):
            return False
        if compute_file_sha256(preds_p) != receipt.get("preds_sha256"):
            return False
        if compute_file_sha256(trace_p) != receipt.get("trace_sha256"):
            return False

        # Test predictions file integrity
        npz_test = np.load(preds_p)
        if "y_pred" not in npz_test or "y_true" not in npz_test or "season_ids" not in npz_test:
            return False

        return True
    except Exception:
        return False


def train_single_run(
    arm: str,
    seed: int,
    stage: str = "screen",
    train_pack: str | Path = "data/external/h/ext_H_train.npz",
    val_pack: str | Path = "data/external/h/ext_H_val.npz",
    out_base: str | Path | None = None,
    smoke: bool = False,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    batch_size: int = 32,
    max_epochs: int = 150,
    patience: int = 15,
) -> dict[str, Any]:
    """Train a single RS1 run and write outputs atomically."""
    arm = arm.upper()
    start_time = time.time()
    attempt_id = f"{arm}_{stage}_{seed}_{int(start_time)}"

    if out_base is None:
        out_base = ROOT_DIR if not smoke else (OPS_RS1_DIR / "smoke")
    else:
        out_base = Path(out_base)

    models_dir = out_base / ("smoke_models" if smoke else "results/models")
    preds_dir = out_base / ("smoke_preds" if smoke else "results/preds")
    traces_dir = out_base / ("smoke_traces" if smoke else "ops/RS1/traces")
    receipts_dir = out_base / ("smoke_receipts" if smoke else "ops/RS1/receipts")

    for d in (models_dir, preds_dir, traces_dir, receipts_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify worker bindings against manifest
    worker_env = verify_worker_environment(arm, seed, stage, FROZEN_MANIFEST_PATH, smoke=smoke)
    manifest_hash = worker_env["manifest_hash"]

    # 2. Derive recipe string and feature definition hash
    recipe_str = compute_recipe_string(lr, weight_decay, batch_size, max_epochs, patience)
    feat_src = (ROOT_DIR / "src" / "ext_rs1_features.py").read_bytes()
    feature_def_hash = hashlib.sha256(feat_src).hexdigest()

    # 3. Check resume
    out_check_dir = Path("ops/RS1/smoke") if smoke else ROOT_DIR
    if check_resume(arm, seed, stage, recipe_str, feature_def_hash, manifest_hash, out_check_dir):
        print(f"[{arm}/{stage}/{seed}] Resuming verified completed run.")
        append_journal({
            "timestamp": datetime.now().isoformat(),
            "attempt_id": attempt_id,
            "arm": arm, "seed": seed, "stage": stage,
            "status": "RESUMED",
            "duration_sec": 0.0
        })
        receipt_p = receipts_dir / f"{arm}_{stage}_{seed}.json"
        return json.loads(receipt_p.read_text(encoding="utf-8"))

    # Log attempt start
    append_journal({
        "timestamp": datetime.now().isoformat(),
        "attempt_id": attempt_id,
        "arm": arm, "seed": seed, "stage": stage,
        "status": "STARTED"
    })

    print(f"[{arm}/{stage}/{seed}] Training start (smoke={smoke}, epochs={max_epochs}, pat={patience})...")

    # 4. Load datasets
    train_ds = RS1PackDataset(train_pack, allow_test=False)
    val_ds = RS1PackDataset(val_pack, allow_test=False)

    if smoke:
        # Use first 64 seasons for smoke fit
        train_ds.x = train_ds.x[:64]
        train_ds.y = train_ds.y[:64]
        train_ds.mask = train_ds.mask[:64]
        train_ds.doy = train_ds.doy[:64]
        train_ds.ndvi = train_ds.ndvi[:64]
        train_ds.season_ids = train_ds.season_ids[:64]

        val_ds.x = val_ds.x[:32]
        val_ds.y = val_ds.y[:32]
        val_ds.mask = val_ds.mask[:32]
        val_ds.doy = val_ds.doy[:32]
        val_ds.ndvi = val_ds.ndvi[:32]
        val_ds.season_ids = val_ds.season_ids[:32]

    # Independent RNG streams created once per fit
    aug_rng = np.random.RandomState(seed * 1000 + 777)
    shuffle_rng = np.random.RandomState(seed * 1000 + 111)

    # Instantiate model with shared backbone initialization
    model = build_rs1_model(arm, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 5. Training loop
    best_f1 = -1.0
    best_epoch = -1
    best_state_dict = None
    best_val_preds = None
    patience_counter = 0
    traces = []

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.time()
        model.train()

        # Deterministic shuffle using dedicated stream
        indices = np.arange(len(train_ds))
        shuffle_rng.shuffle(indices)

        train_loss_sum = 0.0
        train_valid_tokens = 0

        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i : i + batch_size]
            batch = {
                "x": train_ds.x[batch_idx],
                "y": train_ds.y[batch_idx],
                "mask": train_ds.mask[batch_idx],
                "doy": train_ds.doy[batch_idx],
                "ndvi": train_ds.ndvi[batch_idx],
            }

            inp = make_inputs(arm, batch, is_train=True, aug_rng=aug_rng)
            targets = batch["y"]
            mask = batch["mask"]

            # Padding mask: True at PADDED positions
            padding_mask = ~mask

            optimizer.zero_grad()
            logits = model(inp, padding_mask=padding_mask)

            loss_raw = nn.functional.cross_entropy(logits.view(-1, 4), targets.view(-1), reduction="none")
            loss = loss_raw[mask.view(-1)].sum()

            valid_count = mask.sum().item()
            if valid_count > 0:
                (loss / valid_count).backward()
                optimizer.step()
                train_loss_sum += loss.item()
                train_valid_tokens += valid_count

        train_loss_avg = (train_loss_sum / train_valid_tokens) if train_valid_tokens > 0 else 0.0

        # Validation evaluation
        model.eval()
        val_preds_list = []
        val_targets_list = []
        val_masks_list = []

        with torch.no_grad():
            for v_i in range(0, len(val_ds), batch_size):
                v_batch = {
                    "x": val_ds.x[v_i : v_i + batch_size],
                    "y": val_ds.y[v_i : v_i + batch_size],
                    "mask": val_ds.mask[v_i : v_i + batch_size],
                    "doy": val_ds.doy[v_i : v_i + batch_size],
                    "ndvi": val_ds.ndvi[v_i : v_i + batch_size],
                }
                v_inp = make_inputs(arm, v_batch, is_train=False)
                v_pad_mask = ~v_batch["mask"]
                v_logits = model(v_inp, padding_mask=v_pad_mask)
                v_pred = v_logits.argmax(dim=-1)

                val_preds_list.append(v_pred.cpu().numpy())
                val_targets_list.append(v_batch["y"].cpu().numpy())
                val_masks_list.append(v_batch["mask"].cpu().numpy())

        val_preds_arr = np.concatenate(val_preds_list, axis=0)
        val_targets_arr = np.concatenate(val_targets_list, axis=0)
        val_masks_arr = np.concatenate(val_masks_list, axis=0)

        # Pooled macro-F1 over valid positions
        val_f1 = compute_pooled_macro_f1(val_preds_arr, val_targets_arr, val_masks_arr)

        epoch_duration = time.time() - epoch_start
        trace_entry = {
            "epoch": epoch,
            "train_loss": float(train_loss_avg),
            "val_macro_f1": float(val_f1),
            "epoch_duration_sec": float(epoch_duration),
        }
        traces.append(trace_entry)

        # Earliest strict maximum
        if val_f1 > best_f1:
            best_f1 = float(val_f1)
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            best_val_preds = val_preds_arr.copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[{arm}/{stage}/{seed}] Early stop at epoch {epoch} (best epoch {best_epoch}, val F1 {best_f1:.4f}).")
                break

    total_training_sec = time.time() - start_time

    # 6. Atomic writes
    prefix = f"ext_RS1_{arm}_{stage}_{seed}" if not smoke else f"smoke_RS1_{arm}_{stage}_{seed}"

    # Model checkpoint
    ckpt_path = models_dir / f"{prefix}.pt"
    ckpt_tmp = models_dir / f"tmp_{prefix}.pt"
    torch.save(best_state_dict, ckpt_tmp)
    os.replace(ckpt_tmp, ckpt_path)
    ckpt_sha256 = compute_file_sha256(ckpt_path)

    # Validation predictions
    preds_name = f"ext_RS1_val_{arm}_{stage}_{seed}.npz" if not smoke else f"smoke_val_{arm}_{stage}_{seed}.npz"
    preds_path = preds_dir / preds_name
    preds_tmp = preds_dir / f"tmp_{preds_name}"
    np.savez_compressed(
        preds_tmp,
        y_pred=best_val_preds,
        y_true=val_targets_arr,
        mask=val_masks_arr,
        season_ids=val_ds.season_ids,
        ndvi=val_ds.ndvi.numpy(),
        doy=val_ds.doy.numpy()
    )
    os.replace(preds_tmp, preds_path)
    preds_sha256 = compute_file_sha256(preds_path)

    # Epoch traces
    trace_name = f"{arm}_{stage}_{seed}_trace.json" if not smoke else f"smoke_{arm}_{stage}_{seed}_trace.json"
    trace_path = traces_dir / trace_name
    trace_tmp = traces_dir / f"tmp_{trace_name}"
    trace_data = {
        "arm": arm,
        "seed": seed,
        "stage": stage,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "total_training_sec": total_training_sec,
        "traces": traces,
    }
    trace_tmp.write_text(json.dumps(trace_data, indent=2), encoding="utf-8")
    os.replace(trace_tmp, trace_path)
    trace_sha256 = compute_file_sha256(trace_path)

    # Receipt (written LAST)
    receipt_name = f"{arm}_{stage}_{seed}.json" if not smoke else f"smoke_{arm}_{stage}_{seed}.json"
    receipt_path = receipts_dir / receipt_name
    receipt_tmp = receipts_dir / f"tmp_{receipt_name}"
    receipt_data = {
        "arm": arm,
        "seed": seed,
        "stage": stage,
        "smoke": smoke,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "total_training_sec": total_training_sec,
        "recipe": recipe_str,
        "feature_def_hash": feature_def_hash,
        "frozen_manifest_hash": manifest_hash,
        "ckpt_sha256": ckpt_sha256,
        "preds_sha256": preds_sha256,
        "trace_sha256": trace_sha256,
        "completed_at": datetime.now().isoformat(),
    }
    receipt_tmp.write_text(json.dumps(receipt_data, indent=2), encoding="utf-8")
    os.replace(receipt_tmp, receipt_path)
    receipt_sha256 = compute_file_sha256(receipt_path)

    append_journal({
        "timestamp": datetime.now().isoformat(),
        "attempt_id": attempt_id,
        "arm": arm, "seed": seed, "stage": stage,
        "status": "SUCCESS",
        "duration_sec": total_training_sec,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "receipt_sha256": receipt_sha256,
    })

    print(f"[{arm}/{stage}/{seed}] Complete in {total_training_sec:.1f}s | Best epoch {best_epoch} | F1: {best_f1:.4f}")
    return receipt_data


def run_worker_process(
    arm: str,
    seed: int,
    stage: str = "screen",
    smoke: bool = False,
    timeout_sec: float = 1800.0,
    train_pack: str = "data/external/h/ext_H_train.npz",
    val_pack: str = "data/external/h/ext_H_val.npz",
    max_epochs: int = 150,
    patience: int = 15,
) -> dict[str, Any]:
    """Launch a single fit in a fresh worker subprocess supervised by a watchdog."""
    cmd = [
        sys.executable,
        "-m", "src.ext_rs1_train",
        "--worker",
        "--arm", arm,
        "--seed", str(seed),
        "--stage", stage,
        "--train_pack", str(train_pack),
        "--val_pack", str(val_pack),
        "--max_epochs", str(max_epochs),
        "--patience", str(patience),
    ]
    if smoke:
        cmd.append("--smoke")

    start_t = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        ret = proc.returncode
    except subprocess.TimeoutExpired:
        print(f"WATCHDOG TRIGGERED: Fit ({arm}/{stage}/{seed}) exceeded {timeout_sec}s! Killing process tree...")
        kill_proc_tree(proc.pid)
        stdout, stderr = proc.communicate()
        append_journal({
            "timestamp": datetime.now().isoformat(),
            "arm": arm, "seed": seed, "stage": stage,
            "status": "TIMEOUT",
            "duration_sec": time.time() - start_t
        })
        raise TimeoutError(f"Fit ({arm}/{stage}/{seed}) timed out after {timeout_sec}s")

    if ret != 0:
        append_journal({
            "timestamp": datetime.now().isoformat(),
            "arm": arm, "seed": seed, "stage": stage,
            "status": "FAILED",
            "returncode": ret,
            "error_tail": stderr[-500:]
        })
        raise RuntimeError(f"Fit ({arm}/{stage}/{seed}) failed with returncode {ret}:\n{stderr}")

    # Load and return receipt
    out_dir = Path("ops/RS1/smoke") if smoke else ROOT_DIR
    receipts_dir = out_dir / ("smoke_receipts" if smoke else "ops/RS1/receipts")
    receipt_p = receipts_dir / (f"{arm}_{stage}_{seed}.json" if not smoke else f"smoke_{arm}_{stage}_{seed}.json")
    if not receipt_p.exists():
        raise FileNotFoundError(f"Receipt missing after successful worker return: {receipt_p}")

    return json.loads(receipt_p.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="RS1 Worker & Supervisor Driver")
    parser.add_argument("--worker", action="store_true", help="Run as worker subprocess")
    parser.add_argument("--arm", type=str, required=True, help="Arm: C, A, N, NP")
    parser.add_argument("--seed", type=int, required=True, help="Seed integer")
    parser.add_argument("--stage", type=str, default="screen", help="Stage: screen or followup")
    parser.add_argument("--smoke", action="store_true", help="Run 2-epoch smoke fit on slice")
    parser.add_argument("--train_pack", type=str, default="data/external/h/ext_H_train.npz")
    parser.add_argument("--val_pack", type=str, default="data/external/h/ext_H_val.npz")
    parser.add_argument("--max_epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    if args.worker:
        epochs = 2 if args.smoke else args.max_epochs
        pat = 2 if args.smoke else args.patience
        train_single_run(
            arm=args.arm,
            seed=args.seed,
            stage=args.stage,
            train_pack=args.train_pack,
            val_pack=args.val_pack,
            smoke=args.smoke,
            max_epochs=epochs,
            patience=pat
        )
    else:
        # Run supervised process
        run_worker_process(
            arm=args.arm,
            seed=args.seed,
            stage=args.stage,
            smoke=args.smoke,
            max_epochs=args.max_epochs,
            patience=args.patience
        )


if __name__ == "__main__":
    main()
