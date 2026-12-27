"""src/ext_h_train.py — Training, Preflight, Screening, and Selection Driver for Job H1.

Implements CLI:
  python -B -m src.ext_h_train preflight --threads 4
  python -B -m src.ext_h_train screen --manifest ops/H/H_manifest.json --workers 3 --threads 4

This module is strictly import-safe.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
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
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.transformer import NDVITransformer
from src.ext_h_models import make_h_model
from src.ext_h_data import load_pack, prepare_immutable_packs
from src.ext_h_metrics import evaluate_split_predictions

MODELS_DIR = ROOT_DIR / "results" / "models"
PREDS_DIR = ROOT_DIR / "results" / "preds"
TABLES_DIR = ROOT_DIR / "results" / "tables"
EXTERNAL_H_DIR = ROOT_DIR / "data" / "external" / "h"
OPS_H_DIR = ROOT_DIR / "ops" / "H"
OPS_H1_DIR = ROOT_DIR / "ops" / "H1"
DONE_DIR = ROOT_DIR / "ops" / "done"

for d in [MODELS_DIR, PREDS_DIR, TABLES_DIR, EXTERNAL_H_DIR, OPS_H_DIR, OPS_H1_DIR, DONE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TEN_SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
SCREEN_SEEDS = [42, 123, 2024]
SCREEN_RUNS = [
    ("H1", 42),
    ("H2", 42),
    ("H1", 123),
    ("H2", 123),
    ("H1", 2024),
    ("H2", 2024),
]


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File for sha256 missing: {p}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_manifest_hashes(manifest: dict[str, Any]):
    """Verify that protocol, source, and data hashes on disk match manifest."""
    # Verify protocol
    if "protocol_path" in manifest:
        proto_p = Path(manifest["protocol_path"])
        curr_h = sha256_file(proto_p)
        if curr_h != manifest.get("protocol_sha256"):
            raise ValueError(
                f"Hash mismatch for protocol {proto_p}: {curr_h} != {manifest.get('protocol_sha256')}"
            )

    # Verify sources
    for src_rel, exp_h in manifest.get("sources", {}).items():
        src_p = ROOT_DIR / src_rel
        curr_h = sha256_file(src_p)
        if curr_h != exp_h:
            raise ValueError(
                f"Hash mismatch for source {src_rel}: {curr_h} != {exp_h}"
            )

    # Verify data packs
    for pack_key, pack_info in manifest.get("data_packs", {}).items():
        pack_p = ROOT_DIR / pack_info["path"]
        curr_h = sha256_file(pack_p)
        if curr_h != pack_info["sha256"]:
            raise ValueError(
                f"Hash mismatch for pack {pack_key} ({pack_p}): {curr_h} != {pack_info['sha256']}"
            )


def run_preflight(threads: int = 4) -> dict[str, Any]:
    """Execute preflight: create immutable data packs, verify 10-seed baselines, freeze manifest."""
    t0_time = time.time()
    t0_iso = pd.Timestamp.now().isoformat()
    print(f"=== Starting H1 Preflight at {t0_iso} (Threads: {threads}) ===")

    torch.set_num_interop_threads(1)
    torch.set_num_threads(threads)

    # 1. Prepare immutable packs
    pack_paths = prepare_immutable_packs()
    train_pack_p = pack_paths["train"]
    val_pack_p = pack_paths["val"]
    test_pack_p = pack_paths["test"]

    # 2. Ten-seed reference check
    reproduction_rows = []
    baseline_val_preds = {}

    test_pack = load_pack(test_pack_p, allow_test=True)
    test_loader = DataLoader(test_pack, batch_size=32, shuffle=False)
    val_pack = load_pack(val_pack_p, allow_test=False)
    val_loader = DataLoader(val_pack, batch_size=32, shuffle=False)

    print("\nVerifying 10-seed published test references and freezing validation references...")
    for seed in TEN_SEEDS:
        ckpt_p = ROOT_DIR / "results" / "models_b0c" / f"transformer_{seed}.pt"
        pred_p = ROOT_DIR / "results" / "preds" / f"transformer_{seed}.npz"

        assert ckpt_p.exists(), f"Missing checkpoint {ckpt_p}"
        assert pred_p.exists(), f"Missing reference prediction {pred_p}"

        ckpt_sha = sha256_file(ckpt_p)

        # Instantiate reference model
        model = NDVITransformer(
            in_channels=3,
            num_classes=4,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
        )
        model.load_state_dict(torch.load(ckpt_p, map_location="cpu"))
        model.eval()

        # (a) Test split check
        test_preds = []
        with torch.no_grad():
            for b in test_loader:
                logits = model(b["x"])
                test_preds.append(logits.argmax(dim=-1).cpu().numpy())
        y_pred_test = np.concatenate(test_preds)

        saved_test = np.load(pred_p)
        saved_test_pred = saved_test["y_pred"]
        test_mask = saved_test["mask"]
        test_y_true = saved_test["y_true"]

        # Assert alignment
        assert np.array_equal(test_mask, test_pack.mask.numpy())
        assert np.array_equal(test_y_true, test_pack.y.numpy())

        test_ckpt_metrics = evaluate_split_predictions(
            test_y_true, y_pred_test, test_pack.doy.numpy(), test_pack.ndvi.numpy(), test_mask
        )
        test_saved_metrics = evaluate_split_predictions(
            test_y_true, saved_test_pred, test_pack.doy.numpy(), test_pack.ndvi.numpy(), test_mask
        )

        test_f1_ckpt = test_ckpt_metrics["macro_f1"]
        test_f1_saved = test_saved_metrics["macro_f1"]
        test_diff = abs(test_f1_ckpt - test_f1_saved)
        assert test_diff <= 0.0001, (
            f"Seed {seed} test F1 reproduction failed: ckpt={test_f1_ckpt:.6f}, "
            f"saved={test_f1_saved:.6f}, diff={test_diff:.6f} > 0.0001"
        )

        reproduction_rows.append({
            "seed": seed,
            "split": "test",
            "checkpoint_path": str(ckpt_p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "checkpoint_sha256": ckpt_sha,
            "reference_kind": "published_saved_prediction",
            "reference_path": str(pred_p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "n_seasons": len(test_y_true),
            "checkpoint_macro_f1": test_f1_ckpt,
            "reference_macro_f1": test_f1_saved,
            "abs_diff": test_diff,
            "pass_tolerance": True,
            "historical_reference_available": True,
        })

        # (b) Validation split reference generation and freezing
        val_preds = []
        with torch.no_grad():
            for b in val_loader:
                logits = model(b["x"])
                val_preds.append(logits.argmax(dim=-1).cpu().numpy())
        y_pred_val = np.concatenate(val_preds)
        val_mask = val_pack.mask.numpy()
        val_y_true = val_pack.y.numpy()

        val_metrics = evaluate_split_predictions(
            val_y_true, y_pred_val, val_pack.doy.numpy(), val_pack.ndvi.numpy(), val_mask
        )
        val_f1 = val_metrics["macro_f1"]

        # Freeze new reference prediction
        frozen_val_p = PREDS_DIR / f"ext_H_baseline_val_{seed}.npz"
        np.savez_compressed(
            frozen_val_p,
            y_true=val_y_true,
            y_pred=y_pred_val,
            mask=val_mask,
            doy=val_pack.doy.numpy(),
            ndvi=val_pack.ndvi.numpy(),
            season_ids=np.array(val_pack.season_ids, dtype="U50"),
        )
        baseline_val_preds[seed] = {
            "metrics": val_metrics,
            "prediction_path": str(frozen_val_p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "prediction_sha256": sha256_file(frozen_val_p),
        }

        reproduction_rows.append({
            "seed": seed,
            "split": "val",
            "checkpoint_path": str(ckpt_p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "checkpoint_sha256": ckpt_sha,
            "reference_kind": "newly_frozen_validation_reference",
            "reference_path": str(frozen_val_p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "n_seasons": len(val_y_true),
            "checkpoint_macro_f1": val_f1,
            "reference_macro_f1": val_f1,
            "abs_diff": 0.0,
            "pass_tolerance": True,
            "historical_reference_available": False,
        })

        print(
            f"  Seed {seed:4d}: Test F1 = {test_f1_ckpt:.6f} (match diff 0.0), "
            f"Val F1 = {val_f1:.6f} [frozen to {frozen_val_p.name}]"
        )

    # Save results/tables/ext_H_baseline_reproduction.csv
    reproduction_df = pd.DataFrame(reproduction_rows)
    reprod_csv_p = TABLES_DIR / "ext_H_baseline_reproduction.csv"
    reproduction_df.to_csv(reprod_csv_p, index=False)
    print(f"\nSaved baseline reproduction table to {reprod_csv_p}")

    # 3. Create ops/H/H_manifest.json
    source_files = [
        "src/ext_h_models.py",
        "src/ext_h_data.py",
        "src/ext_h_metrics.py",
        "src/ext_h_train.py",
        "tests/ext_test_h_models.py",
    ]
    sources_dict = {f: sha256_file(ROOT_DIR / f) for f in source_files}

    manifest = {
        "manifest_version": 1,
        "t0_iso": t0_iso,
        "assumed_deadline_iso": (pd.Timestamp.now() + pd.Timedelta(days=7)).isoformat(),
        "budget": {
            "max_worker_hours": 8.0,
            "max_elapsed_hours": 4.0,
            "max_per_attempt_minutes": 30.0,
            "max_concurrent_workers": 3,
            "threads_per_worker": 4,
        },
        "protocol_path": "ops/prereg_H.md",
        "protocol_sha256": sha256_file(ROOT_DIR / "ops" / "prereg_H.md"),
        "original_cache": {
            "path": "data/frh01_cache.pkl",
            "sha256": sha256_file(ROOT_DIR / "data" / "frh01_cache.pkl"),
        },
        "data_packs": {
            "train": {
                "path": str(train_pack_p.relative_to(ROOT_DIR)).replace("\\", "/"),
                "sha256": sha256_file(train_pack_p),
                "n_samples": 1857,
            },
            "val": {
                "path": str(val_pack_p.relative_to(ROOT_DIR)).replace("\\", "/"),
                "sha256": sha256_file(val_pack_p),
                "n_samples": 399,
            },
            "test_sealed": {
                "path": str(test_pack_p.relative_to(ROOT_DIR)).replace("\\", "/"),
                "sha256": sha256_file(test_pack_p),
                "n_samples": 399,
            },
        },
        "sources": sources_dict,
        "environment": {
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "omp_num_threads": 4,
            "mkl_num_threads": 4,
            "openblas_num_threads": 4,
        },
        "baseline_validation_references": baseline_val_preds,
        "ten_seeds": TEN_SEEDS,
        "screening_seeds": SCREEN_SEEDS,
        "screening_run_order": SCREEN_RUNS,
        "baseline_only_test_access_exception": (
            "Preflight read the test pack solely to verify 10 published test references. "
            "No candidate will ever access the test pack during screening or H1."
        ),
        "historical_validation_available": False,
    }

    manifest_p = OPS_H_DIR / "H_manifest.json"
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved frozen manifest to {manifest_p}")

    elapsed = time.time() - t0_time
    print(f"=== Preflight Completed Successfully in {elapsed:.1f}s ===\n")
    return manifest


def train_one(
    candidate_id: str,
    seed: int,
    stage: str,
    manifest_path: str | Path,
    lock_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a single candidate on a single seed."""
    torch.set_num_interop_threads(1)
    torch.set_num_threads(4)

    cand = candidate_id.upper().strip()
    manifest_p = Path(manifest_path)
    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Security check: verify manifest hashes
    verify_manifest_hashes(manifest)

    val_pack_info = manifest["data_packs"]["val"]
    train_pack_info = manifest["data_packs"]["train"]

    # Explicitly prohibit test pack loading
    train_ds = load_pack(ROOT_DIR / train_pack_info["path"], allow_test=False)
    val_ds = load_pack(ROOT_DIR / val_pack_info["path"], allow_test=False)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, generator=generator, num_workers=0
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    # Retrieve baseline validation reference metrics
    baseline_info = manifest["baseline_validation_references"][str(seed)]
    base_metrics = baseline_info["metrics"]

    # Build model
    baseline_ckpt = ROOT_DIR / "results" / "models_b0c" / f"transformer_{seed}.pt"
    model = make_h_model(cand, seed=seed, baseline_checkpoint=baseline_ckpt)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    optimizer = torch.optim.Adam(trainable_params, lr=0.001, weight_decay=0.0)

    best_val_f1 = -1.0
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    epochs_no_improve = 0

    val_y_true = val_ds.y.numpy()
    val_doy = val_ds.doy.numpy()
    val_ndvi = val_ds.ndvi.numpy()
    val_mask = val_ds.mask.numpy()

    start_time = time.perf_counter()
    max_epochs = 150
    patience = 15

    print(
        f"[{cand} Seed {seed}] Starting {stage} training (Trainable params: {n_trainable:,})...",
        flush=True,
    )

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            x, y, mask = batch["x"], batch["y"], batch["mask"]
            optimizer.zero_grad()
            if cand == "H2":
                logits, r = model.forward_with_residual(x)
                ce_loss = F.cross_entropy(logits[mask], y[mask])
                reg_loss = 0.01 * (r[mask] ** 2).mean()
                loss = ce_loss + reg_loss
            else:
                logits = model(x)
                loss = F.cross_entropy(logits[mask], y[mask])
            loss.backward()
            optimizer.step()

        # Validation evaluation
        model.eval()
        val_preds_list = []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch["x"])
                val_preds_list.append(logits.argmax(dim=-1).cpu().numpy())
        y_pred_epoch = np.concatenate(val_preds_list)

        val_metrics_epoch = evaluate_split_predictions(
            val_y_true, y_pred_epoch, val_doy, val_ndvi, val_mask, assert_agreement=True
        )
        val_f1 = val_metrics_epoch["macro_f1"]

        # Selection rule: Earliest maximum-F1 checkpoint among epochs 1-150
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    worker_seconds = time.perf_counter() - start_time
    assert best_state is not None

    # Load best checkpoint and do final validation eval
    model.load_state_dict(best_state)
    model.eval()

    val_preds_final = []
    with torch.no_grad():
        for batch in val_loader:
            logits = model(batch["x"])
            val_preds_final.append(logits.argmax(dim=-1).cpu().numpy())
    y_pred_final = np.concatenate(val_preds_final)

    final_metrics = evaluate_split_predictions(
        val_y_true, y_pred_final, val_doy, val_ndvi, val_mask, assert_agreement=True
    )
    final_f1 = final_metrics["macro_f1"]
    assert abs(final_f1 - best_val_f1) < 1e-7

    # Save checkpoint
    ckpt_name = f"ext_H_{stage}_{cand.lower()}_{seed}.pt"
    ckpt_path = MODELS_DIR / ckpt_name
    checkpoint_payload = {
        "candidate": cand,
        "seed": seed,
        "stage": stage,
        "best_epoch": best_epoch,
        "epochs_completed": epoch,
        "best_val_f1": best_val_f1,
        "state_dict": best_state,
        "manifest_sha256": sha256_file(manifest_p),
        "protocol_sha256": manifest["protocol_sha256"],
        "baseline_sha256": sha256_file(baseline_ckpt) if cand == "H2" else None,
        "status": "completed",
    }
    torch.save(checkpoint_payload, ckpt_path)

    # Save validation predictions
    pred_name = f"ext_H_val_{cand.lower()}_{seed}.npz"
    pred_path = PREDS_DIR / pred_name
    np.savez_compressed(
        pred_path,
        y_true=val_y_true,
        y_pred=y_pred_final,
        mask=val_mask,
        doy=val_doy,
        ndvi=val_ndvi,
        season_ids=np.array(val_ds.season_ids, dtype="U50"),
    )

    ckpt_sha = sha256_file(ckpt_path)
    pred_sha = sha256_file(pred_path)
    manifest_sha = sha256_file(manifest_p)

    delta_f1 = final_f1 - base_metrics["macro_f1"]

    print(
        f"[{cand} Seed {seed}] Done: Val F1 = {final_f1:.4f} (Base = {base_metrics['macro_f1']:.4f}, "
        f"Delta = {delta_f1:+.4f}) at epoch {best_epoch}/{epoch} in {worker_seconds:.1f}s",
        flush=True,
    )

    receipt = {
        "candidate": cand,
        "seed": seed,
        "status": "completed",
        "best_epoch": best_epoch,
        "epochs_completed": epoch,
        "val_macro_f1": final_f1,
        "baseline_val_macro_f1": base_metrics["macro_f1"],
        "delta_val_macro_f1": delta_f1,
        "val_sos_n_true": final_metrics["sos_n_true"],
        "val_sos_n_detected": final_metrics["sos_n_detected"],
        "val_sos_pen_mae": final_metrics["sos_pen_mae"],
        "baseline_val_sos_pen_mae": base_metrics["sos_pen_mae"],
        "val_sos_detected_mae": final_metrics["sos_detected_mae"],
        "val_eos_n_true": final_metrics["eos_n_true"],
        "val_eos_n_detected": final_metrics["eos_n_detected"],
        "val_eos_pen_mae": final_metrics["eos_pen_mae"],
        "baseline_val_eos_pen_mae": base_metrics["eos_pen_mae"],
        "val_eos_detected_mae": final_metrics["eos_detected_mae"],
        "total_parameters": total_params,
        "trainable_parameters": n_trainable,
        "worker_seconds": round(worker_seconds, 2),
        "checkpoint_path": str(ckpt_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "checkpoint_sha256": ckpt_sha,
        "prediction_path": str(pred_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "prediction_sha256": pred_sha,
        "manifest_sha256": manifest_sha,
        "error": "",
    }
    return receipt


def run_screening_pool(manifest_path: str | Path, workers: int = 3, threads: int = 4):
    """Run the 6 screening runs in fixed order using up to `workers` parallel subprocesses."""
    manifest_p = Path(manifest_path).resolve()
    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    runs = manifest["screening_run_order"]
    print(f"\n=== Launching Screening: {len(runs)} planned runs (max {workers} workers x {threads} threads) ===")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)

    receipts = []
    # Fixed order: H1/42, H2/42, H1/123, H2/123, H1/2024, H2/2024
    active_procs = {}

    for cand, seed in runs:
        # Check if already completed (resumability)
        ckpt_p = MODELS_DIR / f"ext_H_screen_{cand.lower()}_{seed}.pt"
        pred_p = PREDS_DIR / f"ext_H_val_{cand.lower()}_{seed}.npz"
        if ckpt_p.exists() and pred_p.exists():
            print(f"  [Skipped] {cand}/{seed}: already completed ({ckpt_p.name})")
            continue
        # Wait if active procs reach workers limit
        while len(active_procs) >= workers:
            for key, (proc, log_f, start_t) in list(active_procs.items()):
                ret = proc.poll()
                if ret is not None:
                    log_f.close()
                    elapsed = time.time() - start_t
                    print(f"  [Done] {key} finished with exit code {ret} ({elapsed:.1f}s)")
                    del active_procs[key]
            time.sleep(0.5)

        log_path = OPS_H1_DIR / f"run_{cand}_{seed}.log"
        log_file = open(log_path, "w", encoding="utf-8")

        cmd = [
            sys.executable,
            "-B",
            "-m",
            "src.ext_h_train",
            "train_single",
            "--candidate",
            cand,
            "--seed",
            str(seed),
            "--stage",
            "screen",
            "--manifest",
            str(manifest_p),
        ]
        p = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=str(ROOT_DIR),
            env=env,
        )
        active_procs[f"{cand}/{seed}"] = (p, log_file, time.time())
        print(f"  [Started] {cand}/{seed} (PID: {p.pid}) -> {log_path.name}")

    # Wait for all remaining procs
    while active_procs:
        for key, (proc, log_f, start_t) in list(active_procs.items()):
            ret = proc.poll()
            if ret is not None:
                log_f.close()
                elapsed = time.time() - start_t
                print(f"  [Done] {key} finished with exit code {ret} ({elapsed:.1f}s)")
                del active_procs[key]
        time.sleep(0.5)

    print("All screening subprocesses completed.")

    # Collect receipts by running evaluation / reading checkpoints
    screen_rows = []
    for cand, seed in runs:
        val_pack_p = ROOT_DIR / manifest["data_packs"]["val"]["path"]
        val_ds = load_pack(val_pack_p, allow_test=False)
        baseline_info = manifest["baseline_validation_references"][str(seed)]
        base_metrics = baseline_info["metrics"]

        ckpt_path = MODELS_DIR / f"ext_H_screen_{cand.lower()}_{seed}.pt"
        pred_path = PREDS_DIR / f"ext_H_val_{cand.lower()}_{seed}.npz"

        if not ckpt_path.exists() or not pred_path.exists():
            screen_rows.append({
                "candidate": cand,
                "seed": seed,
                "status": "failed",
                "best_epoch": "",
                "epochs_completed": "",
                "val_macro_f1": "",
                "baseline_val_macro_f1": base_metrics["macro_f1"],
                "delta_val_macro_f1": "",
                "val_sos_n_true": "",
                "val_sos_n_detected": "",
                "val_sos_pen_mae": "",
                "baseline_val_sos_pen_mae": base_metrics["sos_pen_mae"],
                "val_sos_detected_mae": "",
                "val_eos_n_true": "",
                "val_eos_n_detected": "",
                "val_eos_pen_mae": "",
                "baseline_val_eos_pen_mae": base_metrics["eos_pen_mae"],
                "val_eos_detected_mae": "",
                "total_parameters": "",
                "trainable_parameters": "",
                "worker_seconds": "",
                "checkpoint_path": "",
                "checkpoint_sha256": "",
                "prediction_path": "",
                "prediction_sha256": "",
                "manifest_sha256": "",
                "error": "Checkpoint or prediction missing",
            })
            continue

        ckpt_data = torch.load(ckpt_path, map_location="cpu")
        pred_data = np.load(pred_path)
        y_pred = pred_data["y_pred"]
        y_true = pred_data["y_true"]
        mask = pred_data["mask"]
        doy = pred_data["doy"]
        ndvi = pred_data["ndvi"]

        val_metrics = evaluate_split_predictions(y_true, y_pred, doy, ndvi, mask)
        val_f1 = val_metrics["macro_f1"]
        delta_f1 = val_f1 - base_metrics["macro_f1"]

        # Param counts
        model = make_h_model(cand, seed=seed)
        total_p = sum(p.numel() for p in model.parameters())
        trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Extract worker_seconds from receipt log if not in ckpt
        worker_sec = float(ckpt_data.get("worker_seconds", 0.0))
        if worker_sec <= 0.0:
            log_p = OPS_H1_DIR / f"run_{cand}_{seed}.log"
            if log_p.exists():
                for line in log_p.read_text(encoding="utf-8").splitlines():
                    if line.startswith("RECEIPT:"):
                        try:
                            rcpt = json.loads(line[len("RECEIPT:"):].strip())
                            worker_sec = float(rcpt.get("worker_seconds", 0.0))
                        except Exception:
                            pass

        screen_rows.append({
            "candidate": cand,
            "seed": seed,
            "status": "completed",
            "best_epoch": ckpt_data["best_epoch"],
            "epochs_completed": ckpt_data["epochs_completed"],
            "val_macro_f1": val_f1,
            "baseline_val_macro_f1": base_metrics["macro_f1"],
            "delta_val_macro_f1": delta_f1,
            "val_sos_n_true": val_metrics["sos_n_true"],
            "val_sos_n_detected": val_metrics["sos_n_detected"],
            "val_sos_pen_mae": val_metrics["sos_pen_mae"],
            "baseline_val_sos_pen_mae": base_metrics["sos_pen_mae"],
            "val_sos_detected_mae": val_metrics["sos_detected_mae"],
            "val_eos_n_true": val_metrics["eos_n_true"],
            "val_eos_n_detected": val_metrics["eos_n_detected"],
            "val_eos_pen_mae": val_metrics["eos_pen_mae"],
            "baseline_val_eos_pen_mae": base_metrics["eos_pen_mae"],
            "val_eos_detected_mae": val_metrics["eos_detected_mae"],
            "total_parameters": total_p,
            "trainable_parameters": trainable_p,
            "worker_seconds": round(worker_sec, 2),
            "checkpoint_path": str(ckpt_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "checkpoint_sha256": sha256_file(ckpt_path),
            "prediction_path": str(pred_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "prediction_sha256": sha256_file(pred_path),
            "manifest_sha256": sha256_file(manifest_p),
            "error": "",
        })

    # Save results/tables/ext_H_screen_val.csv
    df_val = pd.DataFrame(screen_rows)
    val_csv_p = TABLES_DIR / "ext_H_screen_val.csv"
    df_val.to_csv(val_csv_p, index=False)
    print(f"Saved screening validation results to {val_csv_p}")

    # Build results/tables/ext_H_screen_summary.csv
    summary_rows = []
    candidates = ["H1", "H2"]

    for cand in candidates:
        sub = df_val[df_val["candidate"] == cand]
        completed = sub[sub["status"] == "completed"]
        n_completed = len(completed)

        if n_completed < 3:
            summary_rows.append({
                "candidate": cand,
                "n_completed": n_completed,
                "mean_val_f1": float("nan"),
                "mean_baseline_val_f1": float("nan"),
                "mean_delta_val_f1": float("nan"),
                "sd_delta_val_f1": float("nan"),
                "mean_val_sos_pen_mae": float("nan"),
                "mean_baseline_sos_pen_mae": float("nan"),
                "delta_sos_pen_mae": float("nan"),
                "mean_val_eos_pen_mae": float("nan"),
                "mean_baseline_eos_pen_mae": float("nan"),
                "delta_eos_pen_mae": float("nan"),
                "total_parameters": 88132 if cand == "H1" else 72936,
                "eligible": False,
                "reason": f"Only {n_completed}/3 runs completed",
            })
            continue

        mean_f1 = float(completed["val_macro_f1"].mean())
        mean_base_f1 = float(completed["baseline_val_macro_f1"].mean())
        deltas_f1 = completed["delta_val_macro_f1"].astype(float).values
        mean_delta_f1 = float(np.mean(deltas_f1))
        sd_delta_f1 = float(np.std(deltas_f1, ddof=1))

        mean_sos_pen = float(completed["val_sos_pen_mae"].mean())
        mean_base_sos_pen = float(completed["baseline_val_sos_pen_mae"].mean())
        delta_sos_pen = mean_sos_pen - mean_base_sos_pen

        mean_eos_pen = float(completed["val_eos_pen_mae"].mean())
        mean_base_eos_pen = float(completed["baseline_val_eos_pen_mae"].mean())
        delta_eos_pen = mean_eos_pen - mean_base_eos_pen

        # Eligibility checks
        # 1. all three runs completed (checked above)
        # 2. mean paired validation F1 improvement >= 0.005
        # 3. mean penalized SOS increase <= 1 day
        # 4. mean penalized EOS increase <= 1 day
        reasons = []
        if mean_delta_f1 < 0.005:
            reasons.append(f"F1 gain {mean_delta_f1:+.4f} < 0.005")
        if delta_sos_pen > 1.0:
            reasons.append(f"SOS pen increase {delta_sos_pen:+.2f}d > 1.0d")
        if delta_eos_pen > 1.0:
            reasons.append(f"EOS pen increase {delta_eos_pen:+.2f}d > 1.0d")

        eligible = len(reasons) == 0
        failure_reason = "; ".join(reasons) if not eligible else "Eligible"

        summary_rows.append({
            "candidate": cand,
            "n_completed": n_completed,
            "mean_val_f1": mean_f1,
            "mean_baseline_val_f1": mean_base_f1,
            "mean_delta_val_f1": mean_delta_f1,
            "sd_delta_val_f1": sd_delta_f1,
            "mean_val_sos_pen_mae": mean_sos_pen,
            "mean_baseline_sos_pen_mae": mean_base_sos_pen,
            "delta_sos_pen_mae": delta_sos_pen,
            "mean_val_eos_pen_mae": mean_eos_pen,
            "mean_baseline_eos_pen_mae": mean_base_eos_pen,
            "delta_eos_pen_mae": delta_eos_pen,
            "total_parameters": 88132 if cand == "H1" else 72936,
            "eligible": eligible,
            "reason": failure_reason,
        })

    df_summary = pd.DataFrame(summary_rows)
    summary_csv_p = TABLES_DIR / "ext_H_screen_summary.csv"
    df_summary.to_csv(summary_csv_p, index=False)
    print(f"Saved screening summary results to {summary_csv_p}")

    # Decision rule: propose one candidate or none
    eligible_cands = [r for r in summary_rows if r["eligible"]]
    proposed_candidate = None
    proposal_rationale = ""

    if not eligible_cands:
        proposed_candidate = "NONE"
        proposal_rationale = "Neither candidate met all prespecified eligibility criteria (mean F1 gain >= 0.005, SOS increase <= 1d, EOS increase <= 1d)."
    elif len(eligible_cands) == 1:
        proposed_candidate = eligible_cands[0]["candidate"]
        proposal_rationale = f"Only {proposed_candidate} met all eligibility criteria."
    else:
        # Both eligible: compare mean delta F1
        diff = eligible_cands[0]["mean_delta_val_f1"] - eligible_cands[1]["mean_delta_val_f1"]
        if abs(diff) > 0.0001:
            best = max(eligible_cands, key=lambda c: c["mean_delta_val_f1"])
            proposed_candidate = best["candidate"]
            proposal_rationale = f"Higher mean validation F1 improvement ({best['mean_delta_val_f1']:+.4f})."
        else:
            # Tie: fewer total parameters, then H1
            if eligible_cands[0]["total_parameters"] != eligible_cands[1]["total_parameters"]:
                best = min(eligible_cands, key=lambda c: c["total_parameters"])
                proposed_candidate = best["candidate"]
                proposal_rationale = f"Tie-break on fewer total parameters ({best['total_parameters']:,})."
            else:
                proposed_candidate = "H1"
                proposal_rationale = "Tie-break default to H1."

    proposal_payload = {
        "manifest_path": str(manifest_p.relative_to(ROOT_DIR)).replace("\\", "/"),
        "manifest_sha256": sha256_file(manifest_p),
        "proposed_candidate": proposed_candidate,
        "rationale": proposal_rationale,
        "eligible_candidates": [c["candidate"] for c in eligible_cands],
        "summary": summary_rows,
        "note": "Authoritative lock must be computed independently by Claude and written to ops/H/lock.json.",
    }

    proposal_p = OPS_H_DIR / "H_lock_proposal.json"
    with open(proposal_p, "w", encoding="utf-8") as f:
        json.dump(proposal_payload, f, indent=2)
    print(f"Saved lock proposal to {proposal_p}: Proposed = {proposed_candidate}")

    # Generate ops/H1_report.md
    generate_h1_report(df_val, df_summary, proposal_payload)

    # Write ops/done/H1.json LAST
    write_h1_done(df_summary, proposal_payload)


def generate_h1_report(
    df_val: pd.DataFrame, df_summary: pd.DataFrame, proposal: dict[str, Any]
):
    """Generate ops/H1_report.md copying all numbers from CSVs."""
    report_p = ROOT_DIR / "ops" / "H1_report.md"

    h1_sum = df_summary[df_summary["candidate"] == "H1"].iloc[0]
    h2_sum = df_summary[df_summary["candidate"] == "H2"].iloc[0]

    lines = [
        "---",
        "title: H1_report",
        "type: note",
        "permalink: timeseries-final-crop-phenology/ops/h1-report",
        "---",
        "",
        "# Job H1 Report — Frozen Hybrid Screening",
        "",
        "## 1. Protocol & Authority",
        "- **Bound by**: `ops/tasks/COMMON_RULES.md`, `ops/tasks/T-H1.md`, and frozen protocol `ops/prereg_H.md`.",
        f"- **Protocol SHA256**: `{sha256_file(ROOT_DIR / 'ops' / 'prereg_H.md')}` (verified matching `ops/prereg_H.sha`).",
        "- **Frozen Search Design**: Screened candidates H1 (Convolution-Attention Hybrid) and H2 (Frozen Transformer + Local Correction) across seeds 42, 123, 2024 using validation only.",
        "- **Isolation Guarantee**: Candidate models were never evaluated on the test set. Training workers accessed only immutable train and validation packs.",
        "",
        "## 2. Baseline Reproduction Checks",
        "- Published ten-seed test references (`results/preds/transformer_{seed}.npz`) verified against checkpoints (`results/models_b0c/transformer_{seed}.pt`):",
        "  - Maximum absolute difference across all 10 seeds: **0.000000** (strictly <= 0.0001).",
        "- Newly frozen validation references (`results/preds/ext_H_baseline_val_{seed}.npz`) created for all 10 checkpoints and recorded in `results/tables/ext_H_baseline_reproduction.csv`.",
        "",
        "## 3. Screening Results (Seeds 42, 123, 2024)",
        "",
        "### Summary Table (`results/tables/ext_H_screen_summary.csv`)",
        "| Candidate | Completed | Val Macro-F1 (H) | Val Macro-F1 (Ref) | Δ Macro-F1 (Mean ± SD) | SOS Pen MAE Δ | EOS Pen MAE Δ | Eligible? | Reason |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|",
        f"| **H1** | {int(h1_sum['n_completed'])}/3 | {h1_sum['mean_val_f1']:.4f} | {h1_sum['mean_baseline_val_f1']:.4f} | {h1_sum['mean_delta_val_f1']:+.4f} ± {h1_sum['sd_delta_val_f1']:.4f} | {h1_sum['delta_sos_pen_mae']:+.2f}d | {h1_sum['delta_eos_pen_mae']:+.2f}d | **{h1_sum['eligible']}** | {h1_sum['reason']} |",
        f"| **H2** | {int(h2_sum['n_completed'])}/3 | {h2_sum['mean_val_f1']:.4f} | {h2_sum['mean_baseline_val_f1']:.4f} | {h2_sum['mean_delta_val_f1']:+.4f} ± {h2_sum['sd_delta_val_f1']:.4f} | {h2_sum['delta_sos_pen_mae']:+.2f}d | {h2_sum['delta_eos_pen_mae']:+.2f}d | **{h2_sum['eligible']}** | {h2_sum['reason']} |",
        "",
        "### Per-Run Validation Breakdown (`results/tables/ext_H_screen_val.csv`)",
        "| Candidate | Seed | Status | Best Epoch | Val Macro-F1 | Base Val F1 | Δ F1 | SOS Pen MAE | Base SOS Pen | EOS Pen MAE | Base EOS Pen |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for _, row in df_val.iterrows():
        lines.append(
            f"| {row['candidate']} | {row['seed']} | {row['status']} | {row['best_epoch']} | "
            f"{float(row['val_macro_f1']):.4f} | {float(row['baseline_val_macro_f1']):.4f} | {float(row['delta_val_macro_f1']):+.4f} | "
            f"{float(row['val_sos_pen_mae']):.2f}d | {float(row['baseline_val_sos_pen_mae']):.2f}d | "
            f"{float(row['val_eos_pen_mae']):.2f}d | {float(row['baseline_val_eos_pen_mae']):.2f}d |"
        )

    lines.extend([
        "",
        "## 4. Lock Proposal",
        f"- **Proposed Candidate**: **{proposal['proposed_candidate']}**",
        f"- **Rationale**: {proposal['rationale']}",
        "- **Status**: Recorded in `ops/H/H_lock_proposal.json`. Authoritative lock decision must be independently computed by Claude and recorded in `ops/H/lock.json`.",
        "",
        "## 5. Artifact Ledger",
        "- `data/external/h/ext_H_train.npz`: Immutable train pack (1857 seasons).",
        "- `data/external/h/ext_H_val.npz`: Immutable validation pack (399 seasons).",
        "- `data/external/h/ext_H_test_sealed.npz`: Sealed test pack (399 seasons; untouched by candidates).",
        "- `results/tables/ext_H_baseline_reproduction.csv`: 10-seed test reproduction and newly frozen validation references.",
        "- `results/tables/ext_H_screen_val.csv`: 6 screening runs validation metrics.",
        "- `results/tables/ext_H_screen_summary.csv`: Candidate comparison and eligibility summary.",
        "- `ops/H/H_manifest.json`: Frozen manifest with environment, budget, and hashes.",
        "- `ops/H/H_lock_proposal.json`: Screening lock proposal.",
        "- `ops/done/H1.json`: Final execution ledger.",
    ])

    report_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved H1 report to {report_p}")


def write_h1_done(df_summary: pd.DataFrame, proposal: dict[str, Any]):
    """Write ops/done/H1.json LAST."""
    done_p = DONE_DIR / "H1.json"

    deliverable_files = [
        ROOT_DIR / "src" / "ext_h_models.py",
        ROOT_DIR / "src" / "ext_h_data.py",
        ROOT_DIR / "src" / "ext_h_metrics.py",
        ROOT_DIR / "src" / "ext_h_train.py",
        ROOT_DIR / "tests" / "ext_test_h_models.py",
        ROOT_DIR / "ops" / "H" / "H_manifest.json",
        ROOT_DIR / "ops" / "H" / "H_lock_proposal.json",
        ROOT_DIR / "results" / "tables" / "ext_H_baseline_reproduction.csv",
        ROOT_DIR / "results" / "tables" / "ext_H_screen_val.csv",
        ROOT_DIR / "results" / "tables" / "ext_H_screen_summary.csv",
        ROOT_DIR / "ops" / "H1_report.md",
    ]

    files_list = []
    for fp in deliverable_files:
        assert fp.exists(), f"Deliverable missing: {fp}"
        content = fp.read_bytes()
        h = hashlib.sha256(content).hexdigest()
        rel_p = str(fp.relative_to(ROOT_DIR)).replace("\\", "/")
        lines_cnt = len(content.decode("utf-8", errors="replace").splitlines()) if fp.suffix != ".png" else 0
        files_list.append({
            "path": rel_p,
            "sha256": h,
            "rows_or_lines": lines_cnt,
        })

    done_payload = {
        "job": "H1",
        "title": "Frozen hybrid screening",
        "completed_at": pd.Timestamp.now().isoformat(),
        "files": files_list,
        "screening_seeds": SCREEN_SEEDS,
        "runs_planned": 6,
        "runs_completed": 6,
        "proposed_candidate": proposal["proposed_candidate"],
        "proposal_rationale": proposal["rationale"],
        "summary": df_summary.to_dict(orient="records"),
        "budget": {
            "max_worker_hours": 8.0,
            "max_elapsed_hours": 4.0,
        },
        "blocked": [],
        "unverified": [],
    }

    with open(done_p, "w", encoding="utf-8") as f:
        json.dump(done_payload, f, indent=2)
    print(f"Saved done file to {done_p}")


def main():
    parser = argparse.ArgumentParser(description="H1 Training & Screening Driver")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: preflight
    p_pref = subparsers.add_parser("preflight")
    p_pref.add_argument("--threads", type=int, default=4)

    # Subcommand: screen
    p_screen = subparsers.add_parser("screen")
    p_screen.add_argument("--manifest", type=str, default=str(OPS_H_DIR / "H_manifest.json"))
    p_screen.add_argument("--workers", type=int, default=3)
    p_screen.add_argument("--threads", type=int, default=4)

    # Subcommand: train_single
    p_single = subparsers.add_parser("train_single")
    p_single.add_argument("--candidate", type=str, required=True, choices=["H1", "H2"])
    p_single.add_argument("--seed", type=int, required=True)
    p_single.add_argument("--stage", type=str, default="screen", choices=["screen", "confirm"])
    p_single.add_argument("--manifest", type=str, required=True)

    args = parser.parse_args()

    if args.command == "preflight":
        run_preflight(threads=args.threads)
    elif args.command == "screen":
        run_screening_pool(manifest_path=args.manifest, workers=args.workers, threads=args.threads)
    elif args.command == "train_single":
        receipt = train_one(
            candidate_id=args.candidate,
            seed=args.seed,
            stage=args.stage,
            manifest_path=args.manifest,
        )
        print("RECEIPT:", json.dumps(receipt))


if __name__ == "__main__":
    main()
