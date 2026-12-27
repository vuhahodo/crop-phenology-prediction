"""Step 1A of prereg_F1 — Seed ensemble and seed-level contrast (no training).

Implements per prereg_F1 §1A and T-F1:
1. Reproduction gate: per-seed test macro-F1 recomputed from checkpoints must equal
   results/tables/b0d_ablation_metrics_per_seed.csv within 1e-6; means/SDs must round
   to 0.9060/0.0089 (Transformer) and 0.8992/0.0187 (CBA-PhenoNet).
2. For each model, on validation and test (exploratory):
   - Mean single-seed F1
   - Logit-averaged ensemble F1 over 10 seeds
   - Probability-averaged ensemble F1 over 10 seeds
3. Parcel bootstrap (B = 10,000, np.random.default_rng(0), resample 399 parcels):
   - 95% CI for ensemble minus mean single-seed F1, per model
   - 95% CI for ensemble(Transformer) minus ensemble(CBA-PhenoNet)
4. Seed-level paired difference d_s = F1(CBA, s) - F1(Transformer, s), N = 10:
   - mean, sample SD, t-based 90% and 95% CIs
   - smallest symmetric margin delta* = |mean| + t(0.95, 9) * SE for TOST at alpha = 0.05
5. Saves logits and prediction arrays to results/preds/ext_F1_*.npz.
6. Writes results/tables/ext_F1_ensemble_and_ci.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import torch
from torch.utils.data import DataLoader

from src.data.dataset import NDVISequenceDataset
from src.ext_h2_metrics import compute_pooled_macro_f1
from src.models.cba_phenonet import CBAPhenoNet
from src.models.transformer import NDVITransformer
from src.train import load_records

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "results" / "models_b0c"
PREDS_DIR = ROOT_DIR / "results" / "preds"
TABLES_DIR = ROOT_DIR / "results" / "tables"
REF_CSV_PATH = ROOT_DIR / "results" / "tables" / "b0d_ablation_metrics_per_seed.csv"

SEEDS = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
MODELS = ["transformer", "cba_phenonet"]


def get_model_instance(name: str) -> torch.nn.Module:
    """Instantiate model with 3 input channels."""
    if name == "transformer":
        return NDVITransformer(in_channels=3)
    elif name == "cba_phenonet":
        return CBAPhenoNet(in_channels=3)
    raise ValueError(f"Unknown model name: {name}")


def run_reproduction_gate() -> dict[str, Any]:
    """Verify checkpoints match published test metrics within 1e-6."""
    ref_df = pd.read_csv(REF_CSV_PATH)
    test_records = load_records("test")
    test_ds = NDVISequenceDataset(test_records, max_len=73)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    gate_results = {}
    for model_name in MODELS:
        f1_list = []
        for s in SEEDS:
            model = get_model_instance(model_name)
            ckpt = MODELS_DIR / f"{model_name}_{s}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()

            preds, trues, masks = [], [], []
            with torch.no_grad():
                for b in test_loader:
                    logits = model(b["x"])
                    preds.append(logits.argmax(dim=-1).numpy())
                    trues.append(b["y"].numpy())
                    masks.append(b["mask"].numpy())

            yp = np.concatenate(preds)
            yt = np.concatenate(trues)
            mask = np.concatenate(masks)

            f1 = compute_pooled_macro_f1(yt, yp, mask)
            f1_list.append(f1)

            ref_row = ref_df[(ref_df["config"] == model_name) & (ref_df["seed"] == s)].iloc[0]
            ref_f1 = float(ref_row["macro_f1"])
            diff = abs(f1 - ref_f1)
            if diff >= 1e-6:
                raise ValueError(
                    f"Reproduction gate failed for {model_name} seed {s}: "
                    f"computed={f1:.8f}, ref={ref_f1:.8f}, diff={diff:.2e}"
                )

        mean_f1 = float(np.mean(f1_list))
        sd_f1 = float(np.std(f1_list, ddof=1))
        gate_results[model_name] = {
            "per_seed_f1": f1_list,
            "mean": mean_f1,
            "sd": sd_f1,
            "mean_round": round(mean_f1, 4),
            "sd_round": round(sd_f1, 4),
        }

    # Verify rounding
    tf_m, tf_s = gate_results["transformer"]["mean_round"], gate_results["transformer"]["sd_round"]
    cba_m, cba_s = gate_results["cba_phenonet"]["mean_round"], gate_results["cba_phenonet"]["sd_round"]

    if (tf_m, tf_s) != (0.9060, 0.0089):
        raise ValueError(f"Transformer stats do not round to 0.9060/0.0089: got {tf_m}/{tf_s}")
    if (cba_m, cba_s) != (0.8992, 0.0187):
        raise ValueError(f"CBA-PhenoNet stats do not round to 0.8992/0.0187: got {cba_m}/{cba_s}")

    return gate_results


def collect_split_data(split: str) -> tuple[DataLoader, dict[str, np.ndarray]]:
    """Load dataset for a split and return loader and metadata."""
    records = load_records(split)
    ds = NDVISequenceDataset(records, max_len=73)
    loader = DataLoader(ds, batch_size=64, shuffle=False)

    trues, doys, ndvis, masks, ids = [], [], [], [], []
    for b in loader:
        trues.append(b["y"].numpy())
        doys.append(b["doy"].numpy())
        ndvis.append(b["ndvi"].numpy())
        masks.append(b["mask"].numpy())
        ids.extend(b["season_id"])

    meta = {
        "y_true": np.concatenate(trues),
        "doy": np.concatenate(doys),
        "ndvi": np.concatenate(ndvis),
        "mask": np.concatenate(masks),
        "season_ids": np.array(ids),
    }
    return loader, meta


def compute_model_logits(
    model_name: str,
    loader: DataLoader,
    seeds: list[int] = SEEDS,
) -> np.ndarray:
    """Compute logits across all seeds. Returns array of shape (S, N, T, C)."""
    seed_logits = []
    for s in seeds:
        model = get_model_instance(model_name)
        ckpt = MODELS_DIR / f"{model_name}_{s}.pt"
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()

        batch_logits = []
        with torch.no_grad():
            for b in loader:
                logits = model(b["x"])
                batch_logits.append(logits.numpy())
        seed_logits.append(np.concatenate(batch_logits, axis=0))

    return np.stack(seed_logits, axis=0)  # (S, N, T, C)


def compute_parcel_bootstrap(
    y_true: np.ndarray,
    mask: np.ndarray,
    tf_logits: np.ndarray,
    cba_logits: np.ndarray,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Parcel bootstrap resampling over parcels with replacement.

    Computes:
    - 95% CI for logit-ensemble minus mean single-seed F1 (Transformer)
    - 95% CI for prob-ensemble minus mean single-seed F1 (Transformer)
    - 95% CI for logit-ensemble minus mean single-seed F1 (CBA)
    - 95% CI for prob-ensemble minus mean single-seed F1 (CBA)
    - 95% CI for ensemble(Transformer) minus ensemble(CBA) [logit-based and prob-based]
    """
    rng = np.random.default_rng(seed)
    N = len(y_true)
    assert N == 399

    def softmax(x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    tf_probs = softmax(tf_logits)
    cba_probs = softmax(cba_logits)

    tf_ens_logit = np.mean(tf_logits, axis=0).argmax(axis=-1)
    tf_ens_prob = np.mean(tf_probs, axis=0).argmax(axis=-1)
    cba_ens_logit = np.mean(cba_logits, axis=0).argmax(axis=-1)
    cba_ens_prob = np.mean(cba_probs, axis=0).argmax(axis=-1)

    tf_single_preds = tf_logits.argmax(axis=-1)  # (S, N, T)
    cba_single_preds = cba_logits.argmax(axis=-1)  # (S, N, T)

    diff_tf_logit_single = np.empty(n_boot, dtype=np.float64)
    diff_tf_prob_single = np.empty(n_boot, dtype=np.float64)
    diff_cba_logit_single = np.empty(n_boot, dtype=np.float64)
    diff_cba_prob_single = np.empty(n_boot, dtype=np.float64)
    diff_tf_cba_ens_logit = np.empty(n_boot, dtype=np.float64)
    diff_tf_cba_ens_prob = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.choice(N, size=N, replace=True)

        boot_true = y_true[idx]
        boot_mask = mask[idx]

        bm = boot_mask.astype(bool)
        yt_v = boot_true[bm]

        f1_tf_ens_l = compute_pooled_macro_f1(yt_v, tf_ens_logit[idx][bm])
        f1_tf_ens_p = compute_pooled_macro_f1(yt_v, tf_ens_prob[idx][bm])

        f1_cba_ens_l = compute_pooled_macro_f1(yt_v, cba_ens_logit[idx][bm])
        f1_cba_ens_p = compute_pooled_macro_f1(yt_v, cba_ens_prob[idx][bm])

        f1_tf_singles = [
            compute_pooled_macro_f1(yt_v, tf_single_preds[s][idx][bm]) for s in range(len(SEEDS))
        ]
        f1_cba_singles = [
            compute_pooled_macro_f1(yt_v, cba_single_preds[s][idx][bm]) for s in range(len(SEEDS))
        ]

        mean_tf_single = np.mean(f1_tf_singles)
        mean_cba_single = np.mean(f1_cba_singles)

        diff_tf_logit_single[b] = f1_tf_ens_l - mean_tf_single
        diff_tf_prob_single[b] = f1_tf_ens_p - mean_tf_single
        diff_cba_logit_single[b] = f1_cba_ens_l - mean_cba_single
        diff_cba_prob_single[b] = f1_cba_ens_p - mean_cba_single

        diff_tf_cba_ens_logit[b] = f1_tf_ens_l - f1_cba_ens_l
        diff_tf_cba_ens_prob[b] = f1_tf_ens_p - f1_cba_ens_p

    def get_ci(arr: np.ndarray) -> tuple[float, float]:
        low = float(np.percentile(arr, 2.5))
        high = float(np.percentile(arr, 97.5))
        return low, high

    return {
        "tf_gain_logit": get_ci(diff_tf_logit_single),
        "tf_gain_prob": get_ci(diff_tf_prob_single),
        "cba_gain_logit": get_ci(diff_cba_logit_single),
        "cba_gain_prob": get_ci(diff_cba_prob_single),
        "tf_minus_cba_ens_logit": get_ci(diff_tf_cba_ens_logit),
        "tf_minus_cba_ens_prob": get_ci(diff_tf_cba_ens_prob),
    }


def compute_seed_paired_contrast(
    tf_f1_list: list[float],
    cba_f1_list: list[float],
) -> dict[str, float]:
    """Compute seed-level paired difference d_s = F1(CBA, s) - F1(Transformer, s)."""
    assert len(tf_f1_list) == len(cba_f1_list) == 10
    d = np.array(cba_f1_list) - np.array(tf_f1_list)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se_d = float(sd_d / np.sqrt(len(d)))

    df = len(d) - 1
    t_90 = float(stats.t.ppf(0.95, df=df))
    t_95 = float(stats.t.ppf(0.975, df=df))

    ci90_low = float(mean_d - t_90 * se_d)
    ci90_high = float(mean_d + t_90 * se_d)
    ci95_low = float(mean_d - t_95 * se_d)
    ci95_high = float(mean_d + t_95 * se_d)

    delta_star = float(abs(mean_d) + t_90 * se_d)

    return {
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "t_crit_90": t_90,
        "t_crit_95": t_95,
        "ci90_low": ci90_low,
        "ci90_high": ci90_high,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "delta_star": delta_star,
    }


def run_f1_step_1a() -> dict[str, Any]:
    """Execute Step 1A pipeline: reproduction gate, evaluation, bootstrap, arrays, table."""
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Running reproduction gate...")
    gate_results = run_reproduction_gate()
    print("Reproduction gate PASSED:")
    print(f"  Transformer: {gate_results['transformer']['mean']:.4f} ± {gate_results['transformer']['sd']:.4f}")
    print(f"  CBA-PhenoNet: {gate_results['cba_phenonet']['mean']:.4f} ± {gate_results['cba_phenonet']['sd']:.4f}")

    def softmax(x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    summary_records = []
    split_results = {}

    for split in ["val", "test"]:
        is_exploratory = (split == "test")
        print(f"\nProcessing split: {split} (exploratory={is_exploratory})...")
        loader, meta = collect_split_data(split)
        y_true = meta["y_true"]
        mask = meta["mask"]
        valid_m = mask.astype(bool)
        yt_v = y_true[valid_m]

        print(f"  Computing logits for Transformer...")
        tf_logits = compute_model_logits("transformer", loader)
        print(f"  Computing logits for CBA-PhenoNet...")
        cba_logits = compute_model_logits("cba_phenonet", loader)

        # Save individual seed arrays
        for s_idx, s in enumerate(SEEDS):
            # Transformer
            tf_pred_s = tf_logits[s_idx].argmax(axis=-1)
            np.savez_compressed(
                PREDS_DIR / f"ext_F1_transformer_{s}_{split}.npz",
                logits=tf_logits[s_idx].astype(np.float32),
                y_pred=tf_pred_s.astype(np.int64),
                y_true=y_true.astype(np.int64),
                mask=mask.astype(bool),
                doy=meta["doy"].astype(np.int64),
                ndvi=meta["ndvi"].astype(np.float32),
                season_ids=meta["season_ids"],
            )
            # CBA
            cba_pred_s = cba_logits[s_idx].argmax(axis=-1)
            np.savez_compressed(
                PREDS_DIR / f"ext_F1_cba_phenonet_{s}_{split}.npz",
                logits=cba_logits[s_idx].astype(np.float32),
                y_pred=cba_pred_s.astype(np.int64),
                y_true=y_true.astype(np.int64),
                mask=mask.astype(bool),
                doy=meta["doy"].astype(np.int64),
                ndvi=meta["ndvi"].astype(np.float32),
                season_ids=meta["season_ids"],
            )

        # Ensemble predictions
        tf_probs = softmax(tf_logits)
        cba_probs = softmax(cba_logits)

        tf_ens_logit = np.mean(tf_logits, axis=0).argmax(axis=-1)
        tf_ens_prob = np.mean(tf_probs, axis=0).argmax(axis=-1)
        cba_ens_logit = np.mean(cba_logits, axis=0).argmax(axis=-1)
        cba_ens_prob = np.mean(cba_probs, axis=0).argmax(axis=-1)

        # Save ensemble npz
        np.savez_compressed(
            PREDS_DIR / f"ext_F1_transformer_ensemble_{split}.npz",
            y_pred_logit_avg=tf_ens_logit.astype(np.int64),
            y_pred_prob_avg=tf_ens_prob.astype(np.int64),
            y_true=y_true.astype(np.int64),
            mask=mask.astype(bool),
            season_ids=meta["season_ids"],
        )
        np.savez_compressed(
            PREDS_DIR / f"ext_F1_cba_phenonet_ensemble_{split}.npz",
            y_pred_logit_avg=cba_ens_logit.astype(np.int64),
            y_pred_prob_avg=cba_ens_prob.astype(np.int64),
            y_true=y_true.astype(np.int64),
            mask=mask.astype(bool),
            season_ids=meta["season_ids"],
        )

        # Single seed F1s
        tf_single_f1s = [
            compute_pooled_macro_f1(yt_v, tf_logits[s_idx].argmax(axis=-1)[valid_m])
            for s_idx in range(len(SEEDS))
        ]
        cba_single_f1s = [
            compute_pooled_macro_f1(yt_v, cba_logits[s_idx].argmax(axis=-1)[valid_m])
            for s_idx in range(len(SEEDS))
        ]

        mean_tf_single = float(np.mean(tf_single_f1s))
        sd_tf_single = float(np.std(tf_single_f1s, ddof=1))
        f1_tf_ens_l = compute_pooled_macro_f1(yt_v, tf_ens_logit[valid_m])
        f1_tf_ens_p = compute_pooled_macro_f1(yt_v, tf_ens_prob[valid_m])

        mean_cba_single = float(np.mean(cba_single_f1s))
        sd_cba_single = float(np.std(cba_single_f1s, ddof=1))
        f1_cba_ens_l = compute_pooled_macro_f1(yt_v, cba_ens_logit[valid_m])
        f1_cba_ens_p = compute_pooled_macro_f1(yt_v, cba_ens_prob[valid_m])

        print(f"  Transformer: single={mean_tf_single:.4f}±{sd_tf_single:.4f}, ens_logit={f1_tf_ens_l:.4f}, ens_prob={f1_tf_ens_p:.4f}")
        print(f"  CBA: single={mean_cba_single:.4f}±{sd_cba_single:.4f}, ens_logit={f1_cba_ens_l:.4f}, ens_prob={f1_cba_ens_p:.4f}")

        # Parcel bootstrap
        print(f"  Running parcel bootstrap (B=10,000)...")
        boot_cis = compute_parcel_bootstrap(y_true, mask, tf_logits, cba_logits, n_boot=10000, seed=0)

        # Seed paired contrast
        contrast = compute_seed_paired_contrast(tf_single_f1s, cba_single_f1s)
        print(f"  Paired diff (CBA - T): mean={contrast['mean_diff']:+.4f}, SD={contrast['sd_diff']:.4f}, 90%CI=[{contrast['ci90_low']:+.4f}, {contrast['ci90_high']:+.4f}], delta*={contrast['delta_star']:.4f}")

        split_results[split] = {
            "tf_single_f1s": tf_single_f1s,
            "cba_single_f1s": cba_single_f1s,
            "mean_tf_single": mean_tf_single,
            "sd_tf_single": sd_tf_single,
            "f1_tf_ens_l": f1_tf_ens_l,
            "f1_tf_ens_p": f1_tf_ens_p,
            "mean_cba_single": mean_cba_single,
            "sd_cba_single": sd_cba_single,
            "f1_cba_ens_l": f1_cba_ens_l,
            "f1_cba_ens_p": f1_cba_ens_p,
            "boot_cis": boot_cis,
            "contrast": contrast,
        }

        # Format records for CSV
        summary_records.append({
            "split": split,
            "model": "transformer",
            "is_exploratory": is_exploratory,
            "mean_single_seed_f1": mean_tf_single,
            "sd_single_seed_f1": sd_tf_single,
            "logit_ens_f1": f1_tf_ens_l,
            "prob_ens_f1": f1_tf_ens_p,
            "ens_gain_logit": f1_tf_ens_l - mean_tf_single,
            "ens_gain_prob": f1_tf_ens_p - mean_tf_single,
            "boot_ci95_gain_logit_low": boot_cis["tf_gain_logit"][0],
            "boot_ci95_gain_logit_high": boot_cis["tf_gain_logit"][1],
            "boot_ci95_gain_prob_low": boot_cis["tf_gain_prob"][0],
            "boot_ci95_gain_prob_high": boot_cis["tf_gain_prob"][1],
            "contrast_mean_cba_minus_tf": contrast["mean_diff"],
            "contrast_sd_cba_minus_tf": contrast["sd_diff"],
            "contrast_se_cba_minus_tf": contrast["se_diff"],
            "contrast_ci90_low": contrast["ci90_low"],
            "contrast_ci90_high": contrast["ci90_high"],
            "contrast_ci95_low": contrast["ci95_low"],
            "contrast_ci95_high": contrast["ci95_high"],
            "contrast_tost_delta_star": contrast["delta_star"],
        })
        summary_records.append({
            "split": split,
            "model": "cba_phenonet",
            "is_exploratory": is_exploratory,
            "mean_single_seed_f1": mean_cba_single,
            "sd_single_seed_f1": sd_cba_single,
            "logit_ens_f1": f1_cba_ens_l,
            "prob_ens_f1": f1_cba_ens_p,
            "ens_gain_logit": f1_cba_ens_l - mean_cba_single,
            "ens_gain_prob": f1_cba_ens_p - mean_cba_single,
            "boot_ci95_gain_logit_low": boot_cis["cba_gain_logit"][0],
            "boot_ci95_gain_logit_high": boot_cis["cba_gain_logit"][1],
            "boot_ci95_gain_prob_low": boot_cis["cba_gain_prob"][0],
            "boot_ci95_gain_prob_high": boot_cis["cba_gain_prob"][1],
            "contrast_mean_cba_minus_tf": contrast["mean_diff"],
            "contrast_sd_cba_minus_tf": contrast["sd_diff"],
            "contrast_se_cba_minus_tf": contrast["se_diff"],
            "contrast_ci90_low": contrast["ci90_low"],
            "contrast_ci90_high": contrast["ci90_high"],
            "contrast_ci95_low": contrast["ci95_low"],
            "contrast_ci95_high": contrast["ci95_high"],
            "contrast_tost_delta_star": contrast["delta_star"],
        })
        summary_records.append({
            "split": split,
            "model": "contrast_transformer_minus_cba_ensemble",
            "is_exploratory": is_exploratory,
            "mean_single_seed_f1": mean_tf_single - mean_cba_single,
            "sd_single_seed_f1": np.nan,
            "logit_ens_f1": f1_tf_ens_l - f1_cba_ens_l,
            "prob_ens_f1": f1_tf_ens_p - f1_cba_ens_p,
            "ens_gain_logit": np.nan,
            "ens_gain_prob": np.nan,
            "boot_ci95_gain_logit_low": boot_cis["tf_minus_cba_ens_logit"][0],
            "boot_ci95_gain_logit_high": boot_cis["tf_minus_cba_ens_logit"][1],
            "boot_ci95_gain_prob_low": boot_cis["tf_minus_cba_ens_prob"][0],
            "boot_ci95_gain_prob_high": boot_cis["tf_minus_cba_ens_prob"][1],
            "contrast_mean_cba_minus_tf": contrast["mean_diff"],
            "contrast_sd_cba_minus_tf": contrast["sd_diff"],
            "contrast_se_cba_minus_tf": contrast["se_diff"],
            "contrast_ci90_low": contrast["ci90_low"],
            "contrast_ci90_high": contrast["ci90_high"],
            "contrast_ci95_low": contrast["ci95_low"],
            "contrast_ci95_high": contrast["ci95_high"],
            "contrast_tost_delta_star": contrast["delta_star"],
        })

    out_csv = TABLES_DIR / "ext_F1_ensemble_and_ci.csv"
    df_out = pd.DataFrame(summary_records)
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved ensemble and CI table to {out_csv} ({len(df_out)} rows)")

    return {
        "gate_results": gate_results,
        "split_results": split_results,
        "table_path": str(out_csv),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Step 1A of prereg_F1.")
    args = parser.parse_args()
    res = run_f1_step_1a()
    print("Step 1A completed successfully.")
