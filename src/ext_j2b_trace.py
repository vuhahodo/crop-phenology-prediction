"""Trace script for T-J2b: Investigating ledger MISMATCH rows (Table IV SOS metrics, C033, C089).

READ-ONLY on existing data and results. Generates ops/J2b_trace.csv.
Pre-caches all .npz predictions in memory for sub-second execution.
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

SEEDS_10 = [42, 123, 2024, 7, 314, 0, 1, 999, 555, 77]
SEEDS_5 = [42, 123, 2024, 7, 314]

TARGET_TABLE_IV_SOS = {
    "mae": 11.93,
    "medae": 5.0,
    "mape_pct": 9.94,
    "r2": 0.870,
    "acc3_pct": 48.5,
    "rmse": 27.11,
}


def decode_protocol_a(y: np.ndarray, doy: np.ndarray, ndvi: np.ndarray):
    """Protocol A decoding: SOS: 0 -> {1,2,3}, POS: argmax NDVI in {1,2}, EOS: 3 -> 0."""
    sos = pos = eos = None
    T = len(y)
    for t in range(1, T):
        if y[t - 1] == 0 and y[t] in (1, 2, 3):
            sos = int(doy[t])
            break
    veg_repro = np.where(np.isin(y, [1, 2]))[0]
    if len(veg_repro) > 0:
        peak_idx = veg_repro[np.argmax(ndvi[veg_repro])]
        pos = int(doy[peak_idx])
    for t in range(1, T):
        if y[t - 1] == 3 and y[t] == 0:
            eos = int(doy[t])
            break
    return sos, pos, eos


def decode_protocol_b(y: np.ndarray, doy: np.ndarray, ndvi: np.ndarray):
    """Protocol B / legacy transition index: SOS: 0 -> 1, POS: 1 -> 2, EOS: 2 -> 3."""
    sos = pos = eos = None
    T = len(y)
    for t in range(1, T):
        if y[t - 1] == 0 and y[t] == 1:
            sos = int(doy[t])
            break
    for t in range(1, T):
        if y[t - 1] == 1 and y[t] == 2:
            pos = int(doy[t])
            break
    for t in range(1, T):
        if y[t - 1] == 2 and y[t] == 3:
            eos = int(doy[t])
            break
    return sos, pos, eos


def decode_index_5(y: np.ndarray, doy: np.ndarray, ndvi: np.ndarray):
    """Index times 5 decoding (like naive_pos.py: t_day = t_idx * 5 + 1)."""
    sos = pos = eos = None
    T = len(y)
    for t in range(1, T):
        if y[t - 1] == 0 and y[t] in (1, 2, 3):
            sos = int(t * 5 + 1)
            break
    veg_repro = np.where(np.isin(y, [1, 2]))[0]
    if len(veg_repro) > 0:
        peak_idx = veg_repro[np.argmax(ndvi[veg_repro])]
        pos = int(peak_idx * 5 + 1)
    for t in range(1, T):
        if y[t - 1] == 3 and y[t] == 0:
            eos = int(t * 5 + 1)
            break
    return sos, pos, eos


def compute_candidate_metrics(trues, preds, circular=False, mape_denom="true", max_error_filter=None):
    """Computes the 6 summary metrics on pairs of true and predicted DOYs."""
    t_arr = np.array(trues, dtype=np.float64)
    p_arr = np.array(preds, dtype=np.float64)
    raw_diff = np.abs(t_arr - p_arr)

    if circular:
        err = np.minimum(raw_diff, 365.0 - raw_diff)
    else:
        err = raw_diff

    if max_error_filter is not None:
        keep = err <= max_error_filter
        t_arr = t_arr[keep]
        p_arr = p_arr[keep]
        err = err[keep]

    if len(err) == 0:
        return {
            "n": 0, "mae": float("nan"), "medae": float("nan"),
            "mape_pct": float("nan"), "r2": float("nan"),
            "acc3_pct": float("nan"), "rmse": float("nan"),
        }

    mae = float(np.mean(err))
    medae = float(np.median(err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    if len(err) > 1 and np.var(t_arr) > 0:
        r2 = float(r2_score(t_arr, p_arr))
    else:
        r2 = float("nan")
    acc3 = float(np.mean(err <= 3.0) * 100.0)

    if mape_denom == "true":
        mape = float(np.mean(err / t_arr) * 100.0)
    elif mape_denom == "pred":
        mape = float(np.mean(err / np.maximum(p_arr, 1.0)) * 100.0)
    elif mape_denom == "365":
        mape = float(np.mean(err / 365.0) * 100.0)
    else:
        mape = float("nan")

    return {
        "n": len(err),
        "mae": mae,
        "medae": medae,
        "mape_pct": mape,
        "r2": r2,
        "acc3_pct": acc3,
        "rmse": rmse,
    }


def check_table_iv_match(metrics):
    """Checks if candidate matches Table IV within rounding tolerance."""
    if metrics["n"] == 0 or np.isnan(metrics["mae"]):
        return "NO_MATCH"

    match_mae = abs(round(metrics["mae"], 2) - TARGET_TABLE_IV_SOS["mae"]) <= 0.01
    match_medae = abs(round(metrics["medae"], 1) - TARGET_TABLE_IV_SOS["medae"]) <= 0.1
    match_mape = abs(round(metrics["mape_pct"], 2) - TARGET_TABLE_IV_SOS["mape_pct"]) <= 0.01
    match_r2 = abs(round(metrics["r2"], 3) - TARGET_TABLE_IV_SOS["r2"]) <= 0.001
    match_acc3 = abs(round(metrics["acc3_pct"], 1) - TARGET_TABLE_IV_SOS["acc3_pct"]) <= 0.1
    match_rmse = abs(round(metrics["rmse"], 2) - TARGET_TABLE_IV_SOS["rmse"]) <= 0.01

    if (
        match_mae
        and match_medae
        and match_mape
        and match_r2
        and match_acc3
        and match_rmse
    ):
        return "EXACT_REPRODUCTION"

    matches = []
    if match_mae:
        matches.append("mae")
    if match_medae:
        matches.append("medae")
    if match_mape:
        matches.append("mape")
    if match_r2:
        matches.append("r2")
    if match_acc3:
        matches.append("acc3")
    if match_rmse:
        matches.append("rmse")

    if matches:
        return f"PARTIAL_MATCH({','.join(matches)})"
    return "NO_MATCH"


def main():
    print("=== T-J2b Trace Pipeline Started ===")
    out_dir = Path("ops")
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_rows = []
    cand_id = 1

    models = [
        "cba_phenonet",
        "transformer",
        "cba_phenonet_residual",
        "cba_phenonet_disentangled",
        "transformer_calendar_gate",
        "transformer_scalar_gate",
        "transformer_cyclical_doy",
        "bilstm",
        "cnn1d",
        "gru",
        "tcn",
    ]

    decode_funcs = [
        ("Protocol_A", decode_protocol_a),
        ("Protocol_B", decode_protocol_b),
        ("Index_x_5", decode_index_5),
    ]

    # Pre-load all available .npz files into memory once
    print("Pre-loading .npz prediction files into memory cache...")
    raw_cache = {}
    for model_name in models:
        for seed in SEEDS_10:
            npz_path = Path(f"results/preds/{model_name}_{seed}.npz")
            if npz_path.exists():
                data = np.load(npz_path)
                raw_cache[(model_name, seed)] = {
                    "y_true": data["y_true"],
                    "y_pred": data["y_pred"],
                    "doy": data["doy"],
                    "ndvi": data["ndvi"],
                    "mask": data["mask"],
                }
    print(f"Loaded {len(raw_cache)} model-seed prediction arrays.")

    # Pre-decode SOS pairs for every (model, seed, decode_name)
    print("Pre-decoding milestone pairs...")
    decoded_cache = {}
    for (model_name, seed), data in raw_cache.items():
        yt, yp, doy, ndvi = data["y_true"], data["y_pred"], data["doy"], data["ndvi"]
        N = len(yt)
        for decode_name, decode_fn in decode_funcs:
            pairs = []
            for i in range(N):
                tm = decode_fn(yt[i], doy[i], ndvi[i])
                pm = decode_fn(yp[i], doy[i], ndvi[i])
                if tm[0] is not None and pm[0] is not None:
                    pairs.append((tm[0], pm[0]))
            decoded_cache[(model_name, seed, decode_name)] = pairs

    print(f"Pre-decoded {len(decoded_cache)} combination sets.")

    # Seed configurations to evaluate
    seed_configs = [
        ("all_10_pooled", SEEDS_10),
        ("first_5_pooled", SEEDS_5),
        ("seed_42_single", [42]),
        ("seed_123_single", [123]),
        ("seed_2024_single", [2024]),
        ("seed_7_single", [7]),
        ("seed_314_single", [314]),
        ("seed_0_single", [0]),
        ("seed_1_single", [1]),
        ("seed_999_single", [999]),
        ("seed_555_single", [555]),
        ("seed_77_single", [77]),
    ]

    # 1. Enumerate pooled and single seed evaluations
    for model_name in models:
        for seed_set_name, seeds in seed_configs:
            for decode_name, _ in decode_funcs:
                # Gather pairs across specified seeds
                trues_sos, preds_sos = [], []
                has_all = True
                for seed in seeds:
                    if (model_name, seed, decode_name) not in decoded_cache:
                        has_all = False
                        break
                    pairs = decoded_cache[(model_name, seed, decode_name)]
                    for t, p in pairs:
                        trues_sos.append(t)
                        preds_sos.append(p)

                if not has_all or len(trues_sos) == 0:
                    continue

                for is_circ in [False, True]:
                    for mape_denom in ["true", "pred", "365"]:
                        for flt in [None, 30.0]:
                            metrics = compute_candidate_metrics(
                                trues_sos, preds_sos, circular=is_circ, mape_denom=mape_denom, max_error_filter=flt
                            )
                            if metrics["n"] == 0:
                                continue
                            match_stat = check_table_iv_match(metrics)
                            notes_extra = ""
                            if flt:
                                notes_extra = f" | filtered err <= {flt}d"

                            trace_rows.append({
                                "candidate_id": f"T{cand_id:04d}",
                                "model": model_name,
                                "seed_config": seed_set_name,
                                "checkpoint_source": "results/preds/*.npz",
                                "decode_rule": decode_name,
                                "error_metric_type": "circular" if is_circ else "linear",
                                "eligibility": f"both_valid (err<={flt}d)" if flt else "both_valid",
                                "mape_denom": mape_denom,
                                "n": metrics["n"],
                                "mae": f"{metrics['mae']:.2f}",
                                "medae": f"{metrics['medae']:.1f}",
                                "mape_pct": f"{metrics['mape_pct']:.2f}",
                                "r2": f"{metrics['r2']:.3f}",
                                "acc3_pct": f"{metrics['acc3_pct']:.1f}",
                                "rmse": f"{metrics['rmse']:.2f}",
                                "matches_table_iv": match_stat,
                                "notes": f"Target: MAE=11.93, MedAE=5.0, MAPE=9.94, R2=0.870, Acc3=48.5, RMSE=27.11{notes_extra}",
                            })
                            cand_id += 1

    # 2. Mean of per-seed metrics (across 10 seeds and 5 seeds)
    for model_name in models:
        for seed_set_name, seeds in [("mean_of_10_seeds", SEEDS_10), ("mean_of_5_seeds", SEEDS_5)]:
            for decode_name, _ in decode_funcs:
                for is_circ in [False, True]:
                    for mape_denom in ["true", "pred"]:
                        per_seed_metrics = []
                        for seed in seeds:
                            if (model_name, seed, decode_name) not in decoded_cache:
                                continue
                            pairs = decoded_cache[(model_name, seed, decode_name)]
                            if pairs:
                                trues = [t for t, p in pairs]
                                preds = [p for t, p in pairs]
                                m = compute_candidate_metrics(trues, preds, circular=is_circ, mape_denom=mape_denom)
                                per_seed_metrics.append(m)

                        if len(per_seed_metrics) == len(seeds):
                            mean_metrics = {
                                "n": int(np.mean([m["n"] for m in per_seed_metrics])),
                                "mae": float(np.mean([m["mae"] for m in per_seed_metrics])),
                                "medae": float(np.mean([m["medae"] for m in per_seed_metrics])),
                                "mape_pct": float(np.mean([m["mape_pct"] for m in per_seed_metrics])),
                                "r2": float(np.mean([m["r2"] for m in per_seed_metrics])),
                                "acc3_pct": float(np.mean([m["acc3_pct"] for m in per_seed_metrics])),
                                "rmse": float(np.mean([m["rmse"] for m in per_seed_metrics])),
                            }
                            match_stat = check_table_iv_match(mean_metrics)
                            trace_rows.append({
                                "candidate_id": f"T{cand_id:04d}",
                                "model": model_name,
                                "seed_config": seed_set_name,
                                "checkpoint_source": "results/preds/*.npz",
                                "decode_rule": decode_name,
                                "error_metric_type": "circular" if is_circ else "linear",
                                "eligibility": "both_valid",
                                "mape_denom": mape_denom,
                                "n": mean_metrics["n"],
                                "mae": f"{mean_metrics['mae']:.2f}",
                                "medae": f"{mean_metrics['medae']:.1f}",
                                "mape_pct": f"{mean_metrics['mape_pct']:.2f}",
                                "r2": f"{mean_metrics['r2']:.3f}",
                                "acc3_pct": f"{mean_metrics['acc3_pct']:.1f}",
                                "rmse": f"{mean_metrics['rmse']:.2f}",
                                "matches_table_iv": match_stat,
                                "notes": "Unweighted arithmetic mean of per-seed evaluated metrics",
                            })
                            cand_id += 1

    # 3. Add rows from results/comparison_table.csv
    comp_path = Path("results/comparison_table.csv")
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        for idx, r in comp_df.iterrows():
            m_name = str(r.get("model_name", ""))
            mem_name = str(r.get("member_name", ""))
            try:
                mae = float(r["sos_mae_days"])
                rmse = float(r["sos_rmse_days"])
                r2 = float(r["sos_r2"])
                mape = float(r["sos_mape_pct"])
                medae = float(r.get("sos_medae_days", 0.0))
                acc3 = float(r.get("sos_acc3_pct", 0.0)) if pd.notnull(r.get("sos_acc3_pct")) else float("nan")
            except (ValueError, KeyError, TypeError):
                continue

            m_dict = {
                "n": int(r.get("n_test_seasons", 399)),
                "mae": mae,
                "medae": medae,
                "mape_pct": mape,
                "r2": r2,
                "acc3_pct": acc3,
                "rmse": rmse,
            }
            match_stat = check_table_iv_match(m_dict)
            trace_rows.append({
                "candidate_id": f"T{cand_id:04d}",
                "model": f"{m_name} ({mem_name})",
                "seed_config": "from_csv_row",
                "checkpoint_source": "results/comparison_table.csv",
                "decode_rule": "derive_dates_from_labels",
                "error_metric_type": "linear",
                "eligibility": "both_valid",
                "mape_denom": "true",
                "n": int(r.get("n_test_seasons", 399)),
                "mae": f"{mae:.2f}",
                "medae": f"{medae:.1f}",
                "mape_pct": f"{mape:.2f}",
                "r2": f"{r2:.3f}",
                "acc3_pct": f"{acc3:.1f}" if not np.isnan(acc3) else "nan",
                "rmse": f"{rmse:.2f}",
                "matches_table_iv": match_stat,
                "notes": f"Recorded row {idx} in results/comparison_table.csv",
            })
            cand_id += 1

    # 4. Add rows from results/predictions/*.csv
    for pred_csv in ["results/predictions/cba_phenonet_predictions.csv", "results/predictions/transformer_predictions.csv"]:
        p_path = Path(pred_csv)
        if p_path.exists():
            df_p = pd.read_csv(p_path)
            sub = df_p[df_p["milestone"] == "sos"]
            if len(sub) > 0:
                t_arr = sub["true_doy"].values
                p_arr = sub["pred_doy"].values
                err_lin = sub["abs_error_days"].values
                err_circ = sub["circular_abs_error_days"].values

                for is_c, e_arr in [(False, err_lin), (True, err_circ)]:
                    m = {
                        "n": len(e_arr),
                        "mae": float(np.mean(e_arr)),
                        "medae": float(np.median(e_arr)),
                        "mape_pct": float(np.mean(e_arr / t_arr) * 100.0),
                        "r2": float(r2_score(t_arr, p_arr)),
                        "acc3_pct": float(np.mean(e_arr <= 3.0) * 100.0),
                        "rmse": float(np.sqrt(np.mean(e_arr ** 2))),
                    }
                    match_stat = check_table_iv_match(m)
                    trace_rows.append({
                        "candidate_id": f"T{cand_id:04d}",
                        "model": pred_csv.split("/")[-1].replace("_predictions.csv", ""),
                        "seed_config": "seed_314_or_latest",
                        "checkpoint_source": pred_csv,
                        "decode_rule": "derive_dates_from_labels",
                        "error_metric_type": "circular" if is_c else "linear",
                        "eligibility": "both_valid",
                        "mape_denom": "true",
                        "n": m["n"],
                        "mae": f"{m['mae']:.2f}",
                        "medae": f"{m['medae']:.1f}",
                        "mape_pct": f"{m['mape_pct']:.2f}",
                        "r2": f"{m['r2']:.3f}",
                        "acc3_pct": f"{m['acc3_pct']:.1f}",
                        "rmse": f"{m['rmse']:.2f}",
                        "matches_table_iv": match_stat,
                        "notes": f"Computed directly from {pred_csv}",
                    })
                    cand_id += 1

    # Save to ops/J2b_trace.csv
    trace_path = Path("ops/J2b_trace.csv")
    fieldnames = list(trace_rows[0].keys())
    with trace_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(trace_rows)

    print(f"Saved {len(trace_rows)} candidate configurations to {trace_path}")
    exact_matches = [r for r in trace_rows if r["matches_table_iv"] == "EXACT_REPRODUCTION"]
    if exact_matches:
        print(f"FOUND {len(exact_matches)} EXACT REPRODUCING CONFIGURATIONS!")
        for em in exact_matches:
            print(em)
    else:
        print("RESULT: NO_REPRODUCING_CONFIGURATION_FOUND")
        print("Finding closest candidate...")
        scored = []
        for r in trace_rows:
            try:
                mae_v = float(r["mae"])
                rmse_v = float(r["rmse"])
                r2_v = float(r["r2"])
                mape_v = float(r["mape_pct"])
                acc3_v = float(r["acc3_pct"])
            except ValueError:
                continue
            if np.isnan(mae_v) or np.isnan(rmse_v) or np.isnan(r2_v) or np.isnan(mape_v) or np.isnan(acc3_v):
                continue
            d_mae = (mae_v - TARGET_TABLE_IV_SOS["mae"]) ** 2
            d_rmse = (rmse_v - TARGET_TABLE_IV_SOS["rmse"]) ** 2
            d_r2 = ((r2_v - TARGET_TABLE_IV_SOS["r2"]) * 100) ** 2
            d_mape = (mape_v - TARGET_TABLE_IV_SOS["mape_pct"]) ** 2
            d_acc3 = (acc3_v - TARGET_TABLE_IV_SOS["acc3_pct"]) ** 2
            total_dist = np.sqrt(d_mae + d_rmse + d_r2 + d_mape + d_acc3)
            scored.append((total_dist, r))

        scored.sort(key=lambda x: x[0])
        print("Top 5 closest configurations:")
        for dist, r in scored[:5]:
            print(
                f"  Dist={dist:.2f} | {r['model']} ({r['seed_config']}, {r['decode_rule']}, {r['error_metric_type']}, denom={r['mape_denom']}): "
                f"MAE={r['mae']}, MedAE={r['medae']}, MAPE={r['mape_pct']}%, R2={r['r2']}, Acc3={r['acc3_pct']}%, RMSE={r['rmse']}"
            )


if __name__ == "__main__":
    main()
