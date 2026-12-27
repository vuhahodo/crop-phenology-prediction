"""src/ext_sickle_mask.py — Mask semantics and audit for SICKLE dataset.

Task Reference: T-J12 Step 2
Analyzes masks/10m/<id>.tif across >= 30 paddy rows spanning seasons/years,
and masks/3m/<id>.tif, masks/30m/<id>.tif for 5 rows.
Audits unique values, shape, compactness, pixel count vs AREA (acres -> m2),
alignment with S2 chips, and generates diagnostic figure results/figures/ext_sickle_masks.png.
"""
import io
import zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import label as nd_label
import tifffile

ROOT_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT_DIR / "data" / "external" / "sickle" / "raw" / "sickle_dataset.zip"
TABULAR_PATH = ROOT_DIR / "data" / "external" / "sickle" / "tabular" / "sickle_dataset_tabular.csv"
OUT_CSV = ROOT_DIR / "results" / "tables" / "ext_sickle_mask_audit.csv"
OUT_FIG = ROOT_DIR / "results" / "figures" / "ext_sickle_masks.png"

def run_mask_audit():
    df = pd.read_csv(TABULAR_PATH)
    paddy = df[(df["SPLIT"] != "test") & (df["CROP"] == "Paddy")].copy()
    print(f"Total non-test paddy rows: {len(paddy)}")

    # Sample >= 30 rows stratified across seasons and years
    sampled_uids = []
    seasons = paddy["STANDARD_SEASON"].unique()
    for s in seasons:
        sub_s = paddy[paddy["STANDARD_SEASON"] == s]
        for y in sub_s["YEAR"].unique():
            sub_sy = sub_s[sub_s["YEAR"] == y]
            # Take up to 2 per season-year cell
            uids = sub_sy["UNIQUE_ID"].tolist()[:2]
            sampled_uids.extend(uids)

    # Ensure >= 35 rows
    if len(sampled_uids) < 35:
        remaining = [u for u in paddy["UNIQUE_ID"].tolist() if u not in sampled_uids]
        sampled_uids.extend(remaining[:35 - len(sampled_uids)])

    sampled_uids = sampled_uids[:35]
    print(f"Selected {len(sampled_uids)} paddy rows for 10m audit across seasons/years.")

    audit_records = []
    mask_arrays_for_plot = []

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for idx, uid in enumerate(sampled_uids):
            row = paddy[paddy["UNIQUE_ID"] == uid].iloc[0]
            pid = float(row["PLOT_ID"])
            area_acres = float(row["AREA"])
            area_m2 = area_acres * 4046.85642
            expected_px_10m = area_m2 / 100.0

            # 1. Read 10m mask
            member_10m = f"masks/10m/{uid}.tif"
            try:
                data_10m = zf.read(member_10m)
                arr_10m = tifffile.imread(io.BytesIO(data_10m))
            except Exception as e:
                print(f"[ERROR] Failed to read {member_10m}: {e}")
                continue

            # Shape and bands
            shape_10m = arr_10m.shape
            n_bands = shape_10m[0] if len(shape_10m) == 3 else 1
            h_10m = shape_10m[-2]
            w_10m = shape_10m[-1]
            total_px_chip = h_10m * w_10m

            # Band 0 is Plot IDs; Band 1 is Crop/Paddy_bin
            b0 = arr_10m[0] if n_bands > 1 else arr_10m
            b1 = arr_10m[1] if n_bands > 1 else np.zeros_like(b0)

            unq_b0 = np.unique(b0)
            unq_b1 = np.unique(b1)

            # Target plot mask: where b0 == pid
            plot_mask_b0 = (b0 == pid)
            px_count_target = int(np.count_nonzero(plot_mask_b0))
            
            # Alternative: where b1 > 0 (crop pixel)
            px_count_b1 = int(np.count_nonzero(b1 > 0))

            # Connected components / compactness of target plot mask
            labeled_arr, num_features = nd_label(plot_mask_b0)
            if num_features > 0:
                comp_sizes = [np.count_nonzero(labeled_arr == c) for c in range(1, num_features + 1)]
                largest_comp_size = max(comp_sizes)
                largest_comp_frac = largest_comp_size / px_count_target if px_count_target > 0 else 0.0
            else:
                largest_comp_size = 0
                largest_comp_frac = 0.0

            # Alignment check with S2 chip:
            # Check S2 chip shape from first scene in npy
            s2_shape = "unknown"
            s2_matches = [n for n in zf.namelist() if f"images/S2/npy/{uid}/" in n and n.endswith(".npz")]
            if s2_matches:
                s2_data = zf.read(s2_matches[0])
                npz_s2 = np.load(io.BytesIO(s2_data))
                if "B4" in npz_s2:
                    s2_shape = str(npz_s2["B4"].shape)
                npz_s2.close()

            record = {
                "unique_id": uid,
                "plot_id": pid,
                "crop": row["CROP"],
                "season": row["STANDARD_SEASON"],
                "year": int(row["YEAR"]),
                "river_part": row["RIVER_PART"],
                "area_acres": area_acres,
                "area_m2": area_m2,
                "expected_10m_px": expected_px_10m,
                "mask_10m_shape": str(shape_10m),
                "total_chip_pixels": total_px_chip,
                "unique_b0_plot_ids": str(unq_b0.tolist()),
                "target_plot_pixels": px_count_target,
                "target_plot_share_chip": px_count_target / total_px_chip if total_px_chip > 0 else 0.0,
                "b1_nonzero_pixels": px_count_b1,
                "b0_pid_equals_b1_nonzero": bool(px_count_target == px_count_b1),
                "connected_components": num_features,
                "largest_component_fraction": largest_comp_frac,
                "is_compact": bool(num_features == 1 or largest_comp_frac >= 0.8),
                "ratio_actual_vs_expected_px": px_count_target / expected_px_10m if expected_px_10m > 0 else np.nan,
                "s2_b4_chip_shape": s2_shape,
                "shape_matches_s2": bool(s2_shape == f"({h_10m}, {w_10m})"),
            }
            audit_records.append(record)

            if len(mask_arrays_for_plot) < 6:
                mask_arrays_for_plot.append((uid, pid, row["STANDARD_SEASON"], int(row["YEAR"]), arr_10m, px_count_target, area_acres))

        # 2. Multi-resolution audit (3m and 30m for 5 rows)
        multi_res_records = []
        for uid in sampled_uids[:5]:
            row = paddy[paddy["UNIQUE_ID"] == uid].iloc[0]
            pid = float(row["PLOT_ID"])
            area_acres = float(row["AREA"])
            area_m2 = area_acres * 4046.85642

            res_info = {"unique_id": uid, "plot_id": pid, "area_acres": area_acres, "area_m2": area_m2}
            for res_str, res_val in [("3m", 3.0), ("10m", 10.0), ("30m", 30.0)]:
                member = f"masks/{res_str}/{uid}.tif"
                try:
                    data = zf.read(member)
                    arr = tifffile.imread(io.BytesIO(data))
                    b0_sub = arr[0] if arr.ndim == 3 else arr
                    px_tgt = int(np.count_nonzero(b0_sub == pid))
                    exp_px = area_m2 / (res_val ** 2)
                    res_info[f"{res_str}_shape"] = str(arr.shape)
                    res_info[f"{res_str}_target_px"] = px_tgt
                    res_info[f"{res_str}_expected_px"] = exp_px
                    res_info[f"{res_str}_ratio"] = px_tgt / exp_px if exp_px > 0 else np.nan
                except Exception as e:
                    res_info[f"{res_str}_error"] = str(e)
            multi_res_records.append(res_info)

    df_audit = pd.DataFrame(audit_records)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_audit.to_csv(OUT_CSV, index=False)
    print(f"[OK] Saved 10m mask audit ({len(df_audit)} rows) to {OUT_CSV}")

    df_multi = pd.DataFrame(multi_res_records)
    out_multi_csv = ROOT_DIR / "results" / "tables" / "ext_sickle_mask_multires.csv"
    df_multi.to_csv(out_multi_csv, index=False)
    print(f"[OK] Saved multi-res audit to {out_multi_csv}")
    print("\nMulti-resolution comparison (5 rows):")
    print(df_multi[["unique_id", "plot_id", "area_acres", "3m_target_px", "10m_target_px", "30m_target_px"]])

    # Summary statistics
    print("\n=== SUMMARY OF 10M MASK AUDIT ===")
    print(f"Total rows audited: {len(df_audit)}")
    print(f"Unique shapes found: {df_audit['mask_10m_shape'].value_counts().to_dict()}")
    print(f"B0 target pixels == B1 nonzero pixels: {df_audit['b0_pid_equals_b1_nonzero'].sum()} / {len(df_audit)}")
    print(f"Target plot pixels min/median/max: {df_audit['target_plot_pixels'].min()} / {df_audit['target_plot_pixels'].median()} / {df_audit['target_plot_pixels'].max()}")
    print(f"Target plot share min/median/max: {df_audit['target_plot_share_chip'].min():.3f} / {df_audit['target_plot_share_chip'].median():.3f} / {df_audit['target_plot_share_chip'].max():.3f}")
    print(f"Compact plots (single component or >=80% in largest): {df_audit['is_compact'].sum()} / {len(df_audit)}")
    print(f"Median ratio actual vs expected px (from AREA): {df_audit['ratio_actual_vs_expected_px'].median():.2f}")
    print(f"Shape matches S2 B4 chip: {df_audit['shape_matches_s2'].sum()} / {len(df_audit)}")

    # 3. Plot 6-row diagnostic figure
    print(f"\n--- Generating Figure {OUT_FIG} ---")
    fig, axes = plt.subplots(6, 3, figsize=(11, 18), dpi=200)
    
    for i, (uid, pid, season, year, arr, px_tgt, area_ac) in enumerate(mask_arrays_for_plot):
        b0 = arr[0] if arr.ndim == 3 else arr
        b1 = arr[1] if arr.ndim == 3 and arr.shape[0] > 1 else np.zeros_like(b0)
        target_mask = (b0 == pid).astype(np.uint8)

        # Col 0: Band 0 (All plot IDs)
        ax0 = axes[i, 0]
        im0 = ax0.imshow(b0, cmap="tab20", interpolation="nearest")
        ax0.set_title(f"UID {uid} (Plot {pid:.0f})\nBand 0: Plot IDs", fontsize=9, fontweight="bold")
        ax0.axis("off")

        # Col 1: Band 1 (Crop / Paddy bin)
        ax1 = axes[i, 1]
        im1 = ax1.imshow(b1, cmap="viridis", interpolation="nearest")
        ax1.set_title(f"Band 1: Crop Map\n(season: {season}, {year})", fontsize=9)
        ax1.axis("off")

        # Col 2: Target plot mask (binary)
        ax2 = axes[i, 2]
        im2 = ax2.imshow(target_mask, cmap="Blues", interpolation="nearest", vmin=0, vmax=1)
        ax2.set_title(f"Target Plot Mask (b0=={pid:.0f})\n{px_tgt} px (Area: {area_ac:.2f} ac)", fontsize=9, fontweight="bold")
        ax2.axis("off")

    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[OK] Saved figure to {OUT_FIG}")

    return df_audit, df_multi

if __name__ == "__main__":
    run_mask_audit()
