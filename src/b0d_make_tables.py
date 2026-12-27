Gửi cho tôi: (1) toàn bộ results/tables/*.csv ở dạng per-seed chưa gộp, (2) file make_tables.py, (3) nội dung đầy đủ phase_b0d_report.md, (4) một bảng ánh xạ ngắn: file CSV nào → bảng nào trong report. Tôi cần thứ này để bên thứ ba tính lại độc lập, không chỉ đọc số đã tổng hợp.import csv
from pathlib import Path
import subprocess

TABLES_DIR = Path("results/tables")

def main():
    # Make sure we generate the base tables first
    print("Running make_tables.py...")
    from src.make_tables import main as make_tables_main
    make_tables_main()

    print("\n--- NEW BASELINES TABLE (Markdown) ---")
    
    # 1. Read the Data Bootstrap CI from table_ablation.csv
    # This covers RF and XGBoost and the DL baselines
    ablation = {}
    try:
        with open(TABLES_DIR / "table_ablation.csv", "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ablation[row["config"]] = row
    except FileNotFoundError:
        pass

    # 2. Read the Seed Bootstrap CI and stats from table_pvalues_full.csv
    pvalues = {}
    try:
        with open(TABLES_DIR / "table_pvalues_full.csv", "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["metric"] == "Macro-F1":
                    cfg = row["comparison"].replace(" vs Standard", "")
                    pvalues[cfg] = row
    except FileNotFoundError:
        pass

    # Print the requested table format
    print("| Config | Macro-F1 (Mean) | Data Bootstrap 95% CI | Mean Diff (vs Std) | 95% CI (Seed Boot) | Cohen's d_z | p_holm | Kết luận TOST (+/- 0.02) |")
    print("|---|---|---|---|---|---|---|---|")
    
    # Let's list the configs to report
    configs_to_report = [
        "rf_tuned",
        "xgboost_tuned",
        "cnn1d",
        "tcn",
        "bilstm",
        "gru",
        "transformer_causal",
        "transformer"
    ]
    
    for cfg in configs_to_report:
        if cfg not in ablation:
            continue
            
        mean_f1 = ablation[cfg]["macro_f1_mean"]
        data_ci = ablation[cfg]["macro_f1_data_ci"]
        
        if cfg == "transformer":
            print(f"| **Standard Transformer (Ref)** | {mean_f1} | {data_ci} | - | - | - | - | - |")
            continue
        
        if cfg in pvalues:
            pv = pvalues[cfg]
            mean_diff = pv["mean_diff"]
            seed_ci = pv["seed_95CI"]
            dz = pv["cohen_dz"]
            p_holm = pv["p_holm"]
            tost = pv["conclusion"]
            print(f"| {cfg} | {mean_f1} | {data_ci} | {mean_diff} | {seed_ci} | {dz} | {p_holm} | {tost} |")
        else:
            # Tabular models only have 1 seed, no paired test
            print(f"| {cfg} | {mean_f1} | {data_ci} | N/A | N/A | N/A | N/A | N/A (1 seed) |")

if __name__ == "__main__":
    main()
