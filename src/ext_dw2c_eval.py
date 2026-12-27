"""src/ext_dw2c_eval.py - DW2 Stage-1 evaluator with completeness checks (Claude; Codex G33 item 4/7).
Joins the sealed predictions of src/ext_dw2c_run.py with the outer targets AFTER sealing; refuses dw2 without a valid GO gate.
Checks: exact (station, year, model) key set per target, no duplicates, finite predictions, fallback accounting (rows stay in the denominator).
Bootstrap = ext_dw2_eval.paired_cluster_bootstrap (unique-station components, 10,000 draws, default_rng(0); 5th/95th percentiles).
usage: python src/ext_dw2c_eval.py --cohort dw2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ext_dw2_eval import compute_error_stats, paired_cluster_bootstrap  # noqa: E402
from src.ext_dw2c_run import TABLE_NAMES, TABLES, verify_go  # noqa: E402

TARGET_COLS = {"heading": "heading_doy", "yellow_ripeness": "yellow_ripeness_doy", "harvest": "harvest_doy"}
MODELS = {"heading": ["M0", "M1", "M2", "M3", "M4"], "yellow_ripeness": ["M0", "M1", "M2", "M4"], "harvest": ["M0", "M1", "M2", "M4"]}


def check_completeness(preds: pd.DataFrame, cohort_df: pd.DataFrame) -> Dict[str, Any]:
    """Exact expected key set, duplicates, finiteness. Raises AssertionError on any violation."""
    info: Dict[str, Any] = {}
    keys = set(zip(cohort_df["station_id"].astype(int), cohort_df["year"].astype(int)))
    for t, models in MODELS.items():
        sub = preds[preds["target"] == t]
        expected = {(s, y, m) for (s, y) in keys for m in models}
        got_list = list(zip(sub["station_id"].astype(int), sub["year"].astype(int), sub["model"]))
        got = set(got_list)
        assert len(got_list) == len(got), f"{t}: duplicate (station, year, model) keys: {len(got_list) - len(got)}"
        assert got == expected, f"{t}: key set differs: missing {len(expected - got)}, unexpected {len(got - expected)}"
        assert np.isfinite(sub["prediction"].astype(float).values).all(), f"{t}: non-finite predictions"
        info[t] = {"rows": len(sub), "fallback_rows": int(sub["fallback_used"].astype(bool).sum())}
    return info


def evaluate(cohort: str = "dw2", preds_path: pathlib.Path | None = None, out_prefix: str | None = None) -> Dict[str, Any]:
    verify_go(cohort)
    t = TABLE_NAMES[cohort]
    pre = out_prefix or ("ext_DW2c_" if cohort == "dw2" else "ext_DW1c_")
    preds = pd.read_csv(preds_path or (TABLES / f"{pre}predictions.csv"))
    cohort_df = pd.read_csv(TABLES / t["cohort"])
    clusters = pd.read_csv(TABLES / t["clusters"])
    completeness = check_completeness(preds, cohort_df)

    preds["cluster_id"] = preds["station_id"].map(dict(zip(clusters["station_id"], clusters["cluster_id"])))
    assert preds["cluster_id"].notna().all(), "station without cluster"
    obs = {tt: {(int(r.station_id), int(r.year)): float(getattr(r, col)) for r in cohort_df.itertuples()} for tt, col in TARGET_COLS.items()}
    preds["observed"] = [obs[tt][(int(s), int(y))] for tt, s, y in zip(preds["target"], preds["station_id"], preds["year"])]

    mrows, brows = [], []
    for tt, models in MODELS.items():
        sub = preds[preds["target"] == tt]
        for m in models:
            sm = sub[sub["model"] == m]
            mrows.append({"target": tt, "model": m, "stratum": "global", "stratum_value": "all", "n": len(sm),
                          "fallback_rows": int(sm["fallback_used"].astype(bool).sum()),
                          **compute_error_stats(sm["prediction"].values - sm["observed"].values)})
            for yr, gdf in sm.groupby("year"):
                mrows.append({"target": tt, "model": m, "stratum": "year", "stratum_value": str(yr), "n": len(gdf), "fallback_rows": int(gdf["fallback_used"].astype(bool).sum()),
                              **compute_error_stats(gdf["prediction"].values - gdf["observed"].values)})
        for ma, mb in (("M0", "M2"), ("M1", "M2"), ("M4", "M2")):
            brows.append({"target": tt, **paired_cluster_bootstrap(sub, ma, mb, n_draws=10000, seed=0)})
    dm, db = pd.DataFrame(mrows), pd.DataFrame(brows)
    dm.to_csv(TABLES / f"{pre}metrics.csv", index=False)
    db.to_csv(TABLES / f"{pre}bootstrap.csv", index=False)

    hb = db[db["target"] == "heading"]
    d0 = hb[(hb["model_a"] == "M0") & (hb["model_b"] == "M2")].iloc[0]
    d1 = hb[(hb["model_a"] == "M1") & (hb["model_b"] == "M2")].iloc[0]
    hy = dm[(dm["target"] == "heading") & (dm["stratum"] == "year")]
    pos0 = pos1 = 0
    for y in sorted(hy["stratum_value"].unique()):
        g = hy[hy["stratum_value"] == y].set_index("model")["mae"]
        pos0 += int(g["M0"] - g["M2"] > 0)
        pos1 += int(g["M1"] - g["M2"] > 0)
    summary = {
        "cohort": cohort, "n_heading_rows": int(len(cohort_df)), "completeness": completeness,
        "delta0": {"point": d0["point_delta"], "lb95": d0["one_sided_95_lb"], "ci90": [d0["ci_two_sided_90_low"], d0["ci_two_sided_90_high"]]},
        "delta1": {"point": d1["point_delta"], "lb95": d1["one_sided_95_lb"], "ci90": [d1["ci_two_sided_90_low"], d1["ci_two_sided_90_high"]]},
        "positive_years": {"delta0": pos0, "delta1": pos1},
        "conditions": {"c1_lb0_gt_1": bool(d0["one_sided_95_lb"] > 1.0), "c2_lb1_gt_1": bool(d1["one_sided_95_lb"] > 1.0),
                       "c3_ge4_of_5_years": bool(pos0 >= 4 and pos1 >= 4), "c4_all_rows_predicted": True},
    }
    summary["verdict"] = "PASS" if all(summary["conditions"].values()) else "DID_NOT_PASS"
    (ROOT / "ops" / "DW2").mkdir(parents=True, exist_ok=True)
    (ROOT / "ops" / "DW2" / f"{pre}verdict.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="dw2", choices=["dw1", "dw2"])
    a = ap.parse_args()
    print(json.dumps(evaluate(a.cohort), indent=1, default=float))


if __name__ == "__main__":
    main()
