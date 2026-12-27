"""src/ext_dw3_eval.py - DW3 round-1 evaluation (descriptive; prereg_DW3 section 4 + DW5 section 4). Claude.
Seed-ensemble = mean of the seed predictions per (row, endpoint); a missing job falls back to M0 (counted, kept in the denominator).
Contrasts: station-component bootstrap on the DW2 clusters (10,000 draws, default_rng(0)); 90% two-sided intervals and one-sided 95%/97.5% lower bounds.
Outputs: results/tables/ext_DW3_{metrics,bootstrap,seed_spread}.csv, ops/DW3/summary.json.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ext_dw2_eval import compute_error_stats  # noqa: E402
import src.ext_dw2c_run as R  # noqa: E402
from src.ext_dw3_run import ENDPOINTS, T, verify_go3  # noqa: E402

COL = {"heading": "heading_doy", "yellow_ripeness": "yellow_ripeness_doy", "harvest": "harvest_doy"}


def boot(df: pd.DataFrame, a: str, b: str, n: int = 10000, seed: int = 0) -> dict:
    pa = df[df["model"] == a].set_index(["station_id", "year"])
    pb = df[df["model"] == b].set_index(["station_id", "year"])
    keys = sorted(set(pa.index) & set(pb.index))
    j = pd.DataFrame({"cl": [pa.loc[k, "cluster_id"] for k in keys], "ea": [abs(pa.loc[k, "prediction"] - pa.loc[k, "observed"]) for k in keys],
                      "eb": [abs(pb.loc[k, "prediction"] - pb.loc[k, "observed"]) for k in keys]})
    ag = j.groupby("cl").agg(ea=("ea", "sum"), eb=("eb", "sum"), n=("ea", "count")).reset_index()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ag), size=(n, len(ag)))
    na = ag["n"].values[idx].sum(1)
    d = (ag["ea"].values[idx].sum(1) - ag["eb"].values[idx].sum(1)) / na
    return {"model_a": a, "model_b": b, "mae_a": float(j["ea"].mean()), "mae_b": float(j["eb"].mean()), "point_delta": float(j["ea"].mean() - j["eb"].mean()),
            "lb95_one_sided": float(np.percentile(d, 5)), "lb975_one_sided": float(np.percentile(d, 2.5)), "ci90_low": float(np.percentile(d, 5)),
            "ci90_high": float(np.percentile(d, 95))}


def main() -> None:
    verify_go3("dw2")
    coh = pd.read_csv(T / R.TABLE_NAMES["dw2"]["cohort"])
    cl = pd.read_csv(T / R.TABLE_NAMES["dw2"]["clusters"])
    cm = dict(zip(cl["station_id"], cl["cluster_id"]))
    d3 = pd.read_csv(T / "ext_DW3_predictions.csv")
    sealed = pd.read_csv(T / "ext_DW2c_predictions.csv")
    d4 = pd.read_csv(T / "ext_DW4_predictions.csv")
    base = pd.concat([sealed[sealed["model"].isin(["M0", "M1", "M2"])], d4[d4["model"].isin(["M5", "M6"])]])[["station_id", "year", "target", "model", "prediction", "fallback_used"]]
    m0 = sealed[sealed["model"] == "M0"].set_index(["station_id", "year", "target"])["prediction"]
    rows, counts = [], {}
    for kind in ("S1", "S2"):
        sub = d3[d3["model"].str.startswith(kind + "_s")]
        seeds = sorted(sub["model"].unique())
        counts[kind] = {"seeds_seen": seeds}
        for e in ENDPOINTS:
            for r in coh.itertuples():
                k = (int(r.station_id), int(r.year))
                s = sub[(sub["station_id"] == k[0]) & (sub["year"] == k[1]) & (sub["target"] == e)]
                p = float(s["prediction"].mean()) if len(s) else float(m0.loc[(k[0], k[1], e)])
                rows.append({"station_id": k[0], "year": k[1], "target": e, "model": kind, "prediction": p, "fallback_used": len(s) == 0})
    ens = pd.DataFrame(rows)
    # per-seed models as separate pseudo-models for spread
    seedrows = d3.rename(columns={"model": "model"})[["station_id", "year", "target", "model", "prediction"]].copy()
    seedrows["fallback_used"] = False
    allp = pd.concat([base, ens, seedrows], ignore_index=True)
    obs = {e: {(int(r.station_id), int(r.year)): float(getattr(r, COL[e])) for r in coh.itertuples()} for e in ENDPOINTS}
    allp["observed"] = [obs[t][(int(s), int(y))] for t, s, y in zip(allp["target"], allp["station_id"], allp["year"])]
    allp["cluster_id"] = allp["station_id"].map(cm)
    mrows, brows = [], []
    for e in ENDPOINTS:
        sub = allp[allp["target"] == e]
        for m in sorted(sub["model"].unique()):
            sm = sub[sub["model"] == m]
            mrows.append({"target": e, "model": m, "n": len(sm), "fallback_rows": int(sm["fallback_used"].sum()), **compute_error_stats(sm["prediction"].values - sm["observed"].values)})
        for a, b in (("M1", "S1"), ("M1", "S2"), ("M2", "S1"), ("M2", "S2"), ("S1", "S2"), ("M0", "S2"), ("M6", "S2"), ("M6", "S1"), ("M2", "M6")):
            if a in set(sub["model"]) and b in set(sub["model"]):
                brows.append({"target": e, **boot(sub, a, b)})
        yr = sub[sub["model"].isin(["M2", "M6", "S1", "S2"])].groupby(["model", "year"]).apply(lambda g: float((g["prediction"] - g["observed"]).abs().mean())).unstack(0)
        yr.to_csv(T / f"ext_DW3_year_mae_{e}.csv")
    dm, db = pd.DataFrame(mrows), pd.DataFrame(brows)
    dm.to_csv(T / "ext_DW3_metrics.csv", index=False)
    db.to_csv(T / "ext_DW3_bootstrap.csv", index=False)
    spread = dm[dm["model"].str.contains("_s")].assign(kind=lambda x: x["model"].str[:2]).groupby(["target", "kind"])["mae"].agg(["min", "max", "mean"]).reset_index()
    spread.to_csv(T / "ext_DW3_seed_spread.csv", index=False)
    jobs = pd.read_csv(T / "ext_DW3_jobs.csv")
    summary = {"jobs": int(len(jobs)), "status_counts": jobs["status"].value_counts().to_dict(), "ensemble_fallback_rows": int(ens["fallback_used"].sum()),
               "heading_mae": dm[(dm["target"] == "heading") & dm["model"].isin(["M0", "M1", "M2", "M5", "M6", "S1", "S2"])].set_index("model")["mae"].round(3).to_dict()}
    (ROOT / "ops" / "DW3" / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
