"""DW12 stage 2 (Claude): join observed dates to the frozen rule-milestone table and compute the registered descriptive alignment statistics.

Requires results/tables/ext_DW12_rule_milestones.csv whose sha256 equals ops/DW12/manifest_stage1.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
D = ROOT / "ops" / "DW12"
EVENTS = {"heading": "heading_doy", "yellow_ripeness": "yellow_ripeness_doy", "harvest": "harvest_doy"}
MILE = ["s", "p", "r0", "r1", "e", "SOS_A", "POS_A", "EOS_A"]
PRIMARY = [("p", "heading"), ("POS_A", "heading")]
SECONDARY = [("r1", "yellow_ripeness"), ("e", "harvest"), ("EOS_A", "harvest")]
CLASSIFIED = [("p", "heading"), ("r1", "yellow_ripeness"), ("e", "harvest")]
NBOOT = 10000


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stats(err, obs_rank_x, obs_rank_y):
    e = err[np.isfinite(err)]
    if len(e) < 3:
        return dict(n=len(e), bias=np.nan, median=np.nan, mae=np.nan, rho=np.nan)
    ok = np.isfinite(obs_rank_x) & np.isfinite(obs_rank_y)
    rho = spearmanr(obs_rank_x[ok], obs_rank_y[ok])[0] if ok.sum() >= 3 else np.nan
    return dict(n=len(e), bias=float(e.mean()), median=float(np.median(e)), mae=float(np.abs(e).mean()), rho=float(rho))


def main():
    man = json.loads((D / "manifest_stage1.json").read_text(encoding="utf-8"))
    mpath = T / "ext_DW12_rule_milestones.csv"
    assert sha(mpath) == man["milestones_sha256"], "milestone table changed since freezing"
    ms = pd.read_csv(mpath)
    coh = pd.read_csv(T / "ext_DW2_cohort.csv")
    coh = coh.rename(columns={"station_id": "station"})
    df = ms.merge(coh[["station", "year", *EVENTS.values()]], on=["station", "year"], how="left", validate="1:1")
    assert len(df) == 426
    cl = pd.read_csv(T / "ext_DW4_clusters.csv").rename(columns={"station_id": "station"})
    df = df.merge(cl, on="station", how="left", validate="m:1")
    assert df["cluster_id"].notna().all()
    # M0 comparators on exactly the same rows
    m0 = {}
    for ev, f in (("heading", "ext_DW2c_predictions.csv"), ("yellow_ripeness", "ext_DW4_predictions.csv"), ("harvest", "ext_DW4_predictions.csv")):
        p = pd.read_csv(T / f)
        p = p[(p.model == "M0") & (p.target == ev)][["station_id", "year", "prediction"]].rename(columns={"station_id": "station", "prediction": f"m0_{ev}"})
        m0[ev] = p
        df = df.merge(p, on=["station", "year"], how="left", validate="1:1")
        assert df[f"m0_{ev}"].notna().all()

    def rule_doy(k):
        col = {"SOS_A": "SOS_A_doy", "POS_A": "POS_A_doy", "EOS_A": "EOS_A_doy"}.get(k, f"{k}_doy")
        x = pd.to_numeric(df[col], errors="coerce")
        x = x.where(x > 0)
        return np.where(df["defined"] == 1, x, np.nan)

    comps = {c: np.where(df["cluster_id"].values == c)[0] for c in sorted(df["cluster_id"].unique())}
    keys = list(comps)
    rng = np.random.default_rng(0)
    draws = [np.concatenate([comps[keys[i]] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(NBOOT)]

    rows, years_rows = [], []
    for k in MILE:
        x = rule_doy(k)
        cens = np.zeros(len(df), bool)
        if k in ("s", "e"):
            cens = df[f"{k}_censored"].fillna(0).values.astype(bool)
        for ev, col in EVENTS.items():
            obs = df[col].values.astype(float)
            err = x - obs
            m0err = np.abs(df[f"m0_{ev}"].values - obs)
            valid = np.isfinite(err)
            st = stats(err, x, obs)
            ae = np.abs(err[valid])
            q = np.quantile(ae, [0.25, 0.5, 0.75, 0.9]) if valid.sum() else [np.nan] * 4
            ys = {}
            for y in sorted(df["year"].unique()):
                mk = valid & (df["year"].values == y)
                s_y = stats(err[mk], x[mk], obs[mk]) if mk.sum() >= 3 else dict(n=int(mk.sum()), bias=np.nan, mae=np.nan, rho=np.nan, median=np.nan)
                ys[int(y)] = s_y
                years_rows.append(dict(milestone=k, event=ev, year=int(y), **s_y))
            pos_years = sum(1 for v in ys.values() if np.isfinite(v["rho"]) and v["rho"] > 0)
            # bootstrap
            bb, bm, brho = [], [], []
            for ix in draws:
                e_ = err[ix]
                g = np.isfinite(e_)
                if g.sum() < 3:
                    continue
                bb.append(e_[g].mean())
                bm.append(np.abs(e_[g]).mean())
                xx, oo = x[ix][g], obs[ix][g]
                if np.ptp(xx) == 0 or np.ptp(oo) == 0:
                    brho.append(np.nan)
                else:
                    brho.append(spearmanr(xx, oo)[0])
            lo = lambda a: float(np.nanpercentile(a, 5)) if len(a) else np.nan
            hi = lambda a: float(np.nanpercentile(a, 95)) if len(a) else np.nan
            rows.append(dict(
                milestone=k, event=ev, n_valid=int(valid.sum()), coverage=float(valid.sum() / len(df)),
                n_censored_in_valid=int((cens & valid).sum()),
                mean_signed=st["bias"], median_signed=st["median"], mae=st["mae"],
                ae_q25=q[0], ae_q50=q[1], ae_q75=q[2], ae_q90=q[3],
                within6_over426=float((ae <= 6).sum() / len(df)), within6_over_valid=float((ae <= 6).mean()) if valid.sum() else np.nan,
                spearman_pooled=st["rho"], years_with_positive_rho=pos_years,
                m0_mae_same_rows=float(m0err[valid].mean()) if valid.sum() else np.nan,
                bias_lo90=lo(bb), bias_hi90=hi(bb), mae_lo90=lo(bm), mae_hi90=hi(bm), rho_lo90=lo(brho), rho_hi90=hi(brho),
                rho_undefined_draws=int(np.isnan(brho).sum()), boot_draws=len(bb),
            ))
    res = pd.DataFrame(rows)
    # frozen classification of the three pre-specified pairings
    cls = {}
    for k, ev in CLASSIFIED:
        r = res[(res.milestone == k) & (res.event == ev)].iloc[0]
        aligned = (r.coverage >= 0.8 and abs(r.median_signed) <= 6 and r.mae <= r.m0_mae_same_rows and r.years_with_positive_rho >= 4)
        notal = (r.mae > r.m0_mae_same_rows) or (not (r.spearman_pooled > 0))
        cls[f"{k}~{ev}"] = "Aligned" if aligned else ("Not aligned" if notal else "Partly aligned")
    # context: share of observed heading inside [r0, r1] and ordering
    d = df[df.defined == 1]
    h = d["heading_doy"]
    ctx = {
        "heading_in_r0_r1": float(((h >= d.r0_doy) & (h <= d.r1_doy)).mean()),
        "n_defined": int(len(d)),
        "median_r0_minus_heading": float((d.r0_doy - h).median()),
        "median_r1_minus_heading": float((d.r1_doy - h).median()),
        "median_s_minus_heading": float((d.s_doy - h).median()),
        "s_before_heading_share": float((d.s_doy < h).mean()),
        "r1_before_yellow_share": float((d.r1_doy < d.yellow_ripeness_doy).mean()),
        "e_before_harvest_share": float((d.e_doy < d.harvest_doy).mean()),
        "yellow_before_harvest_share_observed": float((d.yellow_ripeness_doy < d.harvest_doy).mean()),
    }
    res.to_csv(T / "ext_DW12_alignment_tables.csv", index=False)
    pd.DataFrame(years_rows).to_csv(T / "ext_DW12_alignment_by_year.csv", index=False)
    out = {"classification": cls, "context": ctx, "milestones_sha256": man["milestones_sha256"]}
    (D / "verdict.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(res[["milestone", "event", "n_valid", "n_censored_in_valid", "mean_signed", "median_signed", "mae", "m0_mae_same_rows", "spearman_pooled", "years_with_positive_rho", "within6_over426"]].round(3).to_string())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
