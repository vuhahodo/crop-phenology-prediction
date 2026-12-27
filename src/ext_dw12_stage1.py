"""DW12 stage 1 (Claude): label-blind rule-milestone extraction on the DWD model-input curves.

Reads only data/external/s2/dw2_model_input.csv (no observed-date column). Writes
results/tables/ext_DW12_rule_milestones.csv and prints the sha256 and counts.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ext_c1_rule import generate_rule_diagnostics  # noqa: E402
from src.data.breizhcrops_loader import _derive_phenology_labels  # noqa: E402

T = 73


def longest_run(obs, i):
    """Length of the maximal run of obs == 0 that contains step i (0 if obs[i] == 1)."""
    if obs[i] == 1:
        return 0
    a = i
    while a > 0 and obs[a - 1] == 0:
        a -= 1
    b = i
    while b < len(obs) - 1 and obs[b + 1] == 0:
        b += 1
    return b - a + 1


def support(obs, i):
    lo, hi = max(0, i - 2), min(len(obs), i + 3)
    return float(np.mean(obs[lo:hi]))


def main():
    d = pd.read_csv(ROOT / "data" / "external" / "s2" / "dw2_model_input.csv")
    rows, mism = [], 0
    for _, r in d.iterrows():
        ndvi = np.array([r[f"ndvi_{k}"] for k in range(T)], dtype=float)
        obs = np.array([r[f"obs_{k}"] for k in range(T)], dtype=int)
        doy = np.array([r[f"doy_{k}"] for k in range(T)], dtype=int)
        out = {"station": r["station"], "year": int(r["year"])}
        if not np.isfinite(ndvi).all():
            out.update(defined=0, reason="nonfinite")
            rows.append(out)
            continue
        dg = generate_rule_diagnostics(ndvi)
        lab = dg["labels"]
        if not np.array_equal(lab, _derive_phenology_labels(ndvi)):
            mism += 1
        amp = dg["amplitude"]
        p, s, e, r0, r1 = dg["peak_idx"], dg["sos_idx"], dg["eos_idx"], dg["r0"], dg["r1"]
        reasons = []
        if amp < 0.15:
            reasons.append("flat")
        if p < 2 or p > T - 3:
            reasons.append("edge_peak")
        if (lab == 1).sum() == 0:
            reasons.append("no_class1")
        if (lab == 3).sum() == 0:
            reasons.append("no_class3")
        out.update(defined=int(not reasons), reason="+".join(reasons), amplitude=amp, ndvi_min=dg["ndvi_min"], ndvi_max=dg["ndvi_max"])
        idx = {"s": s, "p": p, "r0": r0, "r1": r1, "e": e}
        for k, i in idx.items():
            out[f"{k}_idx"] = int(i)
            out[f"{k}_doy"] = int(doy[i])
            out[f"{k}_support"] = support(obs, i)
            out[f"{k}_gaprun"] = longest_run(obs, i)
        out["s_censored"] = int(s == 0)
        out["e_censored"] = int(e == T - 1)
        # Protocol A decoder on the rule's own label sequence
        sos = int(np.argmax(lab != 0)) if (lab != 0).any() else -1
        out["SOS_A_idx"] = sos if (sos > 0) else -1
        out["SOS_A_doy"] = int(doy[sos]) if sos > 0 else -1
        c12 = np.where((lab == 1) | (lab == 2))[0]
        pos = int(c12[np.argmax(ndvi[c12])]) if len(c12) else -1
        out["POS_A_idx"], out["POS_A_doy"] = pos, (int(doy[pos]) if pos >= 0 else -1)
        eos = -1
        for t in range(1, T):
            if lab[t - 1] == 3 and lab[t] == 0:
                eos = t
                break
        out["EOS_A_idx"], out["EOS_A_doy"] = eos, (int(doy[eos]) if eos >= 0 else -1)
        rows.append(out)
    m = pd.DataFrame(rows)
    path = ROOT / "results" / "tables" / "ext_DW12_rule_milestones.csv"
    m.to_csv(path, index=False)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    print("rows", len(m), "defined", int(m["defined"].sum()), "label_mismatch_between_implementations", mism)
    print(m.loc[m.defined == 0, "reason"].value_counts().to_dict())
    print("s_censored", int(m.get("s_censored", pd.Series(dtype=int)).sum()), "e_censored", int(m.get("e_censored", pd.Series(dtype=int)).sum()))
    print("SOS_A undefined", int((m.get("SOS_A_idx") == -1).sum()), "EOS_A undefined", int((m.get("EOS_A_idx") == -1).sum()))
    print("sha256", h)


if __name__ == "__main__":
    main()
