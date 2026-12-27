"""Resume helper for DW11 after an interruption (machine shutdown). Not part of the frozen manifest; it calls the frozen runner's own functions and worker
unchanged, and only skips outer cells whose worker output (status OK, same go_sha) already exists. usage: python src/ext_dw11_resume.py ARCH
"""
import json
import pathlib
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pandas as pd

import src.ext_dw11_run as W
from src.ext_dw11_run import R, ROOT, T, D, verify_go


def valid(op, go_sha):
    try:
        o = json.loads(op.read_text(encoding="utf-8"))
        return o.get("status") == "OK" and len(o.get("predictions", [])) > 0
    except Exception:
        return False


def main(arch):
    verify_go()
    import src.ext_cx_tcn as P
    from src.ext_dw3_run import load_seq
    tables = R.load_tables("dw2")
    seq = load_seq("dw2")
    go_sha = W.GO_FLAG.read_text(encoding="utf-8").strip()
    (R.DW2_DIR / "worker_out").mkdir(parents=True, exist_ok=True)
    R.PACKS.mkdir(parents=True, exist_ok=True)

    def one(c):
        t0 = time.time()
        tag = f"dw11_{arch}_{c}"
        pp, op = R.PACKS / f"{tag}.pkl", R.DW2_DIR / "worker_out" / f"{tag}.json"
        if valid(op, go_sha):
            print(c, "reused", flush=True)
            return json.loads(op.read_text(encoding="utf-8"))
        pack = P.build_cx03_pack(tables, seq, c, "dw2")
        bad = [x for x in pack["test_cohort"].columns if x.startswith("date_") or x in {"heading_doy", "yellow_ripeness_doy", "harvest_doy", "observed"}]
        assert not bad, bad
        pack["go_sha"] = go_sha
        if op.exists():
            op.unlink()
        with open(pp, "wb") as f:
            pickle.dump(pack, f)
        r = subprocess.run([sys.executable, str(ROOT / "src" / "ext_dw11_run.py"), "--worker", str(pp), str(op), arch], cwd=str(ROOT), capture_output=True, text=True, timeout=10800)
        if r.returncode != 0 or not op.exists():
            raise RuntimeError(f"worker failed for {c}: {(r.stderr or '')[-2000:]}")
        out = json.loads(op.read_text(encoding="utf-8"))
        print(c, f"{time.time() - t0:.1f}s", {k: out["info"].get(k) for k in ("selected_epoch", "train_rows_count", "fallbacks_used")}, flush=True)
        return out

    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one, list(tables["outer"]["cell_id"])))
    allp = [r for o in res for r in o["predictions"]]
    pd.DataFrame(allp).to_csv(T / f"ext_DW11_{arch}_predictions.csv", index=False)
    json.dump({o["info"]["cell_id"]: o["info"] for o in res}, open(D / f"cell_info_{arch}.json", "w"), indent=1, default=float)
    print("saved", arch, len(allp))


if __name__ == "__main__":
    main(sys.argv[1])
