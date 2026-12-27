"""One-time CX01 recovery from a concurrent seal-inventory refresh, no model edits."""
import datetime as dt
import json
import os
from pathlib import Path
import pickle
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import src.ext_cx_median as C
import numpy as np
import pandas as pd

run, root = C.RUN, C.ROOT
original = json.loads((run/'manifest.json').read_text())
changed = [p for p,h in original['files'].items() if C.cx_hash(root/p)!=h]
assert changed == ['ops/XV_baseline_sha.json'], changed
assert not C.PRED.exists(), 'Already sealed'
C.cx_baseline_check()
jobs = json.loads((run/'jobs.json').read_text())
assert len(jobs)==5 and all(j['status']=='OK' for j in jobs)
old_sha = C.cx_hash(run/'manifest.json')
snap = {'manifest_sha256':old_sha,'completed_artifacts':{},'recovery_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
for j in jobs:
    tag='candidate_'+j['cell']
    pp,op=run/(tag+'.pkl'),run/(tag+'.json')
    assert C.cx_hash(pp)==j['pack_sha256']
    with open(pp,'rb') as f: pack=pickle.load(f)
    assert pack['cx_manifest']==old_sha
    assert json.loads(op.read_text())['status']=='OK'
    snap['completed_artifacts'][op.name]=C.cx_hash(op)
for name in ['manifest.json','GO.flag','jobs.json']:
    dest=run/('before_recovery_'+name)
    assert not dest.exists()
    dest.write_bytes((run/name).read_bytes())
C.cx_json(run/'recovery_receipt.json',snap)
updated=json.loads(json.dumps(original))
updated['files']['ops/XV_baseline_sha.json']=C.cx_hash(root/'ops/XV_baseline_sha.json')
updated['files']['src/ext_cx_resume.py']=C.cx_hash(__file__)
updated['recovery_from_manifest']=old_sha
updated['recovery_reason']='Only shared seal inventory refreshed; scientific inputs unchanged; reuse five completed cells'
C.cx_json(run/'manifest.json',updated)
(run/'GO.flag').write_text(C.cx_hash(run/'manifest.json'))
C.cx_verify()
tables=C.R.load_tables('dw2')
m2,m6=C.cx_reference('M2'),C.cx_reference('M6')
done={j['cell'] for j in jobs}
rows=[]
start=time.monotonic()
for cell in tables['outer'].cell_id:
    C.cx_verify()
    if time.monotonic()-start>3*3600:
        raise RuntimeError('Recovery budget exceeded')
    pack=C.cx_pack(tables,cell)
    if cell in done:
        output=run/('candidate_'+cell+'.json')
        assert C.cx_hash(output)==snap['completed_artifacts'][output.name]
        dr=json.loads(output.read_text())['predictions']
        job=next(j for j in jobs if j['cell']==cell)
    else:
        try:
            result=C.cx_launch(pack,'candidate_'+cell,'median')
            dr=result['predictions']
            job={'cell':cell,'status':'OK','seconds':result['elapsed_seconds'],'pack_sha256':result['pack_sha256']}
        except (RuntimeError,C.subprocess.TimeoutExpired) as exc:
            job={'cell':cell,'status':'FAILED','error':str(exc)}
            dr=[{'cell_id':cell,'station_id':int(r.station_id),'year':int(r.year),'target':'heading','model':'CX01',
                 'prediction':float(m6.loc[(r.station_id,r.year),'prediction']),'fallback_used':True,
                 'selected_penalty':None} for r in pack['test_cohort'].itertuples()]
        jobs.append(job)
    ok=pack['test_cohort'].set_index(C.KEYS).w_ok
    for r in dr:
        k=(r['station_id'],r['year'])
        if not ok.loc[k]:
            r['prediction'],r['fallback_used'],r['fallback_reason']=float(m2.loc[k,'prediction']),True,'weather_missing_M2'
        elif job['status']=='FAILED': r['fallback_reason']='computational_M6'
        else:
            assert r['prediction'] is not None and np.isfinite(r['prediction'])
            r['fallback_reason']=''
    rows.extend(dr)
    C.cx_json(run/'jobs.json',jobs)
    print(cell,'REUSED' if cell in done else job['status'],len(rows),flush=True)
C.cx_verify()
d=pd.DataFrame(rows)
assert len(d)==426 and not d.duplicated(C.KEYS).any() and np.isfinite(d.prediction).all()
assert set(map(tuple,d[C.KEYS].values))==set(map(tuple,tables['cohort'][C.KEYS].values))
tmp=C.PRED.with_suffix('.tmp'); d.to_csv(tmp,index=False); os.replace(tmp,C.PRED)
C.cx_json(run/'prediction_seal.json',{'sha256':C.cx_hash(C.PRED),'manifest_sha256':C.cx_hash(run/'manifest.json'),
           'sealed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'rows':len(d),'recovery':True,
           'worker_wall_seconds_sum':sum(j.get('seconds',0) for j in jobs)})
print('Sealed 426 predictions; no targets joined.',flush=True)
