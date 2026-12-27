"""Descriptive recomputation from saved predictions, independent bootstrap arithmetic."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / 'ops/CX'
tables = root / 'results/tables'
reg = out / 'prereg_METRICS_AUDIT.md'
assert hashlib.sha256(reg.read_bytes()).hexdigest() == reg.with_suffix('.sha').read_text().strip()
cohort = pd.read_csv(tables / 'ext_DW2_cohort.csv')
key = ['station_id', 'year']
expected = set(map(tuple, cohort[key].values))
pieces = []
inputs = ['ext_DW2c_predictions.csv', 'ext_DW4_predictions.csv', 'ext_DW5_predictions.csv', 'ext_DW3_predictions.csv', 'ext_DW9_predictions.csv', 'ext_DW2_cohort.csv', 'ext_DW4_clusters.csv']
for filename, names in [('ext_DW2c_predictions.csv', ['M0','M1','M2']),
                        ('ext_DW4_predictions.csv', ['M5','M6','M7']),
                        ('ext_DW5_predictions.csv', ['K3','K4','K5']),
                        ('ext_DW9_predictions.csv', ['M9'])]:
    d = pd.read_csv(tables / filename)
    pieces.append(d[d.model.isin(names)][key + ['target','model','prediction','fallback_used']])
seq = pd.read_csv(tables / 'ext_DW3_predictions.csv')
seq = seq[seq.model.str.startswith('S2_')]
assert (seq.groupby(key+['target']).size() == 3).all()
seq = seq.groupby(key+['target'], as_index=False).agg(prediction=('prediction','mean'),fallback_used=('fallback_used','max'))
seq['model'] = 'S2'
pieces.append(seq)
p = pd.concat(pieces, ignore_index=True)
label = {'heading':'heading_doy','yellow_ripeness':'yellow_ripeness_doy','harvest':'harvest_doy'}
metrics = []
for (endpoint, model), g in p.groupby(['target','model']):
    assert len(g) == 426 and not g.duplicated(key).any()
    assert set(map(tuple,g[key].values)) == expected
    assert np.isfinite(g.prediction).all()
    j = g.merge(cohort[key+[label[endpoint]]], on=key, validate='one_to_one')
    e = j.prediction - j[label[endpoint]]
    metrics.append({'target':endpoint,'model':model,'n':len(j),'fallback_rows':int(j.fallback_used.sum()),
                    'mae':float(abs(e).mean()),'rmse':float(np.sqrt(np.mean(e**2))), 'bias':float(e.mean()),
                    'within3':float((abs(e)<=3).mean()),'within6':float((abs(e)<=6).mean()),'less6':float((abs(e)<6).mean())})
pd.DataFrame(metrics).to_csv(tables / 'ext_CX_sealed_metrics.csv',index=False)
h = p[p.target=='heading'].pivot(index=key,columns='model',values='prediction').reset_index()
h = h.merge(cohort[key+['heading_doy']],on=key,validate='one_to_one')
h = h.merge(pd.read_csv(tables/'ext_DW4_clusters.csv')[['station_id','cluster_id']],on='station_id',validate='many_to_one')
h['gain'] = abs(h.M6-h.heading_doy)-abs(h.M9-h.heading_doy)
a = h.groupby('cluster_id').agg(gain=('gain','sum'), n=('gain','size'))
rng = np.random.default_rng(0)
draws = rng.integers(0,len(a),(10000,len(a)))
samples = a.gain.values[draws].sum(axis=1)/a.n.values[draws].sum(axis=1)
yr = h.groupby('year').gain.mean()
delta = float(h.gain.mean())
audit = {'scope':'Independent saved-prediction/metric arithmetic; not independent model training',
         'heading_M6_minus_M9':delta, 'ci90':np.quantile(samples,[.05,.95]).tolist(),
         'year_deltas':{str(y):float(v) for y,v in yr.items()}, 'positive_years':int((yr>0).sum()),
         'continuation_rule_met':bool(delta>=.25 and (yr>0).sum()>=4),
         'components':len(a),'largest_component_rows':int(a.n.max()),
         'input_hashes':{f:hashlib.sha256((tables/f).read_bytes()).hexdigest() for f in inputs}}
(out/'DW9_independent_metrics.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(json.dumps(audit,indent=2))
print(pd.DataFrame(metrics).query("target == 'heading'").to_string(index=False))
