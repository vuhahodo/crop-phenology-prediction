"""CX01 additive executor. Never calls a sealed runner's output-writing entrypoints."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import pickle
import platform
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import QuantileRegressor
import src.ext_dw789_run as G
import src.ext_dw2c_run as R

BASE = ROOT / 'ops/CX'
RUN = BASE / 'CX01'
PRED = ROOT / 'results/tables/ext_CX01_predictions.csv'
KEYS = ['station_id', 'year']


def cx_hash(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def cx_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def cx_baseline_check():
    base = json.loads((ROOT / 'ops/XV_baseline_sha.json').read_text())
    bad = [p for p, h in base.items() if not (ROOT / p).exists() or cx_hash(ROOT / p) != h]
    if bad:
        raise RuntimeError('Sealed baseline changed/missing: ' + repr(bad))
    return len(base)


def cx_freeze():
    cx_baseline_check()
    if (RUN / 'manifest.json').exists():
        raise RuntimeError('Refusing to overwrite manifest')
    files = ['ops/CX/prereg_CX01.md', 'ops/CX/prereg_CX01.sha',
             'src/ext_cx_median.py', 'tests/ext_test_cx_median.py', 'ops/XV_baseline_sha.json',
             'results/tables/ext_DW4_features_claude.csv', 'results/tables/ext_DW4_predictions.csv',
             'results/tables/ext_DW2c_predictions.csv', 'results/tables/ext_DW4_clusters.csv']
    files += ['results/tables/' + x for x in R.TABLE_NAMES['dw2'].values()]
    files += [str(p.relative_to(ROOT)).replace('\\', '/') for p in (ROOT / 'src').glob('ext_*.py')]
    cohort = pd.read_csv(ROOT / 'results/tables/ext_DW2_cohort.csv')
    files += list(cohort.curve_path)
    prereg = BASE / 'prereg_CX01.md'
    assert (BASE / 'prereg_CX01.sha').read_text().strip() == cx_hash(prereg)
    obj = {'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
           'files': {p: cx_hash(ROOT / p) for p in sorted(set(files))},
           'environment': {'python': sys.version, 'platform': platform.platform(),
                           'numpy': np.__version__, 'pandas': pd.__version__,
                           'scipy': scipy.__version__, 'sklearn': sklearn.__version__}}
    cx_json(RUN / 'manifest.json', obj)
    (RUN / 'GO.flag').write_text(cx_hash(RUN / 'manifest.json'), encoding='utf-8')
    print('Frozen', cx_hash(RUN / 'manifest.json'), flush=True)


def cx_verify(directory=RUN):
    directory = pathlib.Path(directory)
    m, g = directory / 'manifest.json', directory / 'GO.flag'
    if not m.exists() or not g.exists() or g.read_text().strip() != cx_hash(m):
        raise RuntimeError('CX GO/manifest gate failed')
    for p, h in json.loads(m.read_text())['files'].items():
        if cx_hash(ROOT / p) != h:
            raise RuntimeError('Frozen input changed: ' + p)


def cx_median_factory(alpha, random_state=None):
    return QuantileRegressor(quantile=0.5, alpha=alpha, fit_intercept=True, solver='highs')


def cx_guard(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = pathlib.Path(os.fsdecode(args[0])).resolve()
    if not path.is_relative_to(ROOT):
        return
    mode = args[1]
    flags = args[2] if len(args) > 2 else 0
    writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY | os.O_RDWR))
    if writing and path.is_relative_to(RUN):
        return
    if not writing and path.is_relative_to(ROOT / 'src'):
        return
    raise PermissionError('CX worker project-file access denied: ' + str(path))


def cx_worker(pack_path, output, mode):
    cx_verify()
    with open(pack_path, 'rb') as f:
        p = pickle.load(f)
    if p['cx_manifest'] != cx_hash(RUN / 'manifest.json'):
        raise RuntimeError('Pack manifest mismatch')
    sys.addaudithook(cx_guard)
    # Refuse target reads via both builtins.open and pathlib (audit hook covers both).
    for path in [ROOT / 'results/tables/ext_DW2_cohort.csv', ROOT / 'data/external/dwd/dw2_sample.csv']:
        try:
            path.read_bytes()
        except PermissionError:
            continue
        raise AssertionError('Sandbox failed')
    if mode == 'median':
        G.Ridge = cx_median_factory
        G.RIDGE_PENALTIES = [0.0001, 0.001, 0.01, 0.1]
    name = 'CX01' if mode == 'median' else 'M6'
    rows = G.fit_spec(p['header']['cell_id'], 'heading',
                      [(name, G.M2_COLS + G.W_COLS, 'w_ok', None)],
                      p['train_cohort'], p['test_cohort'], p['cell_pool'], p['pool_groups'],
                      p['inner_folds'], p['near_pool'], p['near_cohort'])
    # No-weather predictions intentionally absent; parent applies sealed M2 fallback.
    for row in rows:
        if not np.isfinite(row['prediction']):
            row['prediction'] = None
    cx_json(output, {'status': 'OK', 'predictions': rows})


def cx_pack(tables, cell):
    p = R.build_pack(tables, cell, 'heading', 'dw2')
    weather = pd.read_csv(ROOT / 'results/tables/ext_DW4_features_claude.csv')[KEYS + ['w_ok'] + G.W_COLS]
    for k in ['train_cohort', 'test_cohort']:
        p[k] = p[k].merge(weather, on=KEYS, how='left', validate='one_to_one')
        p[k]['w_ok'] = p[k]['w_ok'].fillna(False).astype(bool)
    p['cx_manifest'] = cx_hash(RUN / 'manifest.json')
    return p


def cx_launch(pack, tag, mode):
    pp, out = RUN / (tag + '.pkl'), RUN / (tag + '.json')
    if pp.exists() or out.exists():
        raise RuntimeError('Attempt already exists: ' + tag)
    with open(pp, 'wb') as f:
        pickle.dump(pack, f)
    start = time.monotonic()
    proc = subprocess.run([sys.executable, '-B', str(pathlib.Path(__file__).resolve()),
                           'worker', '--pack', str(pp), '--output', str(out), '--mode', mode],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)
    (RUN / (tag + '.log')).write_text(proc.stdout + proc.stderr, encoding='utf-8')
    if proc.returncode:
        raise RuntimeError('worker failed: ' + proc.stderr[-1500:])
    result = json.loads(out.read_text())
    result['elapsed_seconds'] = time.monotonic() - start
    result['pack_sha256'] = cx_hash(pp)
    return result


def cx_reference(model):
    path = 'ext_DW2c_predictions.csv' if model == 'M2' else 'ext_DW4_predictions.csv'
    d = pd.read_csv(ROOT / 'results/tables' / path)
    return d[(d.target == 'heading') & (d.model == model)].set_index(KEYS)


def cx_validate():
    cx_verify()
    tables = R.load_tables('dw2')
    cell = str(tables['outer'].cell_id.iloc[0])
    p = cx_pack(tables, cell)
    # Poison all outer-held-out targets/date fields in the parent source and rebuild.
    altered = {k: v.copy(deep=True) for k, v in tables.items()}
    keys = set(map(tuple, p['test_cohort'][KEYS].values))
    mask = [tuple(x) in keys for x in altered['cohort'][KEYS].values]
    for col in altered['cohort'].columns:
        if col.endswith('_doy') or col.startswith('date_'):
            altered['cohort'].loc[mask, col] = 999
    q = cx_pack(altered, cell)
    for field in ['train_cohort', 'test_cohort', 'cell_pool']:
        pd.testing.assert_frame_equal(p[field], q[field])
    out = cx_launch(p, 'validation_ridge', 'ridge')
    d = pd.DataFrame(out['predictions']).set_index(KEYS)
    ref, fallback = cx_reference('M6'), cx_reference('M2')
    missing = d.prediction.isna()
    d.loc[missing, 'prediction'] = fallback.loc[d.index[missing], 'prediction']
    delta = float(np.max(np.abs(d.prediction - ref.loc[d.index, 'prediction'])))
    mismatch = int((d.selected_penalty != ref.loc[d.index, 'selected_penalty']).sum())
    assert delta <= 1e-10 and mismatch == 0, (delta, mismatch)
    # Genuine subprocess poison test: reject an outer-test target column.
    poison = pickle.loads(pickle.dumps(p))
    poison['test_cohort']['heading_doy'] = 999
    try:
        cx_launch(poison, 'validation_poison', 'ridge')
    except RuntimeError as exc:
        assert 'isolation violation' in str(exc)
    else:
        raise AssertionError('Target-column poison accepted')
    cx_json(RUN / 'validation.json', {'status': 'PASS', 'cell': cell, 'max_prediction_diff': delta,
                                    'penalty_mismatches': mismatch, 'parent_poison_invariant': True,
                                    'worker_target_column_rejected': True, 'sandbox_reads_denied': True})
    print(json.dumps(json.loads((RUN / 'validation.json').read_text())), flush=True)


def cx_run():
    cx_verify()
    cx_baseline_check()
    assert json.loads((RUN / 'validation.json').read_text())['status'] == 'PASS'
    if PRED.exists():
        raise RuntimeError('Predictions already exist')
    tables = R.load_tables('dw2')
    m2, m6 = cx_reference('M2'), cx_reference('M6')
    rows, jobs = [], []
    start = time.monotonic()
    for cell in tables['outer'].cell_id:
        cx_verify()
        if time.monotonic() - start > 3 * 3600:
            raise RuntimeError('Budget exhausted; incomplete, do not evaluate')
        p = cx_pack(tables, cell)
        try:
            out = cx_launch(p, 'candidate_' + cell, 'median')
            dr = out['predictions']
            jobs.append({'cell': cell, 'status': 'OK', 'seconds': out['elapsed_seconds'], 'pack_sha256': out['pack_sha256']})
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            jobs.append({'cell': cell, 'status': 'FAILED', 'error': str(exc)})
            dr = [{'cell_id': cell, 'station_id': int(r.station_id), 'year': int(r.year), 'target': 'heading',
                   'model': 'CX01', 'prediction': float(m6.loc[(r.station_id, r.year), 'prediction']),
                   'fallback_used': True, 'selected_penalty': None} for r in p['test_cohort'].itertuples()]
        ok = p['test_cohort'].set_index(KEYS).w_ok
        for r in dr:
            key = (r['station_id'], r['year'])
            if not ok.loc[key]:
                r['prediction'], r['fallback_used'], r['fallback_reason'] = float(m2.loc[key, 'prediction']), True, 'weather_missing_M2'
            elif jobs[-1]['status'] == 'FAILED':
                r['fallback_reason'] = 'computational_M6'
            else:
                assert r['prediction'] is not None and np.isfinite(r['prediction'])
                r['fallback_reason'] = ''
        rows.extend(dr)
        cx_json(RUN / 'jobs.json', jobs)
        print(cell, jobs[-1]['status'], len(rows), flush=True)
    cx_verify()
    d = pd.DataFrame(rows)
    assert len(d) == 426 and not d.duplicated(KEYS).any()
    assert set(map(tuple, d[KEYS].values)) == set(map(tuple, tables['cohort'][KEYS].values))
    assert np.isfinite(d.prediction).all()
    temp = PRED.with_suffix('.tmp')
    d.to_csv(temp, index=False)
    os.replace(temp, PRED)
    cx_json(RUN / 'prediction_seal.json', {'sha256': cx_hash(PRED), 'manifest_sha256': cx_hash(RUN / 'manifest.json'),
                                         'sealed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                                         'elapsed_seconds': time.monotonic() - start, 'rows': len(d)})
    print('Predictions sealed; evaluate in a separate command.', flush=True)


def cx_evaluate():
    cx_verify()
    seal = json.loads((RUN / 'prediction_seal.json').read_text())
    assert seal['sha256'] == cx_hash(PRED)
    p = pd.read_csv(PRED)
    coh = pd.read_csv(ROOT / 'results/tables/ext_DW2_cohort.csv')
    cl = pd.read_csv(ROOT / 'results/tables/ext_DW4_clusters.csv')
    ref = cx_reference('M6').reset_index()
    d = pd.concat([p, ref], ignore_index=True)[KEYS + ['prediction', 'model']]
    d = d.merge(coh[KEYS + ['heading_doy']], on=KEYS, validate='many_to_one').rename(columns={'heading_doy': 'observed'})
    d = d.merge(cl[['station_id', 'cluster_id']], on='station_id', validate='many_to_one')
    metrics = []
    for name, g in d.groupby('model'):
        e = g.prediction - g.observed
        metrics.append({'model': name, 'n': len(g), 'mae': float(abs(e).mean()), 'rmse': float(np.sqrt(np.mean(e**2))),
                        'bias': float(e.mean()), 'within3': float((abs(e) <= 3).mean()),
                        'within6': float((abs(e) <= 6).mean()), 'less6': float((abs(e) < 6).mean())})
    contrast = G.contrast(d, 'M6', 'CX01')
    jobs = json.loads((RUN / 'jobs.json').read_text())
    out = {'exploratory': True, 'metrics': metrics, 'contrast': contrast,
           'continuation_rule_met': bool(contrast['point_delta'] >= .25 and contrast['years_b_better'] >= 4),
           'fallback_counts': p.fallback_reason.fillna('none').value_counts().to_dict(),
           'failed_jobs': sum(j['status'] != 'OK' for j in jobs), 'successful_jobs': sum(j['status'] == 'OK' for j in jobs),
           'prediction_sha256': cx_hash(PRED), 'evaluation_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    if out['successful_jobs'] == 0:
        out['continuation_rule_met'] = False
        out['invalid_candidate'] = 'All fits failed; fallback-only, not a model result'
    cx_json(RUN / 'verdict.json', out)
    pd.DataFrame(metrics).to_csv(ROOT / 'results/tables/ext_CX01_metrics.csv', index=False)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['freeze', 'validate', 'run', 'eval', 'worker'])
    ap.add_argument('--pack'); ap.add_argument('--output'); ap.add_argument('--mode', choices=['ridge', 'median'])
    args = ap.parse_args()
    if args.action == 'worker':
        cx_worker(args.pack, args.output, args.mode)
    else:
        {'freeze': cx_freeze, 'validate': cx_validate, 'run': cx_run, 'eval': cx_evaluate}[args.action]()
