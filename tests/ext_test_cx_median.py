"""Small checks of the estimator and isolation boundary, no benchmark training."""
import json
import pathlib
import numpy as np
import pytest
from src.ext_cx_median import cx_median_factory, cx_verify, cx_hash


def test_cx_median_not_mean():
    x = np.zeros((5, 1))
    y = np.array([0., 0., 0., 0., 100.])
    pred = cx_median_factory(.1).fit(x, y).predict(x)
    assert np.max(abs(pred)) < 1e-9


def test_cx_gate_refuses_missing_and_changed(tmp_path):
    with pytest.raises(RuntimeError):
        cx_verify(tmp_path)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'files': {}}))
    (tmp_path / 'GO.flag').write_text(cx_hash(manifest))
    cx_verify(tmp_path)
    manifest.write_text(json.dumps({'files': {}, 'changed': True}))
    with pytest.raises(RuntimeError):
        cx_verify(tmp_path)
