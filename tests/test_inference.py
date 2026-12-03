import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from biomed.features import StatsFeatures
from biomed.inference import (load_bundle, parse_signal, predict_positive_proba,
                              predict_proba, split_segments)


def test_parse_signal_handles_mixed_separators():
    assert parse_signal("1, 2;3\n4 5").tolist() == [1, 2, 3, 4, 5]


def test_parse_signal_rejects_text():
    with pytest.raises(ValueError):
        parse_signal("1 2 abc")


def test_split_segments_drops_remainder():
    seg = split_segments(np.arange(400.0))
    assert seg.shape == (2, 178)


def test_split_segments_too_short():
    with pytest.raises(ValueError):
        split_segments(np.arange(10.0))


def _make_bundle(n_classes=2, seed=0):
    rng = np.random.default_rng(seed)
    n_samples = 30 * n_classes
    y = np.repeat(np.arange(n_classes), 30)
    scales = (1.0 + 3.0 * y)[:, None]
    segments = rng.normal(size=(n_samples, 178)) * scales
    fe = StatsFeatures()
    model = LogisticRegression(max_iter=1000).fit(fe.transform(segments), y)
    return {"features": fe, "model": model, "segment_len": 178}, segments


def test_predict_proba_returns_full_matrix_and_supports_class_index():
    bundle, segments = _make_bundle(n_classes=3)
    full = predict_proba(bundle, segments[:5])
    assert full.shape == (5, 3)
    assert np.allclose(full.sum(axis=1), 1.0)
    col2 = predict_proba(bundle, segments[:5], class_index=2)
    assert col2.shape == (5,)
    assert np.allclose(col2, full[:, 2])


def test_predict_positive_proba_matches_class_one(tmp_path):
    bundle, segments = _make_bundle(n_classes=2)
    path = tmp_path / "bundle.joblib"
    joblib.dump(bundle, path)
    loaded = load_bundle(path)

    full = predict_proba(loaded, segments[:6])
    pos = predict_positive_proba(loaded, segments[:6])
    assert full.shape == (6, 2)
    assert pos.shape == (6,)
    assert np.allclose(pos, full[:, 1])
    assert np.allclose(pos, predict_proba(loaded, segments[:6], class_index=1))
