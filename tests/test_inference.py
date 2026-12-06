import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from biomed.features import ECGBeatFeatures, StatsFeatures
from biomed.inference import (load_bundle, parse_ecg_beats, parse_signal,
                              predict_classes, predict_positive_proba,
                              predict_proba, split_segments)
from biomed.models import WeightedDecisionClassifier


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


def test_parse_ecg_beats_formats_and_validation():
    row_200 = " ".join(["0.5"] * 200)
    two_rows_200 = f"{row_200}\n{row_200.replace(' ', ',')}"
    parsed_200 = parse_ecg_beats(two_rows_200, beat_len=200, prev_rr=300.0, next_rr=360.0)
    assert parsed_200.shape == (2, 202)
    assert parsed_200[:, 200:].tolist() == [[300.0, 360.0], [300.0, 360.0]]

    row_202 = " ".join(["0.1"] * 200 + ["250", "400"])
    parsed_202 = parse_ecg_beats(row_202)
    assert parsed_202.shape == (1, 202)
    assert parsed_202[0, 200:].tolist() == [250.0, 400.0]

    flat_200 = "\n".join(["0.2"] * 200)
    assert parse_ecg_beats(flat_200, prev_rr=280.0, next_rr=290.0).shape == (1, 202)

    flat_202 = "\n".join(["0.2"] * 200 + ["280", "290"])
    parsed_flat_202 = parse_ecg_beats(flat_202)
    assert parsed_flat_202.shape == (1, 202)
    assert parsed_flat_202[0, 200:].tolist() == [280.0, 290.0]

    with pytest.raises(ValueError):
        parse_ecg_beats("1 2 3")
    with pytest.raises(ValueError):
        parse_ecg_beats("1 2 abc")
    with pytest.raises(ValueError):
        parse_ecg_beats(row_200, prev_rr=0.0, next_rr=288.0)
    with pytest.raises(ValueError):
        parse_ecg_beats(" ".join(["0.1"] * 200 + ["0", "300"]))


def test_predict_classes_and_groups_forwarding():
    rng = np.random.default_rng(0)
    beats = rng.normal(size=(12, 200))
    rr = np.tile([[300.0, 300.0]], (12, 1))
    X = np.hstack([beats, rr])
    y = np.array([0, 1, 2] * 4)
    groups = np.repeat(["rec0", "rec1"], 6)

    fe = ECGBeatFeatures()
    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    base.fit(fe.transform(X, groups), y)
    weighted = WeightedDecisionClassifier(base, weights=[1.0, 1.0, 0.0])
    weighted.classes_ = base[-1].classes_
    bundle = {"features": fe, "model": weighted, "segment_len": 200}

    proba = predict_proba(bundle, X, groups=groups)
    preds = predict_classes(bundle, X, groups=groups)
    assert proba.shape == (12, 3)
    assert 2 not in set(preds)
