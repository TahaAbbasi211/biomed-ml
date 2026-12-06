import numpy as np

from biomed.data import SignalBatch
from biomed.features import (ECGBeatFeatures, ECGBeatRichFeatures,
                             ECGRhythmFeatures)


def make_x(n=6, seed=0, rr=None):
    rng = np.random.default_rng(seed)
    beats = rng.normal(size=(n, 200))
    rr = np.tile([[400.0, 400.0]], (n, 1)) if rr is None else np.asarray(rr, float)
    return np.hstack([beats, rr])


def test_feature_count_and_names():
    f = ECGBeatFeatures()
    out = f.transform(make_x(30, rr=np.random.default_rng(1).integers(250, 500, (30, 2))))
    assert out.shape == (30, 57)
    assert len(f.feature_names) == 57
    assert len(set(f.feature_names)) == 57
    assert np.isfinite(out).all()


def test_rr_relative_to_median_of_each_record():
    prev = [400, 400, 800, 300, 300, 300]
    nxt = [400, 400, 400, 300, 300, 300]
    X = make_x(rr=np.column_stack([prev, nxt]))
    groups = np.array(["A", "A", "A", "B", "B", "B"])
    f = ECGBeatFeatures()
    out = f.transform(X, groups)
    names = f.feature_names
    assert out[:, names.index("prev_rr_rel")].tolist() == [1, 1, 2, 1, 1, 1]
    assert out[:, names.index("rr_ratio")][2] == 2.0


def test_without_groups_all_beats_are_one_record():
    prev = [400, 400, 800, 300, 300, 300]
    X = make_x(rr=np.column_stack([prev, [400] * 6]))
    out = ECGBeatFeatures().transform(X)
    rel = out[:, ECGBeatFeatures().feature_names.index("prev_rr_rel")]
    assert np.allclose(rel, np.array(prev) / np.median(prev))


def test_amplitude_at_r_peak_and_normalised_shape():
    X = make_x()
    f = ECGBeatFeatures()
    out = f.transform(X)
    names = f.feature_names
    x = X[0, :200] - np.median(X[0, :200])
    assert np.isclose(out[0, names.index("amp_r")], x[90])
    p2p = x.max() - x.min()
    first = names.index("shape_0")
    assert np.allclose(out[0, first:first + 40], x[::5] / (p2p + 1e-8))


def test_wrong_width_still_works_with_custom_window():
    f = ECGBeatFeatures(beat_len=100, r_index=40, width_half=20)
    rng = np.random.default_rng(0)
    X = np.hstack([rng.normal(size=(5, 100)), np.full((5, 2), 300.0)])
    assert f.transform(X).shape == (5, 5 + 12 + 20)


def test_ecg_rhythm_and_rich_features_counts_isolation_and_batch():
    rng = np.random.default_rng(7)
    beats = rng.normal(size=(16, 200))
    rr = rng.integers(240, 420, size=(16, 2)).astype(float)
    X = np.hstack([beats, rr])
    groups = np.repeat(["rec_A", "rec_B"], 8)

    rhythm = ECGRhythmFeatures()
    R = rhythm.transform(X, groups)
    assert R.shape == (16, 15)
    assert len(rhythm.feature_names) == 15
    assert len(set(rhythm.feature_names)) == 15
    assert np.isfinite(R).all()

    rich = ECGBeatRichFeatures()
    F = rich.transform(X, groups)
    assert F.shape == (16, 90)
    assert len(rich.feature_names) == 90
    assert len(set(rich.feature_names)) == 90
    assert np.isfinite(F).all()

    # Record isolation: altering rec_B must not change rec_A features
    X_mod = X.copy()
    X_mod[8:, :200] += 50.0
    X_mod[8:, 200:] *= 3.0
    F_mod = rich.transform(X_mod, groups)
    assert np.allclose(F[:8], F_mod[:8])

    # SignalBatch compatibility
    batch = SignalBatch(beats, aux=rr)
    assert np.allclose(rhythm.transform(batch, groups), R)
    assert np.allclose(rich.transform(batch, groups), F)

    # Zero-RR and single-beat record safety
    X_zero = np.hstack([rng.normal(size=(1, 200)), [[0.0, 0.0]]])
    assert np.isfinite(rhythm.transform(X_zero, np.array(["solo"]))).all()
    assert np.isfinite(rich.transform(X_zero, np.array(["solo"]))).all()
