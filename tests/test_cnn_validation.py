"""A small cohort is never a reason to split a subject across folds."""
import numpy as np
import pytest

from biomed.data import SignalBatch
from biomed.evaluation.holdout import fit_partition
from biomed.features.signal import SignalWaveformFeatures
from biomed.models.torch_cnn import TorchCNN1DClassifier, _make_val_split


@pytest.mark.parametrize("n", [2, 3, 4, 10])
def test_seeded_group_split(n):
    g = np.repeat(np.arange(1, n+1), 20)
    y = np.tile([0, 1], n*10)
    tr, va, info = _make_val_split(y, g, .2, 42, return_info=True)
    assert info["strategy"] == "StratifiedGroupKFold"
    assert info["subject_overlap"] == []
    assert info["n_train_subjects"] + info["n_validation_subjects"] == n
    assert len(va) and set(g[tr]).isdisjoint(g[va])
    np.testing.assert_array_equal(np.sort(np.r_[tr, va]), np.arange(len(y)))
    a, b = _make_val_split(y, g, .2, 42)
    np.testing.assert_array_equal(tr, a)
    np.testing.assert_array_equal(va, b)
    if n == 3:
        from sklearn.model_selection import StratifiedShuffleSplit
        a, b = next(StratifiedShuffleSplit(1, test_size=.2, random_state=42).split(g, y))
        assert set(g[a]) & set(g[b]) == {1, 2, 3}


@pytest.mark.parametrize("g,y", [([1], [1]), ([1]*10, [0, 1]*5), ([1, 2], [0, 1]),
                                 ([1, 1, 2, 2], [0, 0, 1, 1])])
def test_impossible_group_validation(g, y):
    with pytest.warns(UserWarning, match="disabled"):
        tr, va, info = _make_val_split(y, g, .2, 42, return_info=True)
    assert len(tr) == len(y) and not len(va)
    assert not info["early_stopping_enabled"] and info["fallback_reason"]
    with pytest.raises(ValueError):
        _make_val_split(y, g, .2, 42, strict=True)


@pytest.mark.parametrize("n", [2, 3, 10])
def test_concentrated_rare_class_stays_in_training(n):
    g = np.repeat(np.arange(n), 10)
    y = np.zeros(len(g), dtype=int)
    y[0] = 1
    tr, va, info = _make_val_split(y, g, .2, 42, return_info=True)
    assert 0 in tr and len(va) and not y[va].any()
    assert info["fallback_reason"] and set(g[tr]).isdisjoint(g[va])


@pytest.mark.parametrize("bad", [[1], [1, None], [np.nan, 2], ["", "b"], [[1], [2]]])
def test_malformed_groups_even_when_disabled(bad):
    with pytest.raises(ValueError):
        _make_val_split([0, 1], bad, 0, 42)


def test_validation_disabled_and_ungrouped():
    y = np.tile([0, 1], 12)
    _, va, info = _make_val_split(y, y, 0, 42, return_info=True)
    assert not len(va) and info["strategy"] == "disabled"
    _, va, info = _make_val_split(y, None, .25, 42, return_info=True)
    assert len(va) == 6 and info["subject_overlap"] is None


def test_cnn_fold_normalization_and_replay():
    pytest.importorskip("torch")
    g = np.repeat([1, 2, 3], 8)
    y = np.tile([0, 2], 12)
    tr, va = _make_val_split(y, g, .2, 42)
    sig = np.random.default_rng(42).normal(size=(24, 64)).astype("f")
    sig[va] += 100
    aux = sig[:, :2]
    batch = SignalBatch(sig, aux)

    def build():
        return TorchCNN1DClassifier(epochs=2, channels=(3, 4, 5), device="cpu",
                                    batch_size=8, val_fraction=.2, normalize_signal=True)

    m = build().fit(batch, y, groups=g)
    assert m.signal_mean_.item() == pytest.approx(sig[tr].mean(), abs=1e-6)
    np.testing.assert_allclose(m.aux_mean_[0], aux[tr].mean(0))
    assert m.validation_info_["completed_epochs"] == 2
    assert m.validation_info_["best_epoch"] in (1, 2)
    assert m.validation_info_["subject_overlap"] == []
    p = m.predict_proba(batch)
    assert p.shape == (len(y), len(m.classes_))
    np.testing.assert_allclose(p, build().fit(batch, y, groups=g).predict_proba(batch))
    fe = SignalWaveformFeatures(normalize="fold")
    m = build().set_params(normalize_signal=False)
    fit_partition(m, fe, sig, y, g, g)
    assert fe.normalize == "none" and fe.mean_ is None
    assert m.signal_mean_.item() == pytest.approx(sig[tr].mean(), abs=1e-6)


def test_calibrated_waveform_normalization_is_per_clone():
    pytest.importorskip("torch")
    from biomed.models.calibrated import GroupAwareCalibratedClassifier

    groups = np.repeat(np.arange(6), 8)
    target = np.tile([0, 1], 24)
    X = np.repeat(groups[:, None], 64, axis=1).astype("f")
    fe = SignalWaveformFeatures(normalize="fold")
    base = TorchCNN1DClassifier(epochs=1, channels=(3, 4, 5), device="cpu", val_fraction=.2)
    model = GroupAwareCalibratedClassifier(base, ensemble=True)
    fit_partition(model, fe, X, target, groups, groups)
    for audit, estimator in zip(model.split_audit_, model.fold_models_):
        used = np.isin(groups, audit["train_subjects"])
        tr, va = _make_val_split(target[used], groups[used], .2, 42)
        assert estimator.signal_mean_.item() == pytest.approx(X[used][tr].mean())
        assert set(groups[used][tr]).isdisjoint(groups[used][va])
        assert set(groups[used]).isdisjoint(audit["validation_subjects"])
    p = model.predict_proba(fe.transform(X, groups))
    np.testing.assert_allclose(p.sum(1), 1)
