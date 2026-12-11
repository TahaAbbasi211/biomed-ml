import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from biomed import pipeline
from biomed.data import SignalBatch
from biomed.datasets import BaseDataset, MITBIHDataset
from biomed.features import ECGBeatDualRichFeatures, ECGBeatRichFeatures
from biomed.models import (
    GroupAwareCalibratedClassifier,
    WeightedDecisionClassifier,
    brier_score_multiclass,
    expected_calibration_error,
)


def _load_tune_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "tune_ecg_class_s.py"
    spec = importlib.util.spec_from_file_location("tune_ecg_class_s", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mitbih_dual_lead_loading_channel_order_and_cache(tmp_path):
    wfdb = pytest.importorskip("wfdb")
    from tests.test_mitbih import PAIRS, write_record

    root = tmp_path / "mitdb"
    write_record(root, "100", PAIRS, sig_names=("MLII", "V1"))
    write_record(root, "114", PAIRS, sig_names=("V5", "MLII"))
    write_record(root, "124", PAIRS, sig_names=("MLII", "V4"))

    # Empty extra_leads behaves identically to None (no duplicate cache)
    X_single, _, _ = MITBIHDataset(root=root, records=["100"], use_cache=True).load()
    X_empty, _, _ = MITBIHDataset(
        root=root, records=["100"], extra_leads=[], use_cache=True
    ).load()
    assert np.array_equal(X_single, X_empty)
    assert len(list(tmp_path.glob("beats_cache_*.npz"))) == 1

    # Dual-lead loading keeps MLII in channel 0 even when reversed (rec 114)
    ds_dual = MITBIHDataset(
        root=root,
        records=["100", "114", "124"],
        extra_leads=["secondary"],
        use_cache=True,
        as_batch=True,
    )
    batch, y, g = ds_dual.load()
    assert isinstance(batch, SignalBatch)
    assert batch.shape == (15, 2, 200)
    assert batch.aux.shape == (15, 2)
    assert batch.signal_names == ["MLII", "secondary"]
    assert len(y) == 15 and set(g) == {"100", "114", "124"}
    assert len(list(tmp_path.glob("beats_cache_*.npz"))) == 2

    # Spike is in MLII (ch 0), while secondary precordial lead (ch 1) stays small noise
    ch0_peak = np.abs(batch.signals[:, 0, 88:93]).max(axis=1)
    ch1_peak = np.abs(batch.signals[:, 1, 88:93]).max(axis=1)
    assert (ch0_peak > 0.15).all()
    assert (ch1_peak < 0.05).all()
    assert (ch0_peak > 3.0 * ch1_peak).all()
    assert wfdb is not None


def test_ecg_beat_dual_rich_features_shape_names_isolation_and_validation():
    rng = np.random.default_rng(12)
    b1 = rng.normal(size=(16, 200))
    b2 = rng.normal(size=(16, 200))
    rr = rng.integers(240, 420, size=(16, 2)).astype(float)
    groups = np.repeat(["rec_A", "rec_B"], 8)

    batch = SignalBatch(
        np.stack([b1, b2], axis=1),
        aux=rr,
        signal_names=["MLII", "secondary"],
        aux_names=["prev_rr", "next_rr"],
    )
    X_2d = np.hstack([b1, b2, rr])

    fe_dual = ECGBeatDualRichFeatures()
    fe_single = ECGBeatRichFeatures()
    F_batch = fe_dual.transform(batch, groups)
    F_2d = fe_dual.transform(X_2d, groups)
    F_lead1 = fe_single.transform(SignalBatch(b1, aux=rr), groups)

    assert F_batch.shape == (16, 171)
    assert len(fe_dual.feature_names) == 171
    assert len(set(fe_dual.feature_names)) == 171
    assert np.isfinite(F_batch).all()
    assert np.allclose(F_batch, F_2d)
    assert np.allclose(F_batch[:, :90], F_lead1)

    # Record isolation: altering rec_B does not alter rec_A
    X_mod = X_2d.copy()
    X_mod[8:, :400] += 25.0
    X_mod[8:, 400:] *= 2.5
    F_mod = fe_dual.transform(X_mod, groups)
    assert np.allclose(F_batch[:8], F_mod[:8])

    # Single-lead inputs must raise a clear ValueError
    with pytest.raises(ValueError, match="2 signal channels"):
        fe_dual.transform(SignalBatch(b1, aux=rr), groups)
    with pytest.raises(ValueError, match="402 columns"):
        fe_dual.transform(np.hstack([b1, rr]), groups)


def test_group_aware_calibrated_classifier_methods_no_leakage_and_metrics():
    rng = np.random.default_rng(7)
    n_groups, per_group, n_classes = 18, 8, 3
    gids = np.arange(n_groups)
    y = np.repeat(gids % n_classes, per_group)
    groups = np.repeat([f"pat_{i}" for i in gids], per_group)
    X = np.hstack([
        np.repeat(gids.astype(float), per_group)[:, None],
        rng.normal(size=(len(y), 4)) + y[:, None] * 2.0,
    ])

    seen_splits = []

    class GroupCheckingLR:
        def __init__(self):
            self._lr = LogisticRegression(max_iter=1000)
            self._tr_g = None
            self.classes_ = None

        def fit(self, X_tr, y_tr):
            self._tr_g = set(X_tr[:, 0].tolist())
            self._lr.fit(X_tr[:, 1:], y_tr)
            self.classes_ = self._lr.classes_
            return self

        def predict_proba(self, X_te):
            te_g = set(X_te[:, 0].tolist())
            if self._tr_g is not None and not te_g.issubset(self._tr_g):
                assert self._tr_g.isdisjoint(te_g)
                seen_splits.append((self._tr_g, te_g))
            return self._lr.predict_proba(X_te[:, 1:])

        def get_params(self, deep=True):
            return {}

    for method in ("temperature", "sigmoid", "isotonic"):
        cal = GroupAwareCalibratedClassifier(
            GroupCheckingLR(), method=method, n_splits=3, random_state=42
        )
        cal.fit(X, y, groups=groups)
        p = cal.predict_proba(X)
        assert p.shape == (len(y), 3)
        assert np.allclose(p.sum(axis=1), 1.0)
        assert ((p >= 0.0) & (p <= 1.0)).all()
        assert (cal.predict(X) == y).mean() > 0.75

    assert len(seen_splits) == 9  # 3 methods * 3 internal folds

    cal_ens = GroupAwareCalibratedClassifier(
        LogisticRegression(max_iter=1000),
        method="temperature",
        n_splits=3,
        random_state=42,
        ensemble=True,
    ).fit(X[:, 1:], y, groups=groups)
    p_ens = cal_ens.predict_proba(X[:, 1:])
    assert p_ens.shape == (len(y), 3)
    assert np.allclose(p_ens.sum(axis=1), 1.0)

    ece = expected_calibration_error(y, p_ens)
    ece_c1 = expected_calibration_error(y, p_ens, class_index=1)
    brier = brier_score_multiclass(y, p_ens)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= ece_c1 <= 1.0
    assert 0.0 <= brier <= 2.0

    with pytest.raises(ValueError, match="Unknown calibration method"):
        GroupAwareCalibratedClassifier(LogisticRegression(), method="bad").fit(X, y)
    with pytest.raises(ValueError, match="n_splits"):
        GroupAwareCalibratedClassifier(LogisticRegression(), n_splits=1).fit(X, y)


def test_pipeline_supports_calibration_and_dual_rich_features(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    n_groups, per = 18, 6
    y = np.repeat(np.arange(n_groups) % 3, per)
    groups = np.repeat([f"rec_{i}" for i in range(n_groups)], per)
    beats1 = rng.normal(size=(len(y), 200))
    beats2 = rng.normal(size=(len(y), 200))
    beats1[y == 2, 85:95] += 4.0
    beats2[y == 1, 35:50] += 3.0
    rr = np.tile([[300.0, 300.0]], (len(y), 1))
    rr[y == 1, 0] = 210.0

    class DualFakeDataset(BaseDataset):
        name = "dual_fake"

        def load(self):
            return SignalBatch(np.stack([beats1, beats2], axis=1), aux=rr), y, groups

    assert "ecg_beat_dual_rich" in pipeline.FEATURES
    cfg_factory = {
        "model": {
            "name": "logreg",
            "calibration": {"method": "sigmoid", "n_splits": 3, "random_state": 0},
            "decision_weights": [1.0, 2.0, 1.0],
        }
    }
    wrapped = pipeline.make_model_factory(cfg_factory)()
    assert isinstance(wrapped, WeightedDecisionClassifier)
    assert isinstance(wrapped.base, GroupAwareCalibratedClassifier)

    monkeypatch.setitem(pipeline.DATASETS, "dual_fake", DualFakeDataset)
    cfg = {
        "experiment": "test_dual_cal",
        "task": "multiclass",
        "labels": [0, 1, 2],
        "macro_labels": [0, 1, 2],
        "dataset": {"name": "dual_fake"},
        "features": [{"name": "ecg_beat_dual_rich"}],
        "model": {
            "name": "ecg_rf",
            "calibration": {"method": "temperature", "n_splits": 3, "random_state": 42},
            "decision_weights": [1.0, 1.5, 1.0],
        },
        "cv": {"n_splits": 3, "seed": 42, "grouped": True},
        "output_dir": str(tmp_path),
    }
    folds, summary = pipeline.run_experiment(cfg, save=True)
    assert len(folds) == 3
    assert summary["macro_f1"] > 0.7
    assert (tmp_path / "test_dual_cal" / "summary.json").exists()


def test_tune_ecg_class_s_rejects_ds2_records_and_writes_outputs(tmp_path):
    mod = _load_tune_module()

    class LeakyDS2Dataset(BaseDataset):
        name = "leaky"

        def load(self):
            rng = np.random.default_rng(0)
            groups = np.repeat(["101", "106", "108", "100"], 8)  # 100 is in DS2
            y = np.tile([0, 1, 2, 0], 8)
            batch = SignalBatch(rng.normal(size=(32, 1, 200)), aux=np.full((32, 2), 300.0))
            return batch, y, groups

    with pytest.raises(ValueError, match="DS2"):
        mod.run_ds1_stage_b_tuning(
            models=("hist_gb",),
            n_splits=2,
            dataset=LeakyDS2Dataset(),
            out_json=tmp_path / "nope.json",
            out_fig=tmp_path / "nope.png",
        )

    class CleanSynthDS1(BaseDataset):
        def __init__(self, dual=False):
            self.dual = dual

        def load(self):
            rng = np.random.default_rng(9)
            recs = ["101", "106", "108", "109", "112", "114"]
            per = 12
            groups = np.repeat(recs, per)
            y = np.tile([0, 0, 0, 1, 2, 0], len(recs) * 2)
            b1 = rng.normal(size=(len(y), 200))
            b2 = rng.normal(size=(len(y), 200))
            rr = np.full((len(y), 2), 320.0)
            rr[y == 1, 0] = 220.0
            sigs = np.stack([b1, b2], axis=1) if self.dual else b1[:, None, :]
            return SignalBatch(sigs, aux=rr), y, groups

    out_json = tmp_path / "stage_b.json"
    out_fig = tmp_path / "stage_b.png"
    payload = mod.run_ds1_stage_b_tuning(
        models=("rf_dual",),
        n_splits=2,
        seed=42,
        dataset=CleanSynthDS1(dual=False),
        dual_dataset=CleanSynthDS1(dual=True),
        out_json=out_json,
        out_fig=out_fig,
    )
    assert out_json.exists()
    assert out_fig.exists() and out_fig.stat().st_size > 1000
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert "rf_dual" in saved["models"]
    assert saved["models"]["rf_dual"]["best_weights_sigmoid"][3] == 0.0
    assert payload["weight_f_fixed"] == 0.0
