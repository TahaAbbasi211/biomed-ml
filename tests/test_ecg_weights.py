import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from biomed.datasets import BaseDataset, MITBIHDataset
from biomed.datasets.mitbih import DS1, DS2
from biomed.evaluation import out_of_fold_proba_multiclass
from biomed.features import ECGBeatFeatures


def _load_select_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "select_ecg_weights.py"
    spec = importlib.util.spec_from_file_location("select_ecg_weights", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_multiclass_grouped_data(n_groups=20, per_group=6, n_classes=4, seed=0):
    rng = np.random.default_rng(seed)
    group_ids = np.arange(n_groups)
    y_group = group_ids % n_classes
    y = np.repeat(y_group, per_group)
    groups = np.repeat([f"rec_{i}" for i in group_ids], per_group)
    # Column 0 encodes the numeric group id so tests can verify no group overlap.
    gid_col = np.repeat(group_ids.astype(float), per_group)[:, None]
    X_signal = rng.normal(size=(len(y), 4)) + y[:, None] * 2.5
    X = np.hstack([gid_col, X_signal])
    return X, y, groups


def test_out_of_fold_proba_multiclass_shape_sum_and_no_leakage():
    X, y, groups = make_multiclass_grouped_data()
    seen_pairs = []

    class GroupCheckingLR:
        def __init__(self):
            self._lr = LogisticRegression(max_iter=1000)
            self._train_groups = None
            self.classes_ = None

        def fit(self, X_tr, y_tr):
            self._train_groups = set(X_tr[:, 0].tolist())
            self._lr.fit(X_tr[:, 1:], y_tr)
            self.classes_ = self._lr.classes_
            return self

        def predict_proba(self, X_te):
            test_groups = set(X_te[:, 0].tolist())
            assert self._train_groups.isdisjoint(test_groups)
            seen_pairs.append((self._train_groups, test_groups))
            return self._lr.predict_proba(X_te[:, 1:])

    proba = out_of_fold_proba_multiclass(
        GroupCheckingLR, X, y, groups=groups, n_splits=5, seed=42,
        labels=[0, 1, 2, 3],
    )
    assert proba.shape == (len(y), 4)
    assert len(seen_pairs) == 5
    assert ((proba >= 0.0) & (proba <= 1.0)).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_out_of_fold_proba_multiclass_handles_missing_fold_class():
    # Class 3 exists in only a single group, so the fold holding it out never
    # sees class 3 during training; the helper must still return 4 columns.
    rng = np.random.default_rng(7)
    group_classes = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3]
    per_group = 5
    y = np.repeat(group_classes, per_group)
    groups = np.repeat([f"g{i}" for i in range(len(group_classes))], per_group)
    X = rng.normal(size=(len(y), 4)) + y[:, None] * 2.0

    proba = out_of_fold_proba_multiclass(
        lambda: LogisticRegression(max_iter=1000), X, y, groups=groups,
        n_splits=4, seed=0, labels=[0, 1, 2, 3],
    )
    assert proba.shape == (len(y), 4)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba[y == 3, 3] == 0.0).all()


def test_select_ecg_weights_never_touches_ds2(tmp_path, monkeypatch):
    wfdb = pytest.importorskip("wfdb")
    from tests.test_mitbih import PAIRS, write_record

    mod = _load_select_module()
    root = tmp_path / "mitdb"
    ds1_subset = ["101", "106", "108", "109", "112"]
    ds2_subset = ["100", "103"]
    for rec in ds1_subset + ds2_subset:
        write_record(root, rec, PAIRS)

    monkeypatch.setattr(
        MITBIHDataset, "named_splits", {"DS1": ds1_subset, "DS2": ds2_subset}
    )

    loaded_records = []
    orig_beats = MITBIHDataset._beats_of_record

    def spy_beats(self, rec):
        loaded_records.append(rec)
        return orig_beats(self, rec)

    monkeypatch.setattr(MITBIHDataset, "_beats_of_record", spy_beats)

    ds = MITBIHDataset(root=root, subset="DS1", use_cache=False)
    out_json = tmp_path / "ecg_weights_ds1.json"
    grid = mod.build_weight_grid(s_weights=[1.0, 2.0], v_weights=[0.5, 1.0])
    result = mod.select_ecg_weights(
        dataset=ds,
        features=ECGBeatFeatures(),
        model_factory=lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        grid=grid,
        n_splits=3,
        seed=42,
        output_path=out_json,
    )

    assert set(loaded_records) == set(ds1_subset)
    assert set(loaded_records) <= set(DS1)
    assert set(loaded_records).isdisjoint(DS2)
    assert set(result["ds1_groups"]) <= set(DS1)
    assert set(result["ds1_groups"]).isdisjoint(DS2)

    assert out_json.exists()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["seed"] == 42
    assert saved["grid"] == grid
    assert len(saved["scores"]) == len(grid)
    assert saved["best_weights"][3] == 0.0
    assert saved["macro_labels"] == [0, 1, 2]
    assert wfdb is not None


def test_select_ecg_weights_rejects_ds2_records(tmp_path):
    mod = _load_select_module()

    class LeakyDataset(BaseDataset):
        name = "leaky"

        def load(self):
            rng = np.random.default_rng(0)
            groups = np.repeat(["101", "106", "108", "100"], 10)  # 100 is DS2
            y = np.tile([0, 1, 2, 0, 2], 8)
            X = rng.normal(size=(40, 202))
            return X, y, groups

    with pytest.raises(ValueError, match="DS2"):
        mod.select_ecg_weights(
            dataset=LeakyDataset(),
            features=ECGBeatFeatures(),
            model_factory=lambda: LogisticRegression(max_iter=500),
            grid=[[1.0, 1.0, 1.0, 0.0]],
            n_splits=3,
            output_path=tmp_path / "should_not_exist.json",
        )
