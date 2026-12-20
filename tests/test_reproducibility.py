"""Part 8 contracts. No downloads, clinical fixtures or global environment writes."""
from io import BytesIO
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from biomed import artifacts, compare, inference, pipeline, runs, train
from biomed.config import validate_config
from biomed.data import SignalBatch
from biomed.datasets import CHBMITDataset, MITBIHDataset
from biomed.evaluation._split import input_schema, require_disjoint
from biomed.evaluation.holdout import evaluate_partition, holdout_evaluate
from tests.test_chbmit import _zero_case, write_synthetic_edf
from tests.test_heart import make_heart_csv
from tests.test_mitbih import PAIRS, write_record


@pytest.fixture
def config(tmp_path):
    return dict(experiment="sample", output_dir=tmp_path / "out",
                dataset=dict(name="heart_cleveland", params=dict(path=make_heart_csv(tmp_path / "data.csv"))),
                features=[dict(name="raw")], model=dict(name="logreg"), preprocess="heart_tabular",
                cv=dict(n_splits=3, seed=42, grouped=False))


def test_all_repository_configs_construct():
    for path in (Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"):
        cfg = pipeline.load_config(path)
        dataset = pipeline.build_dataset(cfg["dataset"])
        pipeline.build_features(cfg["features"], dataset)
        pipeline.make_model_factory(cfg)()


@pytest.mark.parametrize("change", [
    {"experiment": "../bad"}, {"experiment": "NUL"}, {"experiment": "x:y"},
    {"evalution": {}}, {"task": "binarry"}, {"features": []}, {"features": [{"nam": "raw"}]},
    {"model": {"name": "logreg", "calibraton": {}}},
    {"model": {"name": "logreg", "decision_weights": [0, 0]}},
    {"labels": [0, 0]}, {"labels": [0, 1], "macro_labels": [1, 2]},
    {"cv": {"n_splits": True}}, {"cv": {"grouped": "false"}}, {"cv": {"repeats": 0}},
    {"dataset": {"name": "chbmit"}}, {"dataset": {"name": "mitbih"}},
    {"evaluation": {"type": "holdout", "test_size": .2}},
])
def test_config_errors_precede_loading(config, change, monkeypatch):
    monkeypatch.setattr(pipeline, "build_dataset", lambda *_: pytest.fail("late validation"))
    with pytest.raises(ValueError):
        pipeline.run_experiment({**config, **change})


def test_duplicate_yaml_keys_rejected(tmp_path):
    path = tmp_path / "input.yaml"
    path.write_text("model:\n  name: logreg\n  name: ecg_rf\n")
    with pytest.raises(ValueError, match="Duplicate YAML"):
        pipeline.load_config(path)


@pytest.mark.parametrize("evaluation", [
    dict(type="holdout", test_size=.3, test_groups=["a"]),
    dict(type="holdout", test_size=-1), dict(type="holdout", train_groups=["a"]),
    dict(type="nested_cv", ci=.95), dict(type="nested_cv", outer_splits=1),
])
def test_incompatible_evaluations(config, evaluation):
    del config["cv"]
    with pytest.raises(ValueError):
        validate_config(dict(config, evaluation=evaluation))


def test_run_replay_and_immutable_directory(config, tmp_path, monkeypatch):
    folds, _ = pipeline.run_experiment(config)
    original = config["output_dir"] / "sample"
    manifest = runs.verify_run(original)
    assert len({r["train_sha256"] for r in manifest["partitions"]}) == len(folds) == 3
    assert manifest["environment"]["packages"]["scikit-learn"]
    assert manifest["source"]["code_sha256"] == runs.source()["code_sha256"]
    runs.main([str(original), "--replay-to", str(tmp_path / "copy")])
    copied = runs.verify_run(tmp_path / "copy/sample")
    assert copied["files"]["folds.csv"] == manifest["files"]["folds.csv"]
    assert copied["partitions"] == manifest["partitions"]
    monkeypatch.setattr(pipeline, "build_dataset", lambda *_: pytest.fail("refitted"))
    with pytest.raises(FileExistsError):
        pipeline.run_experiment(config)
    assert manifest == runs.verify_run(original)


@pytest.mark.parametrize("name", runs.FILES)
def test_mutated_files_rejected(config, name):
    pipeline.run_experiment(config)
    folder = config["output_dir"] / "sample"
    (folder / name).write_bytes(b"{}")
    with pytest.raises(ValueError, match="integrity"):
        runs.verify_run(folder)
    with pytest.raises(ValueError, match="integrity"):
        compare.load_summaries(config["output_dir"])


def test_numeric_class_weights_replay(config, tmp_path):
    config["model"]["params"] = {"class_weight": {0: 1, 1: 2}}
    pipeline.run_experiment(config)
    original = config["output_dir"] / "sample"
    runs.main([str(original), "--replay-to", str(tmp_path / "copy")])
    assert runs.verify_run(tmp_path / "copy/sample")["files"]["folds.csv"] == (
        runs.verify_run(original)["files"]["folds.csv"])
    assert train.config_digest({0: 1}) != train.config_digest({"0": 1})


@pytest.mark.parametrize("field", ["source", "environment", "created_utc", "code_sha256"])
def test_incomplete_provenance(config, field):
    pipeline.run_experiment(config)
    folder = config["output_dir"] / "sample"
    path = folder / "manifest.json"
    manifest = json.loads(path.read_bytes())
    if field == "code_sha256":
        manifest["source"][field] = "invalid"
    else:
        del manifest[field]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        runs.verify_run(folder)


def test_compare_detects_lost_summary(config):
    pipeline.run_experiment(config)
    (config["output_dir"] / "sample/summary.json").unlink()
    with pytest.raises(ValueError, match="summary.json"):
        compare.load_summaries(config["output_dir"])


@pytest.mark.parametrize("fault", ["indices", "short", "empty", "row", "record", "subject"])
def test_partition_guards_precede_fit(fault):
    train_mask = np.array([True, True, False, False])
    test_mask = ~train_mask
    records, subjects = np.arange(4), np.arange(4)
    if fault == "indices":
        train_mask = train_mask.astype(int)
    elif fault == "short":
        test_mask = test_mask[1:]
    elif fault == "empty":
        test_mask[:] = False
    elif fault == "row":
        test_mask[0] = True
    elif fault == "record":
        records[-1] = records[0]
    else:
        subjects[-1] = subjects[0]
    with pytest.raises(ValueError, match="holdout|group overlap"):
        evaluate_partition(lambda: pytest.fail("unexpected model construction"),
                           np.zeros((4, 2)), np.arange(4), records, subjects,
                           train_mask, test_mask, "binary", None, None, None)


def test_replay_rejects_different_source_and_data(config, tmp_path, monkeypatch):
    pipeline.run_experiment(config)
    args = [str(config["output_dir"] / "sample"), "--replay-to", str(tmp_path / "copy")]
    with monkeypatch.context() as m:
        m.setattr(runs, "source", lambda: dict(code_sha256="changed"))
        with pytest.raises(ValueError, match="source"):
            runs.main(args)
    make_heart_csv(tmp_path / "data.csv", seed=3)
    with pytest.raises(ValueError, match="population"):
        runs.main(args)
    assert not (tmp_path / "copy").exists()


def test_failed_serialization_cannot_publish_partial_run(config, monkeypatch):
    monkeypatch.setattr(runs, "environment", lambda: {"bad": np.nan})
    with pytest.raises(ValueError):
        pipeline.run_experiment(config)
    assert not any(config["output_dir"].iterdir())


def test_signal_input_dimensions():
    a = SignalBatch(np.zeros((2, 18, 512)))
    b = SignalBatch(np.zeros((2, 4, 200)), aux=np.zeros((2, 15)))
    assert input_schema(a)["n_features"] == 9216
    assert input_schema(b)["n_features"] == 815
    assert input_schema(b)["signal_shape"] == [4, 200]
    assert input_schema(b)["n_aux"] == 15
    assert artifacts.arrays_digest(b) != artifacts.arrays_digest(b.signals)


def test_noncontiguous_population_hash():
    x = np.arange(600000).reshape(-1, 3)[:, ::2]
    assert artifacts.arrays_digest(x) == artifacts.arrays_digest(x.copy())
    assert artifacts.arrays_digest(x) != artifacts.arrays_digest(x[::-1])


@pytest.mark.parametrize("field", ["test_groups", "train_groups"])
def test_partial_missing_groups_rejected(field):
    groups = np.array(["a", "b", "c"])
    opts = dict(train_groups=["a"], test_groups=["b"])
    opts[field].append("absent")
    with pytest.raises(ValueError, match="absent"):
        holdout_evaluate(lambda: pytest.fail("fit"), np.eye(3), np.arange(3), groups, **opts)


def test_overlap_guard_is_runtime_error():
    with pytest.raises(ValueError, match="overlap"):
        require_disjoint(np.array([1, 2, 1]), [0, 1], [2])


@pytest.mark.parametrize("ev", [dict(type="nested_cv"), dict(type="holdout", test_size=.2)])
def test_no_implicit_full_export(config, ev):
    del config["cv"]
    with pytest.raises(ValueError):
        train.train_final_model(dict(config, evaluation=ev))


def change_preserving_stat(path, before, after):
    stat = path.stat()
    original = path.read_bytes()
    assert before in original and len(before) == len(after)
    path.write_bytes(original.replace(before, after, 1))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_annotations_and_sibling_root_invalidate_cache(tmp_path):
    for sub in ("a", "b"):
        write_record(tmp_path / sub, "100", PAIRS)
        MITBIHDataset(root=tmp_path / sub).load()
    assert len(list(tmp_path.glob("beats_cache*"))) == 2
    path = tmp_path / "a/100.atr"
    # Change one WFDB normal beat type to ventricular, keeping interval bits.
    data = path.read_bytes()
    change_preserving_stat(path, data[:4], data[:3] + bytes([(data[3] & 3) | (5 << 2)]))
    _, y, _ = MITBIHDataset(root=path.parent).load()
    assert y[0] == 2
    assert len(list(tmp_path.glob("beats_cache*"))) == 3


def test_chbmit_hashes_signal_bytes(tmp_path):
    path, _ = _zero_case(tmp_path, "chb01")
    ds = CHBMITDataset(root=tmp_path)
    x, _, _ = ds.load()
    stat = path.stat()
    with path.open("r+b") as f:
        f.seek(-4, 2)
        f.write(b"\x00\x40")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    z, _, _ = ds.load()
    assert len(list(tmp_path.glob("chbmit_cache*"))) == 2
    assert not np.array_equal(x.signals, z.signals)


def test_chbmit_rejects_conflicting_copies(tmp_path):
    path, _ = _zero_case(tmp_path, "chb01")
    x = np.zeros((2, 8*256))
    x[1, 800] = 100
    write_synthetic_edf(path, x, channel_names=["FP1-F7", "FP1-F7"])
    with pytest.raises(ValueError, match="duplicate"):
        CHBMITDataset(root=tmp_path, channels=["FP1-F7"]).load()


def test_cache_no_partial_write_or_replacement(tmp_path, monkeypatch):
    path = tmp_path / "cache.npz"
    with monkeypatch.context() as m:
        def fail(stream, **kwargs):
            stream.write(b"partial")
            raise OSError("disk full")
        m.setattr(np, "savez_compressed", fail)
        with pytest.raises(OSError):
            artifacts.write_cache(path, "a", x=np.ones(1))
    assert not list(tmp_path.iterdir())
    artifacts.write_cache(path, "a", x=np.ones(1))
    artifacts.write_cache(path, "b", x=np.zeros(1))
    assert artifacts.read_cache(path, "a", "x")[0][0] == 1
    np.savez(path, meta="a", checksum="fake", x=np.ones(1))
    with pytest.raises(ValueError, match="integrity"):
        artifacts.read_cache(path, "a", "x")


def test_low_space_skips_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.warns(UserWarning, match="Skipping cache"):
        artifacts.write_cache(tmp_path / "cache.npz", "a", x=np.ones(2))
    assert not list(tmp_path.iterdir())


def test_lead_resolution_and_header_checks(tmp_path, monkeypatch):
    import wfdb
    ds = MITBIHDataset(root=tmp_path, extra_leads=["secondary"])
    for names in (["V1", "V5"], ["MLII"], ["MLII", "MLII"]):
        with pytest.raises(ValueError):
            ds._resolve_channels(names)
    write_record(tmp_path / "raw", "114", PAIRS, sig_names=("V5", "MLII"))
    ds.root = tmp_path / "raw"
    ds.load()
    ds.resolved_leads.clear()
    ds.load()
    assert ds.resolved_leads == {"114": ["MLII", "V5"]}
    for fs, unit in [(250, "mV"), (360, "uV")]:
        record = SimpleNamespace(fs=fs, sig_name=["MLII", "V1"], units=[unit, unit])
        monkeypatch.setattr(wfdb, "read_record", lambda *a, **k: record)
        with pytest.raises(ValueError, match="360"):
            ds._beats_of_record("114")


@pytest.mark.parametrize("bad", ["", "NaN", "1 inf", "1e999", "0"*65])
def test_invalid_signal(bad):
    with pytest.raises(ValueError):
        inference.parse_signal(bad)


def test_bounded_upload_and_parsers(monkeypatch):
    monkeypatch.setattr(inference, "MAX_BYTES", 10)
    f = BytesIO(b"0" * 100)
    with pytest.raises(ValueError):
        inference.read_signal_text(f)
    assert f.tell() == 11
    monkeypatch.setattr(inference, "MAX_VALUES", 2)
    for parse in (inference.parse_signal, inference.parse_ecg_beats):
        with pytest.raises(ValueError, match="Too many"):
            parse("1 2 3")


@pytest.mark.parametrize("wave", [[1, 1], [1, np.inf], [1, 1e250]])
def test_unsafe_uploads(wave):
    with pytest.raises(ValueError):
        inference.check_uploaded_waveforms([wave])


def test_cache_code_digest_changes(tmp_path, monkeypatch):
    f = tmp_path / "signal"
    f.write_bytes(b"fixture")
    args = (tmp_path, [f], artifacts.__file__, dict(v=1), ("numpy",))
    before = artifacts.cache_identity(*args)
    monkeypatch.setattr(artifacts, "code_digest", lambda paths: "different")
    assert artifacts.cache_identity(*args) != before


def test_model_serialization_failure_leaves_no_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "load_config", lambda _: dict(experiment="demo"))
    monkeypatch.setattr(train, "train_final_model", lambda _: {})

    def fail(bundle, path, **kwargs):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(train.joblib, "dump", fail)
    with pytest.raises(OSError):
        train.main(["demo"])
    assert not list(Path("models").iterdir())
