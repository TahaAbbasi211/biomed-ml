import hashlib
import json
import os
import platform
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import numpy as np

from .config import validate_config
from .data import SignalBatch
from .runs import config_document, population_digest, source
from .datasets.mitbih import DS1, DS2_STRICT, MITBIHDataset
from .evaluation.holdout import fit_partition
from .evaluation.mitbih import resolve_split, validate_identities
from .pipeline import (build_dataset, build_features, load_config, load_experiment_data,
                       make_model_factory, make_target)


def config_digest(cfg):
    encoded = json.dumps(config_document(cfg), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def package_versions():
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "scikit-learn", "joblib", "wfdb"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None  # WFDB is optional for non-ECG demos.
    return versions


def train_final_model(cfg):
    """Export a training-only fit for ECG. Other datasets retain full-data demos."""
    dataset = build_dataset(cfg["dataset"])
    ev = cfg.get("evaluation") or {}
    if isinstance(dataset, MITBIHDataset) and ev.get("type") != "holdout":
        if dataset.subset != "DS1" or dataset.records is not None:
            raise ValueError("MIT-BIH export requires subset DS1 or an explicit holdout")
    validate_config(cfg)
    if ev.get("type") == "nested_cv":
        raise ValueError("Nested CV estimates a selection procedure. Export a fixed model configuration.")
    if ev.get("type") == "holdout" and not isinstance(dataset, MITBIHDataset):
        raise ValueError("Explicit training data are required for non-ECG holdout export")
    X, y, groups, metadata = load_experiment_data(cfg, dataset)
    target = make_target(cfg, y)
    protocol = "full_dataset_demo"
    subjects = groups
    independent = False
    if metadata is not None:
        if ev.get("type") == "holdout":
            split = resolve_split(dataset, ev, metadata, X, target, groups)
            X, target, metadata = X[split.train], target[split.train], metadata[split.train]
            protocol = split.audit["protocol"]
            independent = split.audit["patient_disjoint"]
        else:
            validate_identities(dataset, metadata, X, target, groups)
            protocol = "ds1_only"
            independent = True  # DS2_STRICT is reserved by design.
        groups, subjects = metadata.record_ids, metadata.subject_ids
        if set(np.unique(groups)) != set(DS1):
            raise ValueError(f"Expected all DS1 training records, got {np.unique(groups)}")

    digest = population_digest(X, target, groups, metadata)
    features = build_features(cfg["features"], dataset)
    model = make_model_factory(cfg)()
    fit_partition(model, features, X, target, groups, subjects)
    provenance = {
        "source": source(), "population_sha256": digest,
        "resolved_leads": {k: v for k, v in getattr(dataset, "resolved_leads", {}).items()
                           if k in DS1},
        "experiment": cfg["experiment"], "dataset": dataset.name, "protocol": protocol,
        "training_record_ids": np.unique(groups).tolist() if metadata is not None else None,
        "training_subject_ids": np.unique(subjects).tolist() if metadata is not None else None,
        "n_training_samples": len(target), "config_sha256": config_digest(cfg),
        "versions": package_versions(), "independent_holdout": independent,
        "reserved_strict_records": DS2_STRICT.copy() if metadata is not None else None,
    }
    if metadata is not None:
        provenance["training_sample_sha256"] = hashlib.sha256(
            metadata.sample_ids.tobytes()).hexdigest()
    segment_len = X.signal_len if isinstance(X, SignalBatch) else int(X.shape[1])
    return {
        "model": model,
        "provenance": provenance,
        "features": features,
        "experiment": cfg["experiment"],
        "segment_len": segment_len,
        "task": cfg.get("task", "binary"),
        "dataset": cfg["dataset"]["name"],
        "labels": cfg.get("labels"),
        "model_name": cfg["model"]["name"],
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m biomed.train configs/<name>.yaml")
        return 1
    cfg = load_config(argv[0])
    out = Path("models")
    out.mkdir(exist_ok=True)
    path = out / f"{cfg['experiment']}.joblib"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}. Choose a new experiment name.")
    bundle = train_final_model(cfg)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        staged = Path(temp) / path.name
        joblib.dump(bundle, staged, compress=3)
        os.link(staged, path)
    print("saved", path, f"({path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
