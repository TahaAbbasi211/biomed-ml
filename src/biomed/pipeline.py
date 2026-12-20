import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.pipeline import make_pipeline

from .config import ConfigLoader, validate_config
from .datasets import (BonnEEGDataset, CHBMITDataset, HeartDiseaseDataset,
                       MITBIHDataset)
from .evaluation import (bootstrap_metric_ci, cross_validate,
                         holdout_evaluate, nested_cross_validate)
from .evaluation.holdout import evaluate_partition
from .evaluation.mitbih import protocol_records, resolve_split, validate_identities
from .features import (BandPowerFeatures, CombinedFeatures, ECGBeatDualRichFeatures,
                       ECGBeatFeatures, ECGBeatRichFeatures, ECGRhythmFeatures,
                       EEGComplexityFeatures, MultiChannelEEGFeatures, RawFeatures,
                       SignalWaveformFeatures, StatsFeatures)
from .models import (GroupAwareCalibratedClassifier,
                     WeightedDecisionClassifier, build_model)
from .preprocessing import PREPROCESSORS
from .runs import local_config, population_digest, publish

# Registries: to plug in something new, write its class and add one line here.
DATASETS = {"eeg_bonn": BonnEEGDataset, "heart_cleveland": HeartDiseaseDataset,
            "mitbih": MITBIHDataset, "chbmit": CHBMITDataset}
FEATURES = {"stats": StatsFeatures, "band_power": BandPowerFeatures,
            "eeg_complexity": EEGComplexityFeatures,
            "eeg_multichannel": MultiChannelEEGFeatures,
            "raw": RawFeatures, "ecg_beat": ECGBeatFeatures,
            "ecg_rhythm": ECGRhythmFeatures,
            "ecg_beat_rich": ECGBeatRichFeatures,
            "ecg_beat_dual_rich": ECGBeatDualRichFeatures,
            "signal_waveform": SignalWaveformFeatures}


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return validate_config(yaml.load(f, Loader=ConfigLoader))


def build_dataset(cfg):
    name = cfg["name"]
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {list(DATASETS)}")
    return DATASETS[name](**cfg.get("params", {}))


def build_features(items, dataset=None):
    extractors = []
    for item in items:
        name = item["name"]
        if name not in FEATURES:
            raise KeyError(f"Unknown feature set '{name}'. Available: {list(FEATURES)}")
        params = dict(item.get("params", {}))
        if name == "raw" and "names" not in params and hasattr(dataset, "feature_names"):
            params["names"] = list(dataset.feature_names)
        extractors.append(FEATURES[name](**params))
    return CombinedFeatures(extractors)


def make_feature_factory(cfg, dataset=None):
    """Returns a function that builds a fresh feature extractor."""
    items = cfg["features"]
    return lambda: build_features(items, dataset)


def make_model_builder(cfg):
    """Returns a function `builder(override_params=None)` creating configured models."""
    mcfg = cfg["model"]
    model_name = mcfg["name"]
    model_params = dict(mcfg.get("params") or {})
    cal_cfg = mcfg.get("calibration")
    weights = mcfg.get("decision_weights")
    prep_name = cfg.get("preprocess")
    if prep_name is not None and prep_name not in PREPROCESSORS:
        raise KeyError(f"Unknown preprocessor '{prep_name}'. "
                       f"Available: {list(PREPROCESSORS)}")

    def builder(override_params=None):
        merged = dict(model_params)
        if override_params:
            merged.update(override_params)
        model = build_model(model_name, merged)
        if prep_name is not None:
            model = make_pipeline(PREPROCESSORS[prep_name](), model)
        if cal_cfg:
            model = GroupAwareCalibratedClassifier(model, **dict(cal_cfg))
        if weights is not None:
            model = WeightedDecisionClassifier(model, weights, labels=cfg.get("labels"))
        return model

    return builder


def make_model_factory(cfg):
    """Returns a function that builds a fresh model.

    model.params overrides constructor defaults for the named model.
    model.decision_weights wraps the model so that predictions are
    argmax(probability * weight). 'preprocess' puts a preprocessing step in
    front, inside a Pipeline, so it is fitted again in every fold.
    """
    builder = make_model_builder(cfg)
    return lambda: builder(None)


def make_target(cfg, y):
    """Binary task: 1 for the positive labels, 0 for the rest.
    Multiclass task: the labels as they are."""
    if cfg.get("task", "binary") == "multiclass":
        return np.asarray(y).astype(int)
    positive = cfg["dataset"].get("positive_labels", [1])
    return np.isin(y, positive).astype(int)


def _resolve_groups(spec, dataset):
    """A list of group names, or the name of a split the dataset defines."""
    if isinstance(spec, str):
        splits = getattr(dataset, "named_splits", {})
        if spec not in splits:
            raise KeyError(f"Unknown group set '{spec}'. Available: {list(splits)}")
        return list(splits[spec])
    return spec


def load_experiment_data(cfg, dataset):
    """Keep the original group column for features and attach identities if known."""
    ev = cfg.get("evaluation") or {}
    if "protocol" in ev and (not isinstance(dataset, MITBIHDataset)
                             or ev.get("type") != "holdout"):
        raise ValueError("A named ECG protocol requires a MIT-BIH holdout")
    if isinstance(dataset, MITBIHDataset):
        if ev.get("type") == "holdout":
            protocol_records(dataset, ev)
        X, y, metadata = dataset.load_with_metadata()
        return X, y, metadata.record_ids, metadata
    X, y, groups = dataset.load()
    return X, y, groups, None


def run_evaluation(cfg, factory, F, target, groups, dataset=None,
                   feature_factory=None, model_builder=None, return_oof=False,
                   metadata=None, return_holdout_details=False):
    """Evaluate with cross validation (default), group holdout, or nested CV."""
    common = dict(task=cfg.get("task", "binary"),
                  labels=cfg.get("labels"),
                  macro_labels=cfg.get("macro_labels"),
                  feature_factory=feature_factory)
    ev = cfg.get("evaluation") or {}
    kind = ev.get("type", "cv")
    is_ecg = isinstance(dataset, MITBIHDataset)
    if cfg.get("dataset", {}).get("name") == "mitbih" and not is_ecg:
        raise ValueError("MIT-BIH evaluation requires the dataset and identity metadata")
    if "protocol" in ev and (not is_ecg or kind != "holdout"):
        raise ValueError("A named ECG protocol requires a MIT-BIH holdout")
    if is_ecg and kind == "holdout":
        split = resolve_split(dataset, ev, metadata, F, target, groups)
        result = evaluate_partition(
            factory, F, target, metadata.record_ids, metadata.subject_ids,
            split.train, split.test, return_details=return_holdout_details,
            expected_subject_overlap=split.audit["subject_overlap"], **common)
        folds = result.folds if return_holdout_details else result
        folds.attrs["split_audit"] = split.audit
        return (result, split) if return_holdout_details else folds
    if is_ecg:
        validate_identities(dataset, metadata, F, target, groups)
        common["feature_groups"] = metadata.record_ids
        groups = metadata.subject_ids
    settings = cfg.get("cv", {}) if kind == "cv" else ev
    if isinstance(dataset, (MITBIHDataset, CHBMITDataset, BonnEEGDataset)) and (
            groups is None or settings.get("grouped", True) is not True):
        raise ValueError("Signal experiments require grouped validation")
    if kind == "holdout":
        return holdout_evaluate(
            factory, F, target, groups,
            test_groups=_resolve_groups(ev.get("test_groups"), dataset),
            train_groups=_resolve_groups(ev.get("train_groups"), dataset),
            test_size=ev.get("test_size"),
            seed=ev.get("seed", 42), **common)
    if kind == "nested_cv":
        builder = model_builder if model_builder is not None else make_model_builder(cfg)
        return nested_cross_validate(
            builder, F, target,
            param_grid=ev.get("param_grid"),
            groups=groups,
            outer_splits=ev.get("outer_splits", 5),
            inner_splits=ev.get("inner_splits", 3),
            seed=ev.get("seed", 42),
            grouped=ev.get("grouped", True),
            scoring=ev.get("scoring"),
            return_oof=return_oof, **common)
    if kind != "cv":
        raise ValueError(
            f"Unknown evaluation type '{kind}'. Use 'cv', 'holdout', or 'nested_cv'."
        )
    cv_cfg = cfg.get("cv", {})
    return cross_validate(
        factory, F, target, groups,
        n_splits=cv_cfg.get("n_splits", 5),
        seed=cv_cfg.get("seed", 42),
        grouped=cv_cfg.get("grouped", True),
        repeats=cv_cfg.get("repeats", 1), **common)


def run_experiment(cfg, save=True, *, expected=None):
    """Run one experiment described by a config dict. Returns (folds, summary)."""
    validate_config(cfg)
    if save:
        out = Path(cfg.get("output_dir", "outputs")) / cfg["experiment"]
        if out.exists():
            raise FileExistsError(f"Refusing to overwrite {out}. Choose another output directory.")
    elif expected is not None:
        raise ValueError("A replay requires a fresh output directory")
    dataset = build_dataset(cfg["dataset"])
    factory = make_model_factory(cfg)
    factory()  # Check model options before reading physiological data.
    fe_factory = make_feature_factory(cfg, dataset)
    fe = fe_factory()
    X, y, groups, metadata = load_experiment_data(cfg, dataset)
    target = make_target(cfg, y)

    if save:
        digest = population_digest(X, y, groups, metadata)
        if expected is not None and digest != expected["population_sha256"]:
            raise ValueError("Replay input population changed")
    if fe.is_stateful or metadata is not None:
        data_for_eval = X
        eval_feature_factory = fe_factory
    else:
        data_for_eval = fe.transform(X, groups)
        X = None
        eval_feature_factory = None

    ev = cfg.get("evaluation") or {}
    ev_type = ev.get("type", "cv")
    want_oof = bool(save and ev_type == "nested_cv" and ev.get("n_boot"))
    eval_res = run_evaluation(
        cfg, factory, data_for_eval, target, groups, dataset,
        feature_factory=eval_feature_factory,
        model_builder=(make_model_builder(cfg) if ev_type == "nested_cv" else None),
        return_oof=want_oof,
        metadata=metadata,
    )
    if want_oof:
        folds, oof_data = eval_res
    else:
        folds, oof_data = eval_res, None

    skip = {"repeat", "fold", "n_train", "n_test",
            "outer_n_train", "outer_n_test", "selected_params"}
    metric_cols = [
        c for c in folds.columns
        if c not in skip and pd.api.types.is_numeric_dtype(folds[c])
    ]
    means = folds[metric_cols].mean().round(4).to_dict()
    summary = {k: float(v) for k, v in means.items()}
    if len(folds) > 1:
        stds = folds[metric_cols].std().round(4).to_dict()
        for c in metric_cols:
            summary[f"{c}_std"] = float(stds[c])

    repeats = (cfg.get("cv") or {}).get("repeats", 1)

    if save:
        partitions = folds.attrs["partitions"]
        schema = partitions[0]["model_input"]
        if any(fold["model_input"] != schema for fold in partitions):
            raise ValueError("Inconsistent model input schemas across folds")
        payload = {
            "run_schema": 1,
            "population_sha256": digest,
            "partitions": partitions,
            "resolved_leads": getattr(dataset, "resolved_leads", None),
            "experiment": cfg["experiment"],
            "dataset": cfg["dataset"]["name"],
            "task": cfg.get("task", "binary"),
            "evaluation": ev_type,
            "model": cfg["model"]["name"],
            "decision_weights": cfg["model"].get("decision_weights"),
            "preprocess": cfg.get("preprocess"),
            "n_samples": (int(folds.loc[0, "n_train"] + folds.loc[0, "n_test"])
                          if "split_audit" in folds.attrs else int(len(target))),
            "n_features": schema["n_features"],
        }
        if "selection_audit" in folds.attrs:
            payload["selection_audit"] = folds.attrs["selection_audit"]
        if "split_audit" in folds.attrs:
            payload["split_audit"] = folds.attrs["split_audit"]
        if cfg["model"].get("params"):
            payload["model_params"] = dict(cfg["model"]["params"])
        if ev_type == "cv" and repeats > 1:
            payload["repeats"] = int(repeats)
        if "selected_params" in folds.columns:
            payload["selected_params"] = [
                json.loads(s) for s in folds["selected_params"]
            ]
        if oof_data is not None and ev.get("n_boot"):
            clusters = metadata.subject_ids if metadata is not None else groups
            use_grouped = bool(ev.get("grouped", True) and clusters is not None)
            payload["bootstrap_ci"] = bootstrap_metric_ci(
                target,
                oof_data["pred"],
                proba=oof_data["proba"],
                groups=(clusters if use_grouped else None),
                task=cfg.get("task", "binary"),
                labels=cfg.get("labels"),
                macro_labels=cfg.get("macro_labels"),
                n_boot=int(ev["n_boot"]),
                ci=float(ev.get("ci", 0.95)),
                seed=int(ev.get("seed", 42)),
            )
        payload["summary"] = summary
        publish(out, local_config(cfg, dataset), folds, payload, digest, expected)
    del data_for_eval, X, y, groups, fe
    gc.collect()
    return folds, summary


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Run an immutable biomedical experiment")
    parser.add_argument("config")
    parser.add_argument("--output-dir", help="Parent for the new experiment directory")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    folds, summary = run_experiment(cfg)
    print(folds.round(3).to_string(index=False))
    print("summary:")
    for k, v in summary.items():
        if k.endswith("_std"):
            continue
        std_key = f"{k}_std"
        if std_key in summary:
            print(f"  {k}: {v:.4f} ± {summary[std_key]:.4f}")
        else:
            print(f"  {k}: {v:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
