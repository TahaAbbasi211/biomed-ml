"""Configuration contracts shared by command-line and programmatic experiments."""
import math
import re

import yaml


class ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            name = self.construct_object(key)
            if name in seen:
                raise ValueError(f"Duplicate YAML key {name!r} at line {key.start_mark.line+1}")
            seen.add(name)
        return super().construct_mapping(node, deep)


def _fields(section, name, allowed, required=""):
    if not isinstance(section, dict):
        raise ValueError(f"Expected a mapping for {name}")
    unknown = set(section) - set(allowed.split())
    missing = set(required.split()) - set(section)
    if unknown or missing:
        raise ValueError(f"Invalid {name} keys: unknown {unknown}, missing {missing}")


def _component(section, kind, extra=""):
    _fields(section, kind, "name params " + extra, "name")
    if not isinstance(section["name"], str) or not isinstance(section.get("params", {}), dict):
        raise ValueError(f"Invalid {kind} name or params")


def validate_config(cfg):
    """Fail before opening datasets, fitting models or creating an output directory."""
    _fields(cfg, "experiment", "experiment dataset features model task labels macro_labels "
            "preprocess cv evaluation output_dir require_new_output", "experiment dataset features model")
    name = cfg["experiment"]
    if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", name)
            or name.endswith(".") or name.split(".")[0].upper() in
            {"CON", "NUL", "AUX", "PRN", *(f"{p}{i}" for p in ("COM", "LPT") for i in range(10))}):
        raise ValueError("Expected a portable single-directory experiment name")
    _component(cfg["dataset"], "dataset", "positive_labels")
    params = cfg["dataset"].get("params", {})
    if "subset" in params and "records" in params:
        raise ValueError("Choose a subset or explicit records")
    for key in ("use_cache", "as_batch", "exclude_paced"):
        if key in params and type(params[key]) is not bool:
            raise ValueError(f"Expected boolean {key}")
    _component(cfg["model"], "model", "calibration decision_weights")
    if not isinstance(cfg["features"], list) or not cfg["features"]:
        raise ValueError("Expected a nonempty feature list")
    for item in cfg["features"]:
        _component(item, "feature")
    if cfg.get("task", "binary") not in ("binary", "multiclass"):
        raise ValueError("Unknown task")
    for key in ("labels", "macro_labels", "positive_labels"):
        section = cfg["dataset"] if key == "positive_labels" else cfg
        if key in section:
            labels = section[key]
            if not isinstance(labels, list) or not labels or len(set(labels)) != len(labels):
                raise ValueError(f"Expected distinct {key}")
    if "labels" in cfg and not set(cfg.get("macro_labels", [])).issubset(cfg["labels"]):
        raise ValueError("Unknown macro_labels")
    model = cfg["model"]
    if "decision_weights" in model:
        w = model["decision_weights"]
        if (not isinstance(w, list) or not any(w)
                or len(w) != len(cfg.get("labels", w))
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in w)):
            raise ValueError("Invalid decision_weights")
    cal = model.get("calibration", {})
    _fields(cal, "calibration", "method n_splits random_state ensemble")
    if ("calibration" in model and not cal
            or cal.get("method", "temperature") not in ("temperature", "sigmoid", "isotonic")):
        raise ValueError("Invalid calibration")
    cv, ev = cfg.get("cv", {}), cfg.get("evaluation", {})
    _fields(cv, "cv", "n_splits grouped repeats seed")
    kind = ev.get("type", "cv") if isinstance(ev, dict) else None
    options = {"cv": "type", "holdout": "type protocol train_groups test_groups test_size seed",
               "nested_cv": "type outer_splits inner_splits seed grouped param_grid scoring n_boot ci"}
    if not isinstance(kind, str) or kind not in options or (kind != "cv" and "cv" in cfg):
        raise ValueError("Conflicting cv or unknown evaluation type")
    _fields(ev, "evaluation", options[kind])
    for section in (cfg, cv, ev, cal):
        for key in ("require_new_output", "grouped", "ensemble"):
            if key in section and type(section[key]) is not bool:
                raise ValueError(f"Expected boolean {key}")
        for key in ("n_splits", "inner_splits", "outer_splits", "seed", "random_state",
                    "repeats", "n_boot"):
            minimum = 2 if key.endswith("splits") else int(key in ("repeats", "n_boot"))
            if key in section and (type(section[key]) is not int or section[key] < minimum):
                raise ValueError(f"Invalid {key}")
    if "ci" in ev and ("n_boot" not in ev or type(ev["ci"]) not in (int, float)
                       or not 0 < ev["ci"] < 1):
        raise ValueError("Invalid bootstrap interval")
    if kind == "holdout":
        if (("test_groups" in ev) == ("test_size" in ev)
                or "train_groups" in ev and "test_size" in ev):
            raise ValueError("Choose test_groups or test_size")
        if "test_size" in ev:
            size = ev["test_size"]
            if not (type(size) is float and 0 < size < 1 or type(size) is int and size >= 1):
                raise ValueError("Invalid test_size")
        for key in ("train_groups", "test_groups"):
            if key in ev and (not isinstance(ev[key], (str, list, tuple)) or not ev[key]):
                raise ValueError(f"Invalid {key}")
    if "protocol" in ev and cfg["dataset"]["name"] != "mitbih":
        raise ValueError("Named ECG protocols require MIT-BIH")
    if cfg["dataset"]["name"] in ("mitbih", "chbmit", "eeg_bonn"):
        if not cv.get("grouped", True) or not ev.get("grouped", True):
            raise ValueError("Signal experiments require grouped validation")
    return cfg
