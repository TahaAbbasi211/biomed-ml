"""Reanalyse archived Part 1B outer decisions without fitting or loading signals."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from biomed.evaluation.ecg_paired import paired_ecg_summary  # noqa: E402
from biomed.evaluation.ecg_holdout import RULE_SOURCE  # noqa: E402
from scripts.eval_ecg_calibration_nested import write_json  # noqa: E402
from scripts.plot_ecg_calibration_nested import audit_snapshots  # noqa: E402

MODELS = ("hist_gb", "logreg", "rf")
RULES = ("raw", "temperature", "sigmoid", "sigmoid_f1", "sigmoid_f0_historical")
ARCHIVE = ROOT / "docs/ecg_calibration_nested_summary.json"


def verify_protocol(report, published):
    """Reject other cohorts, model settings and decision policies before reading arrays."""
    if report["subset"] != "DS1" or set(report["models"]) != set(MODELS):
        raise ValueError("Expected the three archived DS1 models")
    for field in ("experiment", "seed", "features", "class_order", "outer_splits",
                  "inner_splits", "early_stopping", "weight_policy", "protocol"):
        if report[field] != published[field]:
            raise ValueError(f"Protocol mismatch for {field}")
    for key in MODELS:
        model = report["models"][key]
        original = published["models"][key]
        if set(model["methods"]) != set(RULES):
            raise ValueError(f"Missing or unexpected rules for {key}")
        for field in ("config", "config_sha256", "estimator_params", "preprocessing"):
            if model[field] != original[field]:
                raise ValueError(f"Model mismatch for {key} {field}")
        for rule in RULES:
            expected = original["methods"][rule]["probability_source"]
            if expected != RULE_SOURCE[rule] or model["methods"][rule].get("probability_source") != expected:
                raise ValueError(f"Invalid probability source for {key}/{rule}")
            metrics = original["methods"][rule]["pooled"]
            actual = model["methods"][rule]["pooled"]
            if any(actual[k] != v for k, v in metrics.items()):
                raise ValueError(f"Different archived metrics for {key} {rule}")
        for fold, saved in zip(model["folds"], original["folds"], strict=True):
            if fold["weights"] != saved["weights"]:
                raise ValueError(f"Different archived weights for {key}")
            for rule in RULES:
                cm = fold["metrics"][rule]["confusion_matrix"]
                if cm != saved["metrics"][rule]["confusion_matrix"]:
                    raise ValueError(f"Different archived fold for {key} {rule}")


def analyse(run, manifest_sha256=None):
    report = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    published = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    verify_protocol(report, published)
    # Reuse the production identity, split, decision and metric audit.
    _, snapshots, checked = audit_snapshots(run, report, manifest_sha256)
    predictions = {}
    hashes = {}
    for key in MODELS:
        hashes[key] = checked[f"{key}.npz"]
        data = snapshots[key]
        if key == MODELS[0]:
            y, subjects = data["targets"], data["subject_ids"]
        for rule in RULES:
            predictions[f"{key}/{rule}"] = data[f"pred_{rule}"]
    pairs = {k: (f"{k}/sigmoid_f1", f"{k}/raw") for k in MODELS}
    result, private = paired_ecg_summary(y, subjects, predictions, pairs)
    result.update(subset="DS1", source="docs/ecg_calibration_nested_summary.json",
                  source_sha256=hashlib.sha256(ARCHIVE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                  numpy=np.__version__, sampling="PCG64 multinomial subject counts, paired",
                  intervals="Percentile, 95% marginal, Bonferroni for primary differences",
                  scope="Retrospective fixed outer predictions, no refitting uncertainty")
    private["source_npz_sha256"] = hashes
    return result, private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Local Part 1B DS1 run")
    parser.add_argument("--manifest-sha256", help="Trusted pin printed by the nested run")
    args = parser.parse_args()
    result, private = analyse(args.run, args.manifest_sha256)
    dest = ROOT / "outputs/part1c" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "subjects.json", private)
    write_json(dest / "summary.json", result)
    print(dest.relative_to(ROOT))
    for name, contrast in result["differences"].items():
        print(name, result["primary"], contrast["metrics"][result["primary"]])


if __name__ == "__main__":
    main()
