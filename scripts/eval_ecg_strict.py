"""Compare conventional and strict MIT-BIH holdouts with one DS1 fit per model."""
import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed import pipeline  # noqa: E402
from biomed.datasets.mitbih import CLASSES  # noqa: E402
from biomed.evaluation.holdout import predict_partition  # noqa: E402
from biomed.evaluation.metrics import ecg_metrics  # noqa: E402
from biomed.evaluation.mitbih import CONVENTIONAL, STRICT, resolve_split  # noqa: E402
from biomed.train import config_digest, package_versions  # noqa: E402

MODELS = {
    "hist_gb": "ecg_hist_gb_rich",
    "rf": "ecg_rf",
    "rf_plain": "ecg_rf_plain",
    "rf_rich": "ecg_rf_rich",
    "rf_dual": "ecg_rf_dual_rich",
    "logreg": "ecg_logreg_rich",
}


def metric_delta(strict, conventional):
    """Signed score changes. Class order and confusion counts stay in each report."""
    return {k: (metric_delta(v, conventional[k]) if isinstance(v, dict)
                else v - conventional[k])
            for k, v in strict.items() if not isinstance(v, list)}


def compare(cfg, strict_cfg, dataset):
    start = time.perf_counter()
    for key in ("dataset", "features", "model", "preprocess", "task", "labels", "macro_labels"):
        if cfg.get(key) != strict_cfg.get(key):
            raise ValueError(f"Protocol configs disagree on {key}")
    X, y, records, meta = pipeline.load_experiment_data(cfg, dataset)
    strict = resolve_split(dataset, strict_cfg["evaluation"], meta, X, y, records)
    if strict.audit["protocol"] != STRICT:
        raise ValueError("A strict evaluation config is required")
    details, original = pipeline.run_evaluation(
        cfg, pipeline.make_model_factory(cfg), X, y, records, dataset,
        feature_factory=pipeline.make_feature_factory(cfg, dataset),
        metadata=meta, return_holdout_details=True)
    if original.audit["protocol"] != CONVENTIONAL or not np.array_equal(
            meta.sample_ids[original.train], meta.sample_ids[strict.train]):
        raise ValueError("Expected conventional and strict splits with identical DS1 samples")

    # Join by original annotation identity, independent of row ordering.
    original_ids = meta.sample_ids[original.test]
    strict_ids = meta.sample_ids[strict.test]
    common, src, dst = np.intersect1d(original_ids, strict_ids, return_indices=True)
    if len(common) != len(strict_ids):
        raise ValueError("Strict test samples are missing from the conventional holdout")
    retained = src[np.argsort(dst)]
    if not np.array_equal(y[original.test][retained], y[strict.test]):
        raise ValueError("Label mismatch for retained beats")
    strict_pred = details.predictions[retained]
    # Independently transform only the strict test recordings using production code.
    matrix, replay = predict_partition(details.model, details.features, X[strict.test],
                                       records[strict.test])
    for offset in range(0, len(retained), 2048):
        chunk = slice(offset, offset + 2048)
        np.testing.assert_array_equal(details.test_features[retained[chunk]], matrix[chunk])
    np.testing.assert_array_equal(strict_pred, replay)
    base = ecg_metrics(y[original.test], details.predictions)
    selected = ecg_metrics(y[strict.test], strict_pred)
    excluded = original.test & ~strict.test
    return {
        "config": cfg, "config_sha256": config_digest(cfg),
        "strict_experiment": strict_cfg["experiment"],
        "strict_config_sha256": config_digest(strict_cfg),
        "training_mode": "One fresh DS1 fit, one complete DS2 prediction and frozen strict replay",
        "protocols": {
            CONVENTIONAL: {"split_audit": original.audit, "metrics": base},
            STRICT: {"split_audit": strict.audit, "metrics": selected},
        },
        "strict_minus_conventional": metric_delta(selected, base),
        "verification": {
            "identical_training_samples": True, "shared_samples": len(common),
            "identical_retained_features": True, "prediction_mismatches": 0,
            "n_features": matrix.shape[1],
            "excluded_records": np.unique(records[excluded]).tolist(),
            "excluded_samples": int(excluded.sum()),
            "excluded_classes": {c: int((y[excluded] == i).sum()) for i, c in enumerate(CLASSES)},
        },
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["hist_gb"])
    parser.add_argument("--seed", type=int, choices=[42], default=42,
                        help="Historical estimator seed is fixed for this comparison")
    args = parser.parse_args(argv)
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "3")  # Bound optional RF workers.
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "versions": package_versions(), "seed": args.seed, "models": {},
        "limitations": [
            "The changed test population does not identify a causal leakage effect.",
            "DS2 influenced the historical F-weight decision. This is internal validation.",
            "Full-record context and annotated peaks are retrospective.",
            "Calibration, selection and internal stopping remain under review for Part 1B.",
        ],
    }
    for key in dict.fromkeys(args.models):
        stem = MODELS[key]
        cfg, strict = [pipeline.load_config(ROOT / "configs" / f"{stem}{suffix}.yaml")
                       for suffix in ("", "_strict")]
        ds = pipeline.build_dataset(cfg["dataset"])
        ds.use_cache = False
        with threadpool_limits(limits=3):
            result = compare(cfg, strict, ds)
        report["models"][key] = result
        print(key, json.dumps(result["protocols"], indent=2))
        gc.collect()
    dest = ROOT / "outputs" / "part1a"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "ecg_strict_summary.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Saved", path)


if __name__ == "__main__":
    main()
