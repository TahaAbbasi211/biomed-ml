"""Evaluate prespecified calibration rules on DS1 only, with one outer refit."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed import pipeline  # noqa: E402
from biomed.data import SampleMetadata  # noqa: E402
from biomed.datasets.mitbih import DS1  # noqa: E402
from biomed.evaluation.calibration_cv import S_GRID, V_GRID, nested_calibration_cv  # noqa: E402
from biomed.evaluation.mitbih import validate_identities  # noqa: E402
from biomed.evaluation.prediction_archive import save_predictions, write_manifest  # noqa: E402
from biomed.train import config_digest, package_versions  # noqa: E402


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def peak_bytes():
    try:
        import psutil
    except ImportError:
        return None
    return getattr(psutil.Process().memory_info(), "peak_wset", None)


def ds1_matrix(cfg):
    """Allow only verified DS1. Reuse fixed, label-free transforms within each record."""
    if cfg["dataset"] != {"name": "mitbih", "params": {"subset": "DS1", "use_cache": False}}:
        raise ValueError("This study requires uncached DS1 only")
    ds = pipeline.build_dataset(cfg["dataset"])
    X, y, meta = ds.load_with_metadata()
    validate_identities(ds, meta, X, y, meta.record_ids)
    if (set(meta.record_ids) != set(DS1) or len(set(meta.subject_ids)) != 22
            or len(y) != 50969 or np.bincount(y).tolist() != [45824, 943, 3788, 414]):
        raise ValueError("Unexpected DS1 population")
    if cfg["features"] != [{"name": "ecg_beat_rich"}]:
        raise ValueError("Only stateless record-local ECG features can be reused")
    fe = pipeline.make_feature_factory(cfg, ds)()
    if fe.is_stateful:
        raise ValueError("Fit stateful features inside each fold")
    matrix = np.empty((len(y), len(fe.feature_names)))
    for rec in DS1:
        mask = meta.record_ids == rec
        matrix[mask] = fe.transform(X[mask], meta.record_ids[mask])
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid DS1 features")
    return matrix, y, meta


def synthetic(seed):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 0, 0, 0, 1, 2, 3, 0], 24)
    g = np.repeat(np.arange(12), 16).astype(str)
    pos = np.arange(len(y))
    meta = SampleMetadata(np.char.add("subject_", g), g, np.char.add("id_", pos.astype(str)), pos)
    return rng.normal(size=(len(y), 6)) + np.eye(6)[y], y, meta


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", nargs="+", choices=["hist_gb", "logreg", "rf"],
                     default=["hist_gb"])
    cli.add_argument("--smoke", action="store_true", help="Synthetic data only, repeat all fits")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--f-weight", type=float, default=1.)
    args = cli.parse_args(argv)
    if not np.isfinite(args.f_weight) or args.f_weight <= 0:
        cli.error("--f-weight must be positive")
    start = time.perf_counter()
    now = datetime.now(timezone.utc)
    out = ROOT / "outputs" / "part1b" / now.strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    print("Run", out.name, flush=True)
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "3")
    cfg = pipeline.load_config(ROOT / "configs/research_ecg_hist_gb_ds1_cv.yaml")
    k, j = (3, 2) if args.smoke else (5, 3)
    report = dict(experiment="synthetic_smoke" if args.smoke else "ecg_ds1_nested_calibration",
                  subset="synthetic" if args.smoke else "DS1", seed=args.seed,
                  features="synthetic" if args.smoke else cfg["features"],
                  versions=package_versions(), commit=git("rev-parse", "HEAD"),
                  dirty=bool(git("status", "--porcelain")), run=out.name,
                  protocol="StratifiedGroupKFold, inner OOF calibration, one outer refit",
                  outer_splits=k, inner_splits=j, class_order=list("NSVF"),
                  early_stopping=False, thread_limit=1,
                  weight_policy=dict(S=S_GRID, V=V_GRID, N=1., F=[args.f_weight, 0.],
                                     objective="NSV macro F1, then S F1, then grid order"),
                  limitations=["Internal DS1 validation with correlated beats",
                               "Sigmoid weights jointly trained on calibration rows",
                               "Historical F=0 design involved earlier DS2 exposure",
                               "Annotated peaks and full record context"], models={})
    with threadpool_limits(limits=1):
        X, y, meta = synthetic(args.seed) if args.smoke else ds1_matrix(cfg)
        report["setup_seconds"] = time.perf_counter() - start
        report["features_per_row"] = X.shape[1]
        report["sample_digest"] = hashlib.sha256(meta.sample_ids.tobytes()).hexdigest()
        specs = {
            "hist_gb": dict(name="hist_gb", params={**cfg["model"]["params"],
                                                    "random_state": args.seed}),
            "logreg": dict(name="logreg", params=dict(random_state=args.seed)),
            "rf": dict(name="ecg_rf", params=dict(n_jobs=1, random_state=args.seed)),
        }
        if args.smoke:
            specs["hist_gb"]["params"].update(max_iter=3, min_samples_leaf=4)
            specs["rf"]["params"].update(n_estimators=5)
        hashes = {}
        for key in dict.fromkeys(args.models):
            print("Fitting", key, X.shape, flush=True)
            spec = specs[key]
            factory = pipeline.make_model_factory({"model": spec})
            options = dict(outer_splits=k, inner_splits=j, seed=args.seed,
                           f_weights=(args.f_weight, 0.))
            result, arrays = nested_calibration_cv(
                factory, X, y, meta, **options,
                progress=lambda i, t: print(f"Fold {i+1}/{k} in {t:.2f} s", flush=True))
            if args.smoke:
                _, replay = nested_calibration_cv(factory, X, y, meta, **options)
                for field in arrays:
                    np.testing.assert_array_equal(arrays[field], replay[field])
                result["deterministic_replay"] = True
            result.update(config=spec, config_sha256=config_digest(spec),
                          estimator_params=factory().get_params(deep=True) if key != "logreg"
                          else factory()[-1].get_params(), preprocessing="StandardScaler" if key == "logreg" else None)
            report["models"][key] = result
            path = out / f"{key}.npz"
            hashes[path.name] = save_predictions(path, arrays)
            write_json(out / f"{key}.json", result)
            print(key, result["elapsed_seconds"], "seconds", flush=True)
    report.update(duration_seconds=time.perf_counter()-start, peak_working_set_bytes=peak_bytes())
    write_json(out / "summary.json", report)
    write_manifest(out, report, hashes)
    print("Completed", out.name, report["duration_seconds"], flush=True)


if __name__ == "__main__":
    main()
