"""Fit the Part 1C DS1 policies, freeze the manifest, then score both holdouts."""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from biomed import pipeline  # noqa: E402
from biomed.datasets.mitbih import DS2, MITBIHDataset  # noqa: E402
from biomed.evaluation._split import json_metadata  # noqa: E402
from biomed.evaluation.calibration_cv import S_GRID, V_GRID  # noqa: E402
from biomed.evaluation.ecg_holdout import (  # noqa: E402
    BASES, CONTRASTS, RULE_SOURCE, SELECTED, apply_policy, fit_ds1_policy,
    holdout_masks, score_cohort,
)
from biomed.evaluation.holdout import fit_partition  # noqa: E402
from biomed.evaluation.mitbih import CONVENTIONAL, STRICT, validate_identities  # noqa: E402
from biomed.evaluation.probabilities import model_proba  # noqa: E402
from biomed.train import package_versions  # noqa: E402
from scripts.eval_ecg_calibration_nested import ds1_matrix, git, peak_bytes, write_json  # noqa: E402
from scripts.eval_ecg_ds1_paired import ARCHIVE, verify_protocol  # noqa: E402
from scripts.plot_ecg_calibration_nested import audit  # noqa: E402

PLAN = ROOT / "docs/ECG_HOLDOUT_PROTOCOL.md"
CFG = ROOT / "configs/research_ecg_hist_gb_ds1_cv.yaml"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def make_candidate(key, published):
    """Require the reviewed factory defaults, including solver and stopping options."""
    if key == SELECTED:
        source = published["separate_iteration_study"]
        if source["subset"] != "DS1" or source["selected_max_iter"] != 75:
            raise ValueError("Unexpected iteration selection")
        spec = dict(name="hist_gb", params=source["estimator_params"])
    else:
        source = published["models"][key]
        spec = source["config"]
    model = pipeline.make_model_factory({"model": spec})()
    estimator = model[-1] if key == "logreg" else model
    if estimator.get_params() != source["estimator_params"]:
        raise ValueError(f"Estimator drift for {key}")
    if key in ("hist_gb", SELECTED):
        if estimator.early_stopping is not False or estimator.max_iter != (75 if key == SELECTED else 25):
            raise ValueError("HistGB iteration policy mismatch")
    return model, estimator


def train(run, out):
    """This stage has access only to the DS1 archive and the DS1 feature builder."""
    if digest(ARCHIVE) != "47a057c717f316ea3493b07ae0ca24046fa66f71085b3462377d98576e871083":
        raise ValueError("Part 1B reference summary changed")
    published = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    source = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    verify_protocol(source, published)
    if list(S_GRID) != source["weight_policy"]["S"] or list(V_GRID) != source["weight_policy"]["V"]:
        raise ValueError("Decision grid mismatch")
    audit(run, source)
    X, y, meta = ds1_matrix(pipeline.load_config(CFG))
    frozen, fitted = {}, {}
    for key in (*BASES, SELECTED):
        print("DS1 fit", key, flush=True)
        start = time.perf_counter()
        model, estimator = make_candidate(key, published)
        maps, weights = {}, {}
        if key in BASES:
            with np.load(run / f"{key}.npz", allow_pickle=False) as data:
                maps, weights = fit_ds1_policy(data, meta, y)
        fit_partition(model, None, X, y, meta.record_ids, meta.subject_ids)
        iterations = getattr(estimator, "n_iter_", None)
        if key in ("hist_gb", SELECTED) and iterations != estimator.max_iter:
            raise ValueError("Unexpected early stopping")
        fitted[key] = model, maps, weights
        frozen[key] = dict(estimator=type(estimator).__name__, parameters=estimator.get_params(),
                           preprocessing="StandardScaler" if key == "logreg" else None,
                           n_iter=iterations, weights=weights,
                           calibration={k: v.parameters() for k, v in maps.items()},
                           fit_seconds=time.perf_counter()-start)
    lock = json_metadata(dict(
        plan=PLAN.name, plan_sha256=digest(PLAN), archive_sha256=digest(ARCHIVE),
        git_commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
        versions=package_versions(), seed=42, threads=1, training="DS1", n_samples=len(y),
        n_subjects=len(np.unique(meta.subject_ids)), features=source["features"],
        class_order=source["class_order"], primary_protocol=STRICT, primary_metric="macro_f1_nsvf",
        contrasts=CONTRASTS, bootstrap_draws=10000, rules=RULE_SOURCE, models=frozen,
        weight_policy=source["weight_policy"], frozen_utc=datetime.now(timezone.utc).isoformat()))
    write_json(out / "lock.json", lock)
    print("DS1 frozen", digest(out / "lock.json"), flush=True)
    return fitted, meta, y, lock


def evaluate(out, fitted, train_meta, train_y, lock):
    """Predict each DS2 sample once, then use the exact same rows for strict scoring."""
    if json.loads((out / "lock.json").read_text(encoding="utf-8")) != lock or digest(PLAN) != lock["plan_sha256"]:
        raise ValueError("Holdout protocol changed after training")
    ds = MITBIHDataset(subset="DS2", use_cache=False)
    X, y, meta = ds.load_with_metadata()
    validate_identities(ds, meta, X, y, meta.record_ids)
    masks, audits = holdout_masks(train_meta, train_y, meta, y)
    for name, counts in ((STRICT, [42159, 1781, 3200, 387]), (CONVENTIONAL, [44218, 1836, 3219, 388])):
        np.testing.assert_array_equal(np.bincount(y[masks[name]], minlength=4), counts)
    fe = pipeline.build_features(lock["features"], ds)
    if fe.is_stateful:
        raise ValueError("Only stateless record-local features are supported")
    test = np.empty((len(y), len(fe.feature_names)))
    for record in DS2:
        rows = meta.record_ids == record
        test[rows] = fe.transform(X[rows], meta.record_ids[rows])
    if not np.isfinite(test).all():
        raise ValueError("Non-finite test features")
    probabilities, decisions = {}, {}
    for key, (model, maps, weights) in fitted.items():
        raw = model_proba(model, test, [0, 1, 2, 3])
        p, pred = apply_policy(raw, maps, weights)
        probabilities.update({f"{key}/{r}": v for r, v in p.items()})
        decisions.update({f"{key}/{r}": v for r, v in pred.items()})
    np.savez_compressed(out / "predictions.npz", targets=y, sample_ids=meta.sample_ids,
                        record_ids=meta.record_ids, subject_ids=meta.subject_ids,
                        strict=masks[STRICT], **{"proba/"+k: v for k, v in probabilities.items()},
                        **{"pred/"+k: v for k, v in decisions.items()})
    write_json(out / "splits.json", audits)
    results = {}
    for protocol, mask in masks.items():
        scores, private = score_cohort(y, meta.subject_ids, mask, probabilities, decisions,
                                       draws=lock["bootstrap_draws"])
        write_json(out / f"{protocol}_subjects.json", private)
        a = audits[protocol]
        results[protocol] = dict(n_records=a["test"]["n_records"],
                                 unseen_subjects=a["n_unseen_test_subjects"],
                                 subject_overlap_count=len(a["subject_overlap"]),
                                 patient_disjoint=a["patient_disjoint"], **scores)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Audited Part 1B DS1 run")
    args = parser.parse_args()
    start = time.perf_counter()
    out = ROOT / "outputs/part1c" / datetime.now(timezone.utc).strftime("holdout_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    print(out.relative_to(ROOT), flush=True)
    with threadpool_limits(limits=1):
        fitted, meta, y, lock = train(args.run, out)
        results = evaluate(out, fitted, meta, y, lock)
    write_json(out / "summary.json", dict(
        lock=lock, lock_sha256=digest(out / "lock.json"), protocols=results,
        elapsed_seconds=time.perf_counter()-start, peak_working_set_bytes=peak_bytes(),
        limitations=["Internal retrospective comparison with historical DS2 exposure",
                     "Conventional DS2 shares the 201/202 patient",
                     "Paired bootstrap conditions on fitted predictions",
                     "Offline recording context and annotated peaks"]))
    print("Completed", out.name, flush=True)


if __name__ == "__main__":
    main()
