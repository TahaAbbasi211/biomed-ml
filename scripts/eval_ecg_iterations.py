"""Separate full-DS1 grouped HistGB selection study without holdout scoring."""
import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ecg_calibration_nested import (  # noqa: E402
    ROOT, ds1_matrix, git, package_versions, peak_bytes, pipeline, write_json,
)
from biomed.evaluation.nested_cv import select_histgb_iterations  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    start = time.perf_counter()
    out = ROOT / "outputs" / "part1b" / datetime.now(timezone.utc).strftime("iterations_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    print("Run", out.name, flush=True)
    cfg = pipeline.load_config(ROOT / "configs/research_ecg_hist_gb_nested.yaml")
    cfg["model"]["params"]["random_state"] = args.seed
    ev = cfg["evaluation"]
    with threadpool_limits(limits=1):
        X, y, meta = ds1_matrix(cfg)
        fit_start = time.perf_counter()
        model, _, audit = select_histgb_iterations(
            pipeline.make_model_builder(cfg), X, y, meta, ev["param_grid"]["max_iter"],
            n_splits=ev["inner_splits"], seed=args.seed)
    audit.update(experiment="ecg_ds1_iterations", subset="DS1", seed=args.seed,
                 features=cfg["features"], estimator_params=model.get_params(),
                 protocol="StratifiedGroupKFold selection via boosting prefixes and DS1 refit",
                 outer_splits=0, inner_splits=ev["inner_splits"], class_order=list("NSVF"),
                 weight_policy=None, calibration=None, thread_limit=1,
                 limitations=["Selection scores only", "No independent performance estimate"],
                 training_seconds=time.perf_counter()-fit_start, versions=package_versions(),
                 commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")),
                 duration_seconds=time.perf_counter()-start, peak_working_set_bytes=peak_bytes())
    write_json(out / "summary.json", audit)
    print(audit["mean_scores"], audit["selected_max_iter"], audit["duration_seconds"])


if __name__ == "__main__":
    main()
