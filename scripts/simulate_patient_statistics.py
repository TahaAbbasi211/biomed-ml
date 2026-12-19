"""Seeded null and interval coverage diagnostics for the Part 6 patient design."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from biomed.evaluation.patient_statistics import exact_sign_flip, holm, interval

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("normal", "sparse", "skewed", "dependent")


def effects(name, n, rng):
    """Return one zero-mean cohort. Only normal and sparse have independent signs."""
    if name == "normal":
        return rng.standard_normal(n)
    if name == "sparse":
        return rng.choice([-1., 0., 1.], size=n, p=[.1, .8, .1])
    if name == "skewed":
        return rng.binomial(1, .1, n) - .1
    if name == "dependent":
        return np.sqrt(.2) * rng.standard_normal() + np.sqrt(.8) * rng.standard_normal(n)
    raise ValueError("Unknown scenario")


def rate(count, total):
    proportion = count / total
    return {"count": int(count), "rate": proportion,
            "mc_se": float(np.sqrt(proportion * (1 - proportion) / total))}


def simulate(n, scenario, rng, repetitions, draws):
    hits = {"reject": 0, "cover_95": 0, "cover_99375": 0, "all_tied": 0}
    for _ in range(repetitions):
        x = effects(scenario, n, rng)
        hits["reject"] += exact_sign_flip(x) <= .05
        hits["all_tied"] += int(np.all(x == 0))
        indices = rng.integers(n, size=(draws, n))
        estimates = x[indices].mean(axis=1)
        for key, level in (("cover_95", .95), ("cover_99375", .99375)):
            lo, hi = interval(x.mean(), estimates, level)["interval"]
            # The centered Bernoulli mean can equal zero up to rounding.
            hits[key] += lo <= 1e-14 and hi >= -1e-14
    return {key: rate(count, repetitions) for key, count in hits.items()}


def family_null(rng, repetitions):
    raw = adjusted = 0
    for _ in range(repetitions):
        x = (rng.standard_normal((10, 1)) + rng.standard_normal((10, 7))) / np.sqrt(2)
        p = {i: exact_sign_flip(row) for i, row in enumerate(x.T)}
        p["reserved"] = 1.
        raw += min(p.values()) <= .05
        adjusted += min(holm(p).values()) <= .05
    return {"unadjusted": rate(raw, repetitions), "holm": rate(adjusted, repetitions)}


def run(seed=6042, repetitions=2000, draws=1999):
    if repetitions < 1 or draws < 2:
        raise ValueError("Invalid simulation sizes")
    streams = iter(np.random.SeedSequence(seed).spawn(3 * len(SCENARIOS) + 1))
    results = {}
    for n in (10, 17, 22):
        results[str(n)] = {name: simulate(n, name, np.random.default_rng(next(streams)),
                                          repetitions, draws) for name in SCENARIOS}
    family = family_null(np.random.default_rng(next(streams)), repetitions)
    return dict(seed=seed, repetitions=repetitions, draws=draws, scenarios=results, family=family)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    path = parser.parse_args().output
    if (ROOT / "outputs/part6").resolve() not in path.resolve().parents:
        parser.error("Use a new local directory under outputs/part6")
    path.mkdir(parents=True)
    start = perf_counter()
    with threadpool_limits(1):
        report = run()
    report["elapsed_s"] = perf_counter() - start
    with (path / "simulation.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["family"])
