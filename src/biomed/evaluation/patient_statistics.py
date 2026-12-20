"""Part 6 paired patient inference conditional on fixed held-out predictions.

One patient is one resampling unit, with all their recordings included.
Overlapping training cohorts can violate sign-exchangeability. These tests
are exploratory and do not account for model selection or refitting.
"""
from dataclasses import dataclass

import numpy as np

from ._split import validate_groups


def exact_sign_flip(differences):
    """Two-sided inclusive tail for |sum| under independently exchangeable signs.

    Enumerating the two halves separately avoids allocating 2**n rows.
    Remove exact zero pairs, since either sign gives the same statistic.
    """
    x = np.asarray(differences, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite paired effects")
    x = x[x != 0]
    if len(x) > 36:
        raise ValueError("Exact test limited to 36 nonzero pairs")
    if not len(x):
        return 1.
    x = x / np.max(np.abs(x))
    cutoff = abs(x.sum()) - 64 * np.finfo(float).eps * np.abs(x).sum()
    if cutoff <= 0:
        return 1.

    def sums(values):
        out = np.zeros(1)
        for v in values:
            out = np.concatenate((out - v, out + v))
        return out

    left = sums(x[::2])
    right = np.sort(sums(x[1::2]))
    lower = np.searchsorted(right, -cutoff - left, side="right")
    upper = len(right) - np.searchsorted(right, cutoff - left, side="left")
    return int(np.sum(lower + upper)) / (1 << len(x))


def holm(p_values):
    """Holm adjusted p-values for a complete named family, stable under ties."""
    if not p_values or any(not np.isfinite(p) or not 0 <= p <= 1 for p in p_values.values()):
        raise ValueError("Expected a complete family of finite p-values")
    adjusted, previous = {}, 0.
    for i, key in enumerate(sorted(p_values, key=p_values.get)):
        previous = min(1., max(previous, (len(p_values) - i) * p_values[key]))
        adjusted[key] = previous
    return adjusted


def ratio(a, b):
    """Undefined ratios are missing, never replaced with an artificial zero."""
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=np.asarray(b) > 0)


def interval(point, values, level=.95):
    """Linear percentile interval with explicit effective replicate count."""
    x = np.asarray(values, dtype=float)
    if np.isinf(x).any() or np.isinf(point) or not 0 < level < 1:
        raise ValueError("Invalid bootstrap input")
    x = x[np.isfinite(x)]
    tail = (1 - level) / 2
    return {"estimate": float(point) if np.isfinite(point) else None, "valid": len(x),
            "level": level, "interval": np.quantile(x, [tail, 1-tail]).tolist()
            if len(x) > 1 and np.isfinite(point) else None}


@dataclass(frozen=True)
class PatientDesign:
    """Shared rows for the original cohort, individuals, deletions and bootstrap."""
    subjects: tuple
    counts: np.ndarray

    @classmethod
    def create(cls, subjects, draws, rng):
        subjects = list(subjects)
        ids = tuple(sorted(validate_groups(subjects, len(subjects)).tolist()))
        n = len(ids)
        if (n < 2 or len(set(ids)) != n
                or type(draws) is not int or draws < 2):
            raise ValueError("Expected distinct subjects and at least two draws")
        eye = np.eye(n, dtype=int)
        counts = rng.multinomial(n, np.full(n, 1 / n), draws)
        return cls(ids, np.vstack([np.ones(n, dtype=int), eye, 1 - eye, counts]))

    @property
    def draws(self):
        return slice(1 + 2 * len(self.subjects), None)

    def combine(self, by_subject):
        """Apply shared multiplicities to additive counts, preserving repeated draws."""
        if set(by_subject) != set(self.subjects):
            raise ValueError("Patient membership mismatch")
        x = np.asarray([by_subject[s] for s in self.subjects])
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite patient counts")
        return (self.counts @ x.reshape(len(x), -1)).reshape((-1, *x.shape[1:]))

    def compare(self, reference, candidate, *, family_size=None, exchangeable=True):
        """Report paired equal-patient and pooled effects for a derived metric.

        Inputs are pooled metric vectors evaluated on every design row.
        Equal-patient effects use common support within each pair, including
        when precision is undefined for only one of the methods.
        """
        a, b = np.asarray(reference, float), np.asarray(candidate, float)
        if (a.shape != (len(self.counts),) or a.shape != b.shape
                or np.isinf(a).any() or np.isinf(b).any()):
            raise ValueError("Misaligned or infinite estimates")
        n = len(self.subjects)
        valid = np.isfinite(a[1:n+1]) & np.isfinite(b[1:n+1])
        weights = self.counts[:, valid]
        denom = weights.sum(axis=1)
        x, y = [ratio(weights @ v[1:n+1][valid], denom) for v in (a, b)]
        delta = (b[1:n+1] - a[1:n+1])[valid]
        report = {"eligible": len(delta), "positive": int((delta > 0).sum()),
                  "negative": int((delta < 0).sum()), "ties": int((delta == 0).sum())}
        for name, old, new in (("patient", x, y), ("pooled", a, b)):
            diff = new - old
            result = {k: interval(v[0], v[self.draws]) for k, v in
                      (("reference", old), ("candidate", new), ("change", diff))}
            deleted = diff[n+1:2*n+1]
            finite = deleted[np.isfinite(deleted)]
            result["delete_one_range"] = [float(finite.min()), float(finite.max())] if len(finite) else None
            result["valid_deletions"] = len(finite)
            result["max_abs_delete_shift"] = (
                float(np.max(np.abs(finite - diff[0])))
                if len(finite) and np.isfinite(diff[0]) else None)
            result["delete_sign_reversals"] = int(np.sum(finite * diff[0] < 0))
            report[name] = result
        if family_size is not None:
            if len(delta) < 2 or type(family_size) is not int or family_size < 1:
                raise ValueError("Insufficient primary support or invalid family")
            report["nonzero_pairs"] = int(np.count_nonzero(delta))
            report["sign_flip_p"] = exact_sign_flip(delta) if exchangeable else None
            report["bonferroni"] = interval((y-x)[0], (y-x)[self.draws], 1 - .05/family_size)
        return report


def ecg_metrics(tables):
    """Compute full-pipeline results, with extras in row 4 and misses in column 4."""
    cm = np.asarray(tables)
    if (cm.ndim != 3 or cm.shape[1:] != (5, 5) or cm.dtype.kind not in "iu"
            or (cm < 0).any() or cm[:, 4, 4].any()):
        raise ValueError("Invalid full-pipeline counts")
    actual = cm.sum(axis=2)[:, :4]
    predicted = cm.sum(axis=1)[:, :4]
    correct = cm.diagonal(axis1=1, axis2=2)[:, :4]
    f1 = np.nan_to_num(ratio(2 * correct, actual + predicted), nan=0.)
    out = {"macro_nsvf": f1.mean(axis=1), "macro_nsv": f1[:, :3].mean(axis=1),
           "macro_supported": ratio((f1 * (actual > 0)).sum(axis=1), (actual > 0).sum(axis=1))}
    for i, key in enumerate("NSVF"):
        out[key + "_recall"] = ratio(correct[:, i], actual[:, i])
        out[key + "_precision"] = ratio(correct[:, i], predicted[:, i])
        out[key + "_f1"] = f1[:, i]
    return out


def eeg_metrics(rows):
    """Rows hold events, hits, false onsets, exposure and warning seconds."""
    values = np.asarray(rows, dtype=float)
    if values.ndim != 2 or values.shape[1] != 5 or not np.isfinite(values).all():
        raise ValueError("Expected five finite EEG measurements per row")
    events, hits, false, seconds, warning = values.T
    if ((values < 0).any() or (hits > events).any() or (seconds <= 0).any()
            or (warning > seconds).any() or (values[:, :3] % 1 != 0).any()):
        raise ValueError("Invalid EEG counts or exposure")
    return {"sensitivity": ratio(hits, events), "false_per_h": ratio(false * 3600, seconds),
            "warning_fraction": ratio(warning, seconds)}


def common_delay(design, reference, candidate):
    """Compare latency conditional on both alerts detecting the exact same event."""
    def rows(subject):
        left, right = reference[subject], candidate[subject]
        if set(left) != set(right):
            raise ValueError("Unmatched event identities")
        if any(v is not None and (not np.isfinite(v) or v < 0)
               for data in (left, right) for v in data.values()):
            raise ValueError("Invalid detection delay")
        pairs = [(value, right[key]) for key, value in left.items()
                 if value is not None and right[key] is not None]
        return [len(pairs), sum(a for a, _ in pairs), sum(b for _, b in pairs)]

    if set(reference) != set(candidate) or set(reference) != set(design.subjects):
        raise ValueError("Patient membership mismatch")
    hits, before, after = design.combine({s: rows(s) for s in design.subjects}).T
    return {"common_events": int(hits[0]),
            **design.compare(ratio(before, hits), ratio(after, hits))}
