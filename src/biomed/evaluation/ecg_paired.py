"""Paired subject resampling of aligned, fixed ECG predictions."""
import numpy as np

from ..datasets.mitbih import CLASSES
from ._split import validate_groups
from .bootstrap import _group_cm_tensor, _metrics_from_cm_batch, _summarize_distribution


def _codes(values, n):
    a = np.asarray(values)
    if a.shape != (n,) or a.dtype.kind not in "iu" or not np.isin(a, range(4)).all():
        raise ValueError("Expected one integer N/S/V/F code (0..3) per beat")
    return a


def _scores(matrices):
    """Keep the original four columns even for draws with absent classes."""
    names = ["accuracy", "macro_f1", "f1_0", "f1_1", "f1_2", "f1_3"]
    values = _metrics_from_cm_batch(matrices, names, "multiclass",
                                    dict(enumerate(range(4))), [0, 1, 2, 3])
    out = {"accuracy": values["accuracy"], "macro_f1_nsvf": values["macro_f1"]}
    out["macro_f1_nsv"] = np.mean([values[f"f1_{i}"] for i in range(3)], axis=0)
    out.update({f"f1_{label}": values[f"f1_{i}"] for i, label in enumerate(CLASSES)})
    return out


def paired_ecg_summary(y, subjects, predictions, contrasts, *, draws=10000, seed=42):
    """Compare aligned decision vectors on a common subject bootstrap.

    The caller must establish identical sample order before passing vectors.
    Each named contrast is (candidate, reference). Only the four-class macro-F1
    contrasts share the Bonferroni family. Other intervals are descriptive.
    The second return value contains private subject-level evidence.
    """
    if not isinstance(draws, (int, np.integer)) or draws < 2:
        raise ValueError("At least two bootstrap draws required")
    if not contrasts or len(set(contrasts.values())) != len(contrasts):
        raise ValueError("Specify distinct paired contrasts")
    for candidate, reference in contrasts.values():
        if candidate == reference or not {candidate, reference} <= predictions.keys():
            raise ValueError("Each contrast requires two distinct available rules")
    y = _codes(y, len(y))
    ids, index = np.unique(validate_groups(subjects, len(y)), return_inverse=True)
    n = len(ids)
    if n < 2:
        raise ValueError("At least two subjects required")
    rng = np.random.Generator(np.random.PCG64(seed))
    # First row encodes the original cohort. Subsequent rows retain multiplicity.
    counts = np.vstack([np.ones(n, dtype=int), rng.multinomial(n, np.full(n, 1/n), draws)])
    support = np.zeros((n, 4), dtype=int)
    np.add.at(support, (index, y), 1)
    resampled = counts[1:] @ support
    report = dict(n_subjects=n, n_beats=len(y), draws=int(draws), seed=int(seed),
                  class_order=list(CLASSES), primary="macro_f1_nsvf",
                  family_size=len(contrasts), rules={}, differences={},
                  support={label: dict(beats=int(col.sum()), subjects=int((col > 0).sum()),
                                       absent_draws=int((resampled[:, i] == 0).sum()))
                           for i, (label, col) in enumerate(zip(CLASSES, support.T))})
    local = dict(subject_ids=ids.tolist(), true_counts=support.tolist(), confusion_matrices={})
    scores = {}
    for name, pred in predictions.items():
        cm = _group_cm_tensor(y, _codes(pred, len(y)), index, n, 4)
        local["confusion_matrices"][name] = cm.tolist()
        pooled = (counts @ cm.reshape(n, 16)).reshape(-1, 4, 4)
        values = _scores(pooled)
        values["patient_mean_accuracy"] = counts @ _scores(cm)["accuracy"] / n
        scores[name] = values
        report["rules"][name] = {
            metric: _summarize_distribution(v[0], v[1:], .95) for metric, v in values.items()
        }
    for name, (candidate, reference) in contrasts.items():
        result = dict(candidate=candidate, reference=reference, metrics={})
        for metric, series in scores[candidate].items():
            diff = series - scores[reference][metric]
            level = 1 - .05 / len(contrasts) if metric == report["primary"] else .95
            result["metrics"][metric] = dict(
                level=level, **_summarize_distribution(diff[0], diff[1:], level))
        report["differences"][name] = result
    return report, local
