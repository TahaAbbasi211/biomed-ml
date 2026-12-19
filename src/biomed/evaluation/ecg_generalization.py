"""Development-only MIT-BIH DS1 patient exclusion, including detector error accounting."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import wfdb

from ..datasets.mitbih import AAMI_MAP, CLASSES, DEFAULT_ROOT, DS1, LABEL_OF, subject_ids_for
from ..models.weighted import weighted_decision_indices
from ..streaming import ECGStream
from ._split import fit_model
from .causal_replay import beat_pairs, mlii_index
from .generalization import (
    PastMedian, association, calibration, describe, fixed_tree, paired_change, shift, shift_summary,
)
from .probabilities import model_proba, validate_proba

EXTRA = -1
UNKNOWN = -2


class LowerGate(ECGStream):
    """Prespecified detection-only sensitivity analysis, with the original absolute floor."""
    energy_multiplier = 1.8
    schema = "mitbih-detection-1.8-v1"


class MorphologyStream(ECGStream):
    """Normalize each pre-anchor shape and compare with up to 16 earlier candidates."""
    schema = "mitbih-past-shape-v1"
    feature_names = (ECGStream.feature_names + ("rr_ratio", "amplitude_ratio", "shape_rms_delta")
                     + tuple(f"shape_{i}" for i in range(19))
                     + tuple(f"residual_{i}" for i in range(19)))

    def _clear(self):
        super()._clear()
        self._template = PastMedian(16)

    def _describe(self, features, wave):
        amplitude = features[4]
        shape = (wave[::5] - np.median(wave)) / max(amplitude, 1e-8)
        prior = self._template.update(np.r_[amplitude, shape])
        delta = shape - prior[1:] if prior is not None else np.zeros_like(shape)
        ratio = amplitude / max(prior[0], 1e-8) if prior is not None else 1.
        rr = features[0] / features[1] if features[1] else 1.
        return np.r_[features, rr, ratio, np.sqrt(np.mean(delta ** 2)), shape, delta]


class LowerGateMorphology(MorphologyStream):
    """Rebuild RR and template history at the alternative gate, before matching."""
    energy_multiplier = LowerGate.energy_multiplier
    schema = "mitbih-past-shape-1.8-v1"


@dataclass(frozen=True)
class Candidates:
    subject: str
    record: str
    positions: np.ndarray
    x: np.ndarray
    y: np.ndarray
    support: np.ndarray

    def __post_init__(self):
        if (not self.subject or not self.record or self.x.ndim != 2 or not self.x.size
                or self.y.shape != (len(self.x),) or self.positions.shape != self.y.shape
                or not np.isfinite(self.x).all() or self.positions.dtype.kind not in "iu"
                or np.any(self.positions < 0) or np.any(self.positions[1:] <= self.positions[:-1])
                or self.y.dtype.kind != "i" or not np.isin(self.y, range(-2, 4)).all()
                or self.support.shape != (4,) or self.support.dtype.kind not in "iu"
                or np.any(self.support < np.bincount(self.y[self.y >= 0], minlength=4))):
            raise ValueError("Invalid candidate alignment or reference counts")


def _detect(kind, record, x):
    stream = kind(record, fs=360, lead="MLII", unit="mV")
    rows = []
    for i in range(0, len(x), 3600):
        rows.extend(stream.push(record, i, x[None, i:i + 3600]))
    return rows


def read_ds1(root=DEFAULT_ROOT, *, lower_gate=False):
    """Build every descriptor before reference matching, resetting between recordings."""
    records, detectors = [], {}
    for key in DS1:
        path = str(root / key)
        raw = wfdb.read_record(path, layout="uniform")
        signal = raw.p_signal[:, mlii_index(raw.sig_name, raw.units, raw.fs)]
        reference = _detect(ECGStream if lower_gate else MorphologyStream, key, signal)
        alternative = _detect(LowerGateMorphology if lower_gate else LowerGate, key, signal)
        ann = wfdb.read_annotations(path, annotator="atr")
        ref, codes = zip(*[(int(s), LABEL_OF.get(AAMI_MAP[c], UNKNOWN))
                           for s, c in zip(ann.sample, ann.symbol, strict=True) if c in AAMI_MAP])
        codes = np.array(codes)
        support = np.bincount(codes[codes >= 0], minlength=4)
        subject = str(subject_ids_for([key])[0])
        detectors[key] = {}
        for name, candidates in (("lower_gate", alternative), ("reference", reference)):
            labels = np.full(len(candidates), EXTRA)
            pairs = beat_pairs(candidates, ref)
            for i, j in pairs:
                labels[i] = codes[j]
            detectors[key][name] = {
                "references": len(ref), "matched": len(pairs), "candidates": len(candidates),
                "v_reference": int(support[2]), "v_found": int((labels == 2).sum()),
            }
            if name == ("lower_gate" if lower_gate else "reference"):
                rows, target = candidates, labels
        records.append(Candidates(subject, key, np.array([f.anchor for f in rows]),
                                  np.stack([f.features for f in rows]), target, support))
    return records, detectors


def detector_metrics(counts):
    return {**counts, "sensitivity": counts["matched"] / counts["references"],
            "precision": counts["matched"] / counts["candidates"] if counts["candidates"] else None,
            "v_recall": counts["v_found"] / counts["v_reference"] if counts["v_reference"] else None,
            "extras": counts["candidates"] - counts["matched"]}


def detector_report(detectors):
    result = {}
    per_record = {}
    for name in ("reference", "lower_gate"):
        rows = {k: v[name] for k, v in detectors.items()}
        result[name] = detector_metrics({k: sum(row[k] for row in rows.values())
                                         for k in next(iter(rows.values()))})
        per_record[name] = {k: detector_metrics(row) for k, row in rows.items()}
    result["lower_minus_reference"] = {
        key: paired_change(*[{s: row[key] for s, row in per_record[name].items()}
                             for name in ("reference", "lower_gate")])
        for key in ("sensitivity", "v_recall", "precision", "extras")}
    return result


def classify_fold(records, subject, width):
    """Fit on matched training rows. Return scores for every held-out candidate."""
    train = [r for r in records if r.subject != subject]
    test = [r for r in records if r.subject == subject]
    if (not train or not test or len({r.record for r in records}) != len(records)
            or any(not 0 < width <= r.x.shape[1] for r in records)):
        raise ValueError("Invalid patient split, feature width or repeated recording")
    mask = [r.y >= 0 for r in train]
    x = np.concatenate([r.x[m, :width] for r, m in zip(train, mask)])
    y = np.concatenate([r.y[m] for r, m in zip(train, mask)])
    groups = np.repeat([r.subject for r in train], [int(m.sum()) for m in mask])
    if len(set(y)) < 2 or set(groups) != {r.subject for r in train}:
        raise ValueError("Insufficient supported training data")
    model = fit_model(fixed_tree(binary=False), x, y, groups)
    return {r.record: model_proba(model, r.x[:, :width], np.arange(4)) for r in test}


def classification_metrics(y, p, support, *, end_to_end, weights=None):
    """Last row is extra detections, last column is misses. Matched Q is out of scope."""
    y, support = np.asarray(y), np.asarray(support)
    if (y.ndim != 1 or y.dtype.kind not in "iu" or not np.isin(y, range(-2, 4)).all()
            or support.shape != (4,) or support.dtype.kind not in "iu" or (support < 0).any()):
        raise ValueError("Invalid labels or reference counts")
    p = validate_proba(p, n_rows=len(y), n_classes=4)
    table = np.zeros((5, 5), dtype=int)
    matched = y >= 0
    predictions = np.argmax(p, axis=1) if weights is None else weighted_decision_indices(p, weights)
    np.add.at(table, (y[matched], predictions[matched]), 1)
    if end_to_end:
        table[4, :4] = np.bincount(predictions[y == EXTRA], minlength=4)
        table[:4, 4] = support - table[:4, :4].sum(axis=1)
        if table.min() < 0:
            raise ValueError("More matches than reference beats")
    metrics = {}
    f1 = []
    for j, name in enumerate(CLASSES):
        actual, predicted, tp = int(table[j].sum()), int(table[:, j].sum()), int(table[j, j])
        value = 2 * tp / (actual + predicted) if actual + predicted else 0.
        f1.append(value)
        metrics[name] = dict(support=actual, predicted=predicted, f1=value,
                             precision=tp / predicted if predicted else None,
                             recall=tp / actual if actual else None)
    return {"matrix": table.tolist(), "per_class": metrics,
            "macro_nsv": float(np.mean(f1[:3])), "macro_nsvf": float(np.mean(f1)),
            "v_recall": metrics["V"]["recall"]}


def outcomes(records, scores, weights=None):
    """Separate decision performance from calibration of unchanged probabilities."""
    support = np.sum([r.support for r in records], axis=0)
    y = np.concatenate([r.y for r in records])
    p = np.concatenate([scores[r.record] for r in records])
    return {"matched": classification_metrics(y, p, support, end_to_end=False, weights=weights),
            "pipeline": classification_metrics(y, p, support, end_to_end=True, weights=weights),
            "calibration": calibration(y[y >= 0], p[y >= 0])}


def evaluate_ds1():
    """Compare two classifier inputs on exactly the same detections and LOPO folds."""
    records, detectors = read_ds1()
    subjects = sorted({r.subject for r in records})
    if len(subjects) != len(DS1) or len(detectors) != len(DS1):
        raise ValueError("Expected distinct DS1 subjects")
    patients, shifts, archives = {}, {}, {}
    base = len(ECGStream.feature_names)
    result = {"subjects": len(subjects), "class_order": CLASSES, "detector": detector_report(detectors)}
    for r in records:
        train = [s for s in records if s.subject != r.subject]
        x = np.concatenate([s.x[:, :base] for s in train])
        y = np.concatenate([s.y for s in train])
        stats = {"all": shift(x, r.x[:, :base], ECGStream.feature_names)}
        for i, name in enumerate(CLASSES):
            stats[name] = shift(x[y == i], r.x[r.y == i, :base], ECGStream.feature_names)
        shifts[r.subject] = stats
        patients[r.subject] = {"record": r.record, "training": sorted({s.subject for s in train}),
                               "shift": stats, "detectors": detectors[r.record]}
        archives[r.record + "_anchor"] = r.positions
        archives[r.record + "_label"] = r.y
    result["shift"] = shift_summary(shifts)
    for name, width in (("reference", base), ("past", len(MorphologyStream.feature_names))):
        start = perf_counter()
        oof = {}
        for subject in subjects:
            scores = classify_fold(records, subject, width)
            test = [r for r in records if r.subject == subject]
            patients[subject][name] = outcomes(test, scores)
            oof.update(scores)
        if set(oof) != set(detectors):
            raise ValueError("Incomplete held-out candidate predictions")
        archives.update({r + "_" + name: p for r, p in oof.items()})
        result[name] = outcomes(records, oof)
        result[name].update(features=width, elapsed_s=perf_counter() - start)
        result[name]["shift_vs_v_recall"] = association(
            {s: shifts[s]["V"]["distance"] for s in subjects},
            {s: patients[s][name]["pipeline"]["v_recall"] for s in subjects})
    result["paired"] = {}
    for section, metrics in (("matched", ("macro_nsv", "macro_nsvf", "v_recall")),
                             ("pipeline", ("macro_nsv", "macro_nsvf", "v_recall")),
                             ("calibration", ("log_loss", "brier", "ece"))):
        for metric in metrics:
            rows = [{s: patients[s][arm][section][metric] for s in subjects}
                    for arm in ("reference", "past")]
            for arm, row in zip(("reference", "past"), rows):
                result[arm].setdefault("patient_means", {})[section + "_" + metric] = describe(row.values())
            result["paired"][section + "_" + metric] = paired_change(*rows)
    return result, patients, archives
