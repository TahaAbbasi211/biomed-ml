"""Post hoc diagnostics on frozen decisions. No threshold or policy optimization."""
import numpy as np

from ..features.eeg_multichannel import MultiChannelEEGFeatures
from .eeg_generalization import past_high_scores
from .patient_statistics import PatientDesign
from .probabilities import validate_proba
from .seizure_events import score_record


def describe(x):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("Invalid diagnostic observations")
    if not len(a):
        return {"n": 0}
    return dict(n=len(a), median=float(np.median(a)), maximum=float(a.max()),
                quartiles=np.percentile(a, [25, 75]).tolist())


def confidence_audit(archive, records):
    """Secondary diagnostic on matched, in-scope beats. Never change decisions."""
    data = {}
    for key in records:
        y = archive[key + "_label"]
        p = validate_proba(archive[key + "_proba"], n_rows=len(y), n_classes=4)
        if y.ndim != 1 or not np.isin(y, range(-2, 4)).all() or key in data:
            raise ValueError("Invalid matched beat evidence")
        data[key] = (y[y >= 0], p[y >= 0])
    out = {}
    for j, name in ((1, "S"), (3, "F")):
        rows = []
        for y, p in data.values():
            calls = p.argmax(axis=1) == j
            high = calls & (p[:, j] >= .99)
            wrong = calls & (y != j)
            rows.append([calls.sum(), wrong.sum(), high.sum(), (high & wrong).sum()])
        counts = np.asarray(rows)
        total, wrong, high, errors = counts.sum(axis=0).tolist()
        out[name] = dict(calls=total, incorrect=wrong, calls_ge_99=high,
                         incorrect_ge_99=errors, people_with_incorrect_ge_99=int((counts[:, 3] > 0).sum()),
                         largest_person_incorrect_ge_99=int(counts[:, 3].max()))
    return out


def eeg_masks(n, events):
    """Distinguish decision ends from full containment and uncontaminated local background."""
    stop = np.arange(1, n + 1) * 1024
    start = stop - 1024
    overlap = np.zeros(n, bool)
    for a, b in events:
        overlap |= (stop > a) & (start < b)
    for a, b in events:
        ends = (stop >= a) & (stop < b)
        full = (start >= a) & (stop <= b)
        nearby = (start >= a - 120*256) & (stop <= b + 120*256) & ~overlap
        expanded = (stop >= a - 20*256) & (stop < b + 20*256)
        yield ends, full, nearby, expanded


def summarize_eeg(rows):
    """Count events at each gate. Never join consecutive scores across recording resets."""
    records = events = raw = adaptive = consecutive = detected = expanded_hits = 0
    values = {key: [] for key in ("decision", "contained", "nearby", "expanded")}
    differences, features = [], []
    for scores, x, annotations in rows:
        records += 1
        high = past_high_scores(scores)
        replay = score_record(high, .5, annotations)
        if x.shape != (len(high), 52) or not np.isfinite(x).all():
            raise ValueError("Misaligned EEG features")
        for masks, event in zip(eeg_masks(len(high), annotations), replay["events"], strict=True):
            ends, full, nearby, expanded = masks
            events += 1
            raw += int(np.any(scores[ends] >= .5))
            adaptive += int(np.any(high[ends]))
            consecutive += int(np.any((high & ends)[1:] & (high & ends)[:-1]))
            detected += int(event["latency_s"] is not None)
            expanded_hits += int(np.any(scores[expanded] >= .5))
            for k, mask in zip(values, masks):
                values[k].extend(scores[mask])
            if full.any() and nearby.any():
                differences.append(np.median(scores[full]) - np.median(scores[nearby]))
            features.append(x[full])
    if not events:
        raise ValueError("No reference events")
    detail = {k: dict(**describe(v), above_gate=int(np.sum(np.asarray(v) >= .5)))
              for k, v in values.items()}
    return dict(records=records, events=events, raw_gate=raw, adaptive_gate=adaptive,
                consecutive_inside=consecutive, detected=detected, expanded_gate=expanded_hits,
                scores=detail, event_minus_nearby=describe(differences),
                positive_contrasts=int(np.sum(np.asarray(differences) > 0))), np.vstack(features)


def feature_diagnostics(source, target):
    """Descriptive differences on complete ictal frames only. Bounds use the source only."""
    names = MultiChannelEEGFeatures().feature_names
    out = {}
    if not len(source) or not len(target):
        raise ValueError("No complete event frames")
    for name in ("log_rms_mean", "hjorth_mobility_mean", "beta_rel_mean", "spatial_ll_ratio"):
        a, b = [v[:, names.index(name)] for v in (source, target)]
        lo, hi = np.percentile(a, [1, 99])
        out[name] = dict(source=describe(a), target=describe(b), source_bounds=[float(lo), float(hi)],
                         below=int((b < lo).sum()), above=int((b > hi).sum()))
    return out


def match_clocks(anchors, native, *, rounded):
    """Earliest feasible match with integer arithmetic, returning native annotation indices."""
    anchors, native = np.asarray(anchors), np.asarray(native)
    for times in (anchors, native):
        if times.ndim != 1 or times.dtype.kind not in "iu" or np.any(times > np.iinfo(np.int32).max):
            raise ValueError("Expected integer sample offsets in a single recording")
    anchors, native = (a.astype(np.int64, copy=False) for a in (anchors, native))
    if (np.any(np.diff(anchors) <= 0) or np.any(np.diff(native) <= 0)
            or np.any(anchors < 0) or np.any(native < 0)):
        raise ValueError("Unordered or negative ECG clocks")
    ref = (native * 360 + 128) // 257 if rounded else native * 360
    scale = 1 if rounded else 257
    j = 0
    result = np.full(len(anchors), -1)
    for i, t in enumerate(anchors):
        while j < len(ref) and ref[j] < (t - 54) * scale:
            j += 1
        if j < len(ref) and ref[j] <= (t + 54) * scale:
            result[i] = j
            j += 1
    return result


def class_errors(tables, probabilities, labels, offsets, category, *, draws=20000):
    """Separate misses and false calls. Delete whole people from the original cohort."""
    if category not in (1, 3) or len(tables) < 2:
        raise ValueError("Expected S or F and multiple patients")
    design = PatientDesign.create(tables, draws, np.random.default_rng(42))
    cm = design.combine(tables)
    row = cm[0, category]
    column = cm[0, :, category]
    support = cm[:, category].sum(axis=1)
    correct = cm[:, category, category]
    n = len(tables)
    patients = support[1:n+1]
    hits = correct[1:n+1]
    eligible = patients > 0
    keep = labels == category
    p = probabilities[keep]
    if (not len(p) or len(p) != row[:4].sum() or np.sum(p.argmax(axis=1) == category) != row[category]
            or len(offsets) != len(labels) or not np.isfinite(offsets[keep]).all()):
        raise ValueError("Incorrect matched class evidence")
    deleted = slice(n+1, 2*n+1)
    valid = support[deleted] > 0
    recall = correct[deleted][valid] / support[deleted][valid]
    top_two = np.argsort(-p, axis=1, kind="stable")[:, :2]
    return dict(support=int(row.sum()), matched=len(p), missed=int(row[4]),
                true_row=row.tolist(), predicted_column=column.tolist(),
                conditional_recall=float(row[category] / len(p)),
                top_two=int(np.any(top_two == category, axis=1).sum()),
                true_probability=describe(p[:, category]),
                absolute_offset_ms=describe(np.abs(offsets[keep])),
                false_call_probability=describe(probabilities[
                    (probabilities.argmax(axis=1) == category) & ~keep & (labels != -2), category]),
                eligible=int(eligible.sum()), zero_hits=int(np.sum(eligible & (hits == 0))),
                largest_support=int(patients.max()), largest_hits=int(hits[patients.argmax()]),
                patient_recall=describe(hits[eligible] / patients[eligible]),
                absent_draws=int(np.sum(support[design.draws] == 0)),
                delete_recall_range=[float(recall.min()), float(recall.max())])
