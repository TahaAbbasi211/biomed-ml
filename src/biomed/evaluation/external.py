"""One source-only refit and locked, record-local replay for the external pilot."""
from collections import Counter
import hashlib

import numpy as np

from ..datasets.chbmit import COMMON_18_CHANNELS
from ..datasets.external import digest, incart_references, incart_signal, siena_record
from ..datasets.mitbih import CLASSES
from ..features.eeg_multichannel import MultiChannelEEGFeatures
from ..streaming import EEGStream
from ._split import fit_model
from .causal_replay import beat_pairs
from .ecg_generalization import EXTRA, LowerGateMorphology, classification_metrics, detector_metrics
from .eeg_generalization import past_high_scores
from .generalization import calibration, fixed_tree, shift
from .patient_statistics import PatientDesign, ecg_metrics, interval, ratio
from .probabilities import model_proba, positive_proba
from .seizure_events import patient_statistics, score_record, summarize

DRAWS = 20_000
SEED = 42


def archive_hashes(folder):
    """Bind the three local artifacts together for accidental change detection."""
    return {name: digest(folder / name) for name in ("summary.json", "patients.json", "predictions.npz")}


def fit_source(records, cohort, *, eeg):
    """Fit one fixed model. Only target membership keys are visible to the fit guard."""
    subjects = {r.subject for r in records}
    ids = {r.record for r in records}
    if (not records or len(ids) != len(records) or not cohort or set(cohort) & ids
            or any(not isinstance(key, str) or not key.strip()
                   for key in (*subjects, *ids, *cohort, *cohort.values()))
            or len(set(cohort.values())) != len(cohort) or subjects.intersection(cohort.values())):
        raise ValueError("Empty, repeated or overlapping source and target identities")
    mask = [(r.labels if eeg else r.y) >= 0 for r in records]
    x = np.concatenate([(r.features if eeg else r.x)[m] for r, m in zip(records, mask)])
    y = np.concatenate([(r.labels if eeg else r.y)[m] for r, m in zip(records, mask)])
    groups = np.repeat([r.subject for r in records], [int(m.sum()) for m in mask])
    if (set(groups) != subjects or set(y) != set(range(2 if eeg else 4))
            or x.shape != (len(y), 52 if eeg else 48) or not np.isfinite(x).all()):
        raise ValueError("Incomplete source classes, features or subjects")
    tree = fixed_tree(binary=eeg)
    if (tree.early_stopping is not False or tree.max_iter != (40 if eeg else 50)
            or tree.random_state != SEED or tree.max_leaf_nodes != 15
            or tree.class_weight != ("balanced" if eeg else None)):
        raise ValueError("Source model settings changed")
    model = fit_model(tree, x, y, groups)
    if model.n_iter_ != tree.max_iter:
        raise ValueError("Unexpected source iteration count")
    h = hashlib.sha256()
    for a in (x, y, groups):
        h.update(np.ascontiguousarray(a).tobytes())
    audit = dict(subjects=len(subjects), records=len(records), fitted_rows=len(y),
                 excluded_rows=sum(len(m) for m in mask) - len(y), features=x.shape[1],
                 classes=np.bincount(y).tolist(), matrix_sha256=h.hexdigest(),
                 model=type(tree).__name__, parameters=tree.get_params(), iterations=int(model.n_iter_))
    return model, x, audit


def siena_features(blocks, record, seconds):
    """No label argument. Require a complete four-second grid with no clock repair."""
    stream = EEGStream(record, fs=256, channels=COMMON_18_CHANNELS, unit="uV")
    rows = []
    for block in blocks:
        for frame in stream.push(record, stream.next_sample, block):
            if frame.anchor != len(rows) * 1024 or frame.available_at != frame.anchor + 1024:
                raise ValueError("Discontinuous EEG frames")
            rows.append(frame.features)
    if not rows or len(rows) * 4 != seconds or stream.next_sample != seconds * 256:
        raise ValueError("Incomplete EEG exposure")
    return np.stack(rows)


def replay_siena(model, record, blocks, seconds):
    """Apply the source model and fixed alert policy before reading any reference event."""
    x = siena_features(blocks, record, seconds)
    p = positive_proba(model, x)
    return x, p, past_high_scores(p)


def evaluate_siena(folder, cohort, model, source):
    histories, arrays, features = {}, {}, []
    for record, subject in cohort.items():
        blocks, events, clock = siena_record(folder, record)
        x, p, high = replay_siena(model, record, blocks, clock["seconds"])
        row = score_record(high, .5, events)
        histories[subject] = dict(record=record, clock=clock, replay=row)
        arrays[record + "_proba"] = p
        arrays[record + "_available_at"] = np.arange(1, len(p)+1) * 1024
        features.append(x)
    summary = eeg_summary(histories)
    summary["shift"] = shift(source, np.concatenate(features), MultiChannelEEGFeatures().feature_names)
    return summary, histories, arrays


def eeg_summary(histories):
    """Rebuild the patient bootstrap and single exact-duration check from validated rows."""
    exact = [v["replay"] for v in histories.values() if not v["clock"]["end_difference_s"]]
    if len(exact) != 1:
        raise ValueError("Unexpected exact-duration subgroup")
    summary = patient_statistics({k: [v["replay"]] for k, v in histories.items()}, DRAWS, SEED)
    summary.update(subjects=len(histories), exact_duration_only=summarize(exact),
                   end_trim_s=sum(v["clock"]["end_difference_s"] for v in histories.values()),
                   tail_s=sum(v["clock"]["incomplete_tail_s"] for v in histories.values()))
    return summary


def replay_incart(model, record, signal):
    """Process the buffered lead-II proxy on the MLII model grid, without annotations."""
    detector = LowerGateMorphology(record, fs=360, lead="MLII", unit="mV")
    frames = []
    for i in range(0, len(signal), 3600):
        frames.extend(detector.push(record, i, signal[None, i:i+3600]))
    x = np.asarray([f.features for f in frames]).reshape(-1, 48)
    p = model_proba(model, x, np.arange(4)) if frames else np.empty((0, 4))
    return frames, x, p


def score_incart(frames, proba, times, codes):
    """Count all extras and all four-class misses, including zero-candidate records."""
    if (codes.shape != (len(times),) or codes.dtype.kind != "i"
            or not np.isin(codes, [-2, 0, 1, 2, 3]).all() or not len(codes)):
        raise ValueError("Invalid INCART reference labels")
    matched = beat_pairs(frames, times)
    y = np.full(len(frames), EXTRA)
    for i, j in matched:
        y[i] = codes[j]
    support = np.bincount(codes[codes >= 0], minlength=4)
    table = classification_metrics(y, proba, support, end_to_end=True)
    detection = detector_metrics(dict(references=len(codes), matched=len(matched),
                                      candidates=len(frames), v_reference=int(support[2]),
                                      v_found=int((y == 2).sum())))
    return y, table, detection


def ecg_statistics(counts, draws=DRAWS):
    """Use one patient multiplicity design across all endpoints, including absent classes."""
    design = PatientDesign.create(counts, draws, np.random.default_rng(SEED))
    tables = design.combine(counts)
    n = len(counts)
    result = {"subjects": n, "matrix": tables[0].tolist(), "class_order": list(CLASSES),
              "draws": draws, "seed": SEED, "metrics": {}}
    for key, pooled in ecg_metrics(tables).items():
        patients = pooled[1:n+1]
        valid = np.isfinite(patients)
        weights = design.counts[:, valid]
        means = ratio(weights @ patients[valid], weights.sum(axis=1))
        result["metrics"][key] = {
            "eligible": int(valid.sum()), "pooled": interval(pooled[0], pooled[design.draws]),
            "patient": interval(means[0], means[design.draws])}
    return result


def evaluate_incart(folder, cohort, model, source):
    histories, arrays, features = {}, {}, []
    for record, subject in cohort.items():
        path = folder / record
        frames, x, p = replay_incart(model, record, incart_signal(path, subject))
        times, codes, excluded, outside = incart_references(path)
        y, table, detector = score_incart(frames, p, times, codes)
        histories[subject] = dict(record=record, detector=detector, pipeline=table,
                                  excluded=excluded, pre_start=outside)
        arrays[record + "_proba"] = p
        arrays[record + "_anchor"] = np.array([f.anchor for f in frames], dtype=int)
        arrays[record + "_available_at"] = np.array([f.available_at for f in frames], dtype=int)
        arrays[record + "_label"] = y
        features.append(x)
    result = ecg_summary(histories, arrays)
    result["shift"] = shift(source, np.concatenate(features), LowerGateMorphology.feature_names)
    return result, histories, arrays


def ecg_summary(histories, arrays):
    """Recompute all non-feature endpoints from verified matches and raw probabilities."""
    unsupported, pre_start = Counter(), Counter()
    for row in histories.values():
        pre_start.update(row["pre_start"])
        unsupported.update(row["excluded"])
    result = ecg_statistics({k: v["pipeline"]["matrix"] for k, v in histories.items()})
    detection = detector_metrics({k: sum(row["detector"][k] for row in histories.values())
                                  for k in ("references", "matched", "candidates", "v_reference", "v_found")})
    p, y = [np.concatenate([arrays[row["record"] + suffix] for row in histories.values()])
            for suffix in ("_proba", "_label")]
    support = np.asarray(result["matrix"])[:4].sum(axis=1)
    pooled = classification_metrics(y, p, support, end_to_end=True)
    if (pooled["matrix"] != result["matrix"] or int(support.sum()) + sum(unsupported.values())
            != detection["references"] or int((y == EXTRA).sum()) != detection["extras"]):
        raise ValueError("INCART counts do not reconcile")
    result.update(detector=detection, pre_start=dict(pre_start),
                  hours=.5 * len(histories), per_class=pooled["per_class"],
                  unsupported=dict(unsupported), matched_calibration=calibration(y[y >= 0], p[y >= 0]))
    return result
