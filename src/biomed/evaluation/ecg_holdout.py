"""Fit DS1 decision policies and score aligned fixed MIT-BIH holdout predictions."""
import numpy as np

from ..data import SampleMetadata
from ..datasets.mitbih import DS1, DS2, DS2_STRICT, MITBIHDataset, subject_ids_for
from ..models.calibrated import CalibrationMap
from ..models.weighted import weighted_decision_indices
from ._split import validate_groups
from .calibration_cv import probability_metrics, select_weights
from .ecg_paired import paired_ecg_summary
from .mitbih import CONVENTIONAL, PROTOCOLS, STRICT, resolve_split
from .probabilities import validate_proba


BASES = ("hist_gb", "logreg", "rf")
SELECTED = "hist_gb_75"
RULE_SOURCE = {"raw": "raw", "temperature": "temperature", "sigmoid": "sigmoid",
               "sigmoid_f1": "sigmoid", "sigmoid_f0_historical": "sigmoid"}
CONTRASTS = {
    **{f"{k}_joint_minus_raw": (f"{k}/sigmoid_f1", f"{k}/raw") for k in BASES},
    **{f"{k}_minus_hist_gb": (f"{k}/raw", "hist_gb/raw") for k in ("logreg", "rf", SELECTED)},
}


def fit_ds1_policy(data, meta, y):
    """Train final maps and weights from raw DS1 OOF rows in verified beat order."""
    if set(meta.record_ids) != set(DS1) or not np.array_equal(
            meta.subject_ids, subject_ids_for(meta.record_ids)):
        raise ValueError("Calibration requires DS1 subjects only")
    for field, expected in (("sample_ids", meta.sample_ids), ("record_ids", meta.record_ids),
                            ("subject_ids", meta.subject_ids), ("targets", y)):
        if not np.array_equal(data[field], expected):
            raise ValueError(f"DS1 archive alignment mismatch for {field}")
    fold = data["outer_fold"]
    if (fold.shape != (len(meta),) or not np.array_equal(np.unique(fold), np.arange(5))
            or any(len(np.unique(fold[meta.subject_ids == g])) != 1
                   for g in np.unique(meta.subject_ids))):
        raise ValueError("Invalid DS1 outer subject assignment")
    p = validate_proba(data["proba_raw"], len(meta), 4)
    maps = {m: CalibrationMap(m).fit(p, y) for m in ("temperature", "sigmoid")}
    scores = maps["sigmoid"].transform(p)
    weights = {"sigmoid_f1": select_weights(y, scores, 1.),
               "sigmoid_f0_historical": select_weights(y, scores, 0.)}
    return maps, weights


def holdout_masks(train, train_y, test, test_y):
    """Verify both named populations and return masks relative to DS2 row order."""
    if len(train) != len(train_y) or len(test) != len(test_y):
        raise ValueError("Targets and identities differ in length")
    ds = MITBIHDataset(use_cache=False)
    meta = SampleMetadata(*(np.concatenate([getattr(train, k), getattr(test, k)])
                            for k in ("subject_ids", "record_ids", "sample_ids", "sample_positions")))
    y = np.concatenate([train_y, test_y])
    masks, audits = {}, {}
    for protocol in (STRICT, CONVENTIONAL):
        a, b = PROTOCOLS[protocol]
        ev = dict(type="holdout", protocol=protocol, train_groups=a, test_groups=b)
        split = resolve_split(ds, ev, meta, meta.sample_ids, y, meta.record_ids)
        if not np.array_equal(meta.sample_ids[split.train], train.sample_ids):
            raise ValueError("Training membership differs from DS1")
        masks[protocol] = split.test[len(train):]
        audits[protocol] = split.audit
    strict = masks[STRICT]
    if (not masks[CONVENTIONAL].all() or set(test.record_ids) != set(DS2)
            or set(test.record_ids[strict]) != set(DS2_STRICT)
            or set(test.record_ids[~strict]) != {"202"}):
        raise ValueError("Unexpected strict or conventional membership")
    return masks, audits


def apply_policy(raw, maps, weights):
    """Return separate probability and decision tables without using test labels."""
    probabilities = {"raw": validate_proba(raw, n_classes=4)}
    probabilities.update({m: mapping.transform(raw) for m, mapping in maps.items()})
    rules = RULE_SOURCE if maps else {"raw": "raw"}
    if set(probabilities) != set(rules.values()) or set(weights) != (set(rules) - set(probabilities)):
        raise ValueError("Incomplete decision policy")
    decisions = {rule: weighted_decision_indices(probabilities[source],
                                                  weights.get(rule, [1.] * 4))
                 for rule, source in rules.items()}
    return probabilities, decisions


def score_cohort(targets, subjects, mask, probabilities, predictions, *, draws=10000):
    """Validate full row alignment before applying a one-dimensional boolean mask."""
    targets = np.asarray(targets)
    if targets.ndim != 1 or targets.dtype.kind not in "iu" or not np.isin(targets, range(4)).all():
        raise ValueError("Expected a vector of N/S/V/F target codes")
    n = len(targets)
    mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != (n,) or not mask.any():
        raise ValueError("Expected a nonempty boolean cohort mask with one entry per beat")
    subjects = validate_groups(subjects, n)
    expected = {f"{k}/{r}" for k in BASES for r in RULE_SOURCE} | {f"{SELECTED}/raw"}
    if set(predictions) != expected:
        raise ValueError("Expected the complete locked set of 16 decision rules")
    sources = {f"{k}/{r}" for k in BASES for r in RULE_SOURCE.values()} | {f"{SELECTED}/raw"}
    if set(probabilities) != sources:
        raise ValueError("Expected the complete set of locked probability sources")
    probabilities = {k: validate_proba(v, n, 4) for k, v in probabilities.items()}
    predictions = {k: np.asarray(v) for k, v in predictions.items()}
    for key, value in predictions.items():
        if value.shape != (n,) or value.dtype.kind not in "iu" or not np.isin(value, range(4)).all():
            raise ValueError(f"Expected one N/S/V/F prediction per beat for {key}")
    y = targets[mask]
    decisions = {k: v[mask] for k, v in predictions.items()}
    paired, private = paired_ecg_summary(y, subjects[mask], decisions, CONTRASTS,
                                         draws=draws, seed=42)
    metrics = {}
    for key, pred in decisions.items():
        model, rule = key.split("/")
        source = f"{model}/{RULE_SOURCE[rule]}"
        p = probabilities[source][mask]
        scores = probability_metrics(y, p, pred)
        for field in ("accuracy", "macro_f1_nsv", "macro_f1_nsvf"):
            np.testing.assert_allclose(scores[field], paired["rules"][key][field]["estimate"])
        # A probability source is shared by the two weighted and unweighted rules.
        del scores["reliability"], scores["reliability_s"], scores["class_order"]
        metrics[key] = dict(probability_source=source, **scores)
    return dict(metrics=metrics, bootstrap=paired), private
