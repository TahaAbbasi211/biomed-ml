"""Training-composition sensitivity on frozen Part 5 rules, never hyperparameter selection."""
import numpy as np

from ._split import fit_model
from .ecg_generalization import outcomes
from .eeg_generalization import past_high_scores
from .generalization import describe, fixed_tree
from .patient_statistics import PatientDesign
from .probabilities import model_proba
from .seizure_events import score_record, summarize


def pair_rounds(subjects, *, rounds=3, seed=42):
    """Round robin without repeated pairs. Each round tests each person once."""
    ids = sorted(subjects)
    n = len(ids)
    if n < 4 or n % 2 or len(set(ids)) != n or not 1 <= rounds < n:
        raise ValueError("Expected distinct even cohort and fewer rounds than patients")
    ring = np.random.default_rng(seed).permutation(ids).tolist()
    for _ in range(rounds):
        yield list(zip(ring[:n // 2], reversed(ring[n // 2:])))
        ring = [ring[0], ring[-1], *ring[1:-1]]


def shuffle_blocks(x, columns, width, rng):
    """Shuffle a joint column set within one chronological recording, with a fixed tail."""
    x = np.asarray(x)
    c = np.asarray(columns)
    if (x.ndim != 2 or type(width) is not int or width < 1 or c.ndim != 1
            or not len(c) or c.dtype.kind not in "iu" or np.any(c < 0)
            or np.any(c >= x.shape[1]) or len(set(c)) != len(c)):
        raise ValueError("Invalid feature block specification")
    n = len(x) // width
    order = np.arange(n * width).reshape(n, width)
    indices = order[rng.permutation(n)].ravel()
    result = x.copy()
    result[:len(indices), c] = x[indices][:, c]
    return result


def _xy(record, eeg):
    return (record.features, record.labels) if eeg else (record.x, record.y)


def fit_pair(records, excluded, eeg):
    """Fit the same Part 5 classifier outside the held pair. Do not mask evaluation inputs."""
    subjects = {r.subject for r in records}
    if (len(excluded) != 2 or len(set(excluded)) != 2 or not set(excluded) < subjects
            or len({r.record for r in records}) != len(records)):
        raise ValueError("Invalid held pair or duplicate record")
    x, y, groups = [], [], []
    for r in records:
        if r.subject not in excluded:
            values, labels = _xy(r, eeg)
            keep = labels >= 0
            x.append(values[keep])
            y.append(labels[keep])
            groups.extend([r.subject] * int(keep.sum()))
    if set(groups) != subjects.difference(excluded) or len(np.unique(np.concatenate(y))) < 2:
        raise ValueError("Insufficient training support")
    return fit_model(fixed_tree(binary=eeg), np.concatenate(x), np.concatenate(y), np.asarray(groups))


def block_importance(model, records, scores, eeg, rng):
    """Within-person pooled delta Brier over five permutations per feature set."""
    if len({r.subject for r in records}) != 1:
        raise ValueError("Expected one held-out patient")
    groups = ({"amplitude_line": range(8), "bands": range(24, 44)} if eeg
              else {"rhythm": [0, 1, 2, 7], "shape": range(9, 48)})
    labels = np.arange(2 if eeg else 4)

    def loss(columns=None):
        errors = []
        for r in records:
            x, y = _xy(r, eeg)
            if columns is None:
                p = scores[r.record]
            else:
                changed = shuffle_blocks(x, columns, 15 if eeg else 16, rng)
                p = model_proba(model, changed, labels)
            valid = y >= 0
            delta = p[valid] - (y[valid, None] == labels)
            errors.append(delta[:, 1] ** 2 if eeg else (delta ** 2).sum(axis=1))
        values = np.concatenate(errors)
        if not len(values):
            raise ValueError("No labeled observations")
        return float(values.mean())

    baseline = loss()
    return {name: float(np.mean([loss(cols) - baseline for _ in range(5)]))
            for name, cols in groups.items()}


def held_scores(model, records, eeg, importance_rng=None):
    """Predict all rows before using held-out labels for measurement."""
    scores = {r.record: model_proba(model, _xy(r, eeg)[0], np.arange(2 if eeg else 4))
              for r in records}
    report = {}
    if eeg:
        for policy in ("fixed", "adaptive"):
            rows = []
            for r in records:
                p = scores[r.record][:, 1]
                signal = past_high_scores(p) if policy == "adaptive" else p
                rows.append(score_record(signal, .5, r.events))
            summary = summarize(rows)
            report[policy] = {k: summary[k] for k in ("sensitivity", "false_per_h", "time_in_warning")}
    else:
        for policy, weights in (("lower", None), ("v_cost", [1, 1, 2, 1])):
            summary = outcomes(records, scores, weights)["pipeline"]
            report[policy] = {k: summary[k] for k in ("macro_nsvf", "v_recall")}
    if importance_rng is not None:
        report["importance"] = block_importance(model, records, scores, eeg, importance_rng)
    return report


def refit_study(records, *, eeg):
    """Descriptive variability only. No independence assumption across repeated fits."""
    subjects = sorted({r.subject for r in records})
    rng = np.random.default_rng(42)
    history = {s: [] for s in subjects}
    for i, pairs in enumerate(pair_rounds(subjects)):
        for held in pairs:
            model = fit_pair(records, held, eeg)
            for s in held:
                test = [r for r in records if r.subject == s]
                row = held_scores(model, test, eeg, rng if i == 0 else None)
                row["excluded"] = list(held)
                row["training"] = sorted(set(subjects) - set(held))
                history[s].append(row)
        print("Completed round", i + 1, flush=True)
    return summarize_refits(history, eeg=eeg), history


def summarize_refits(history, *, eeg):
    """Reconstruct the seeded exclusions and check person-level evidence before pooling."""
    subjects = sorted(history)
    policies = ("fixed", "adaptive") if eeg else ("lower", "v_cost")
    metrics = ("sensitivity", "false_per_h", "time_in_warning") if eeg else ("macro_nsvf", "v_recall")
    feature_sets = {"amplitude_line", "bands"} if eeg else {"rhythm", "shape"}
    for i, pairs in enumerate(pair_rounds(subjects)):
        for held in pairs:
            for subject in held:
                rows = history[subject]
                if len(rows) != 3 or rows[i]["excluded"] != list(held) or (
                        rows[i]["training"] != sorted(set(subjects) - set(held))):
                    raise ValueError("Unexpected refit membership")
                row = rows[i]
                if i == 0:
                    imp = row["importance"]
                    if set(imp) != feature_sets or not np.isfinite(list(imp.values())).all():
                        raise ValueError("Invalid importance control")
                for arm in policies:
                    if set(row[arm]) != set(metrics):
                        raise ValueError("Unexpected refit metrics")
                    for metric, value in row[arm].items():
                        if value is None and metric in ("sensitivity", "v_recall"):
                            continue
                        if (value is None or not np.isfinite(value) or value < 0 or
                                (metric != "false_per_h" and value > 1)):
                            raise ValueError("Invalid refit outcome")
                for metric in metrics:
                    if any((row[arm][metric] is None) != (rows[0][policies[0]][metric] is None)
                           for arm in policies):
                        raise ValueError("Changing refit support")
    example = history[subjects[0]][0]
    result = {"patients": len(subjects), "training_patients": len(subjects) - 2,
              "fits": 3 * len(subjects) // 2, "seed": 42, "importance": {}}
    for name in example["importance"]:
        result["importance"][name] = describe(v[0]["importance"][name] for v in history.values())
    for arm in policies:
        result[arm] = {}
        for metric in example[arm]:
            samples = [[row[arm][metric] for row in h] for h in history.values()]
            eligible = [r for r in samples if None not in r]
            result[arm][metric] = {
                "eligible": len(eligible),
                "round_means": np.mean(eligible, axis=0).tolist() if eligible else None,
                "within_patient_range": describe(max(r) - min(r) for r in eligible),
            }
    return result


def composition_sensitivity(history, *, eeg, draws=20000, seed=6042):
    """Mix three fixed training rounds equally, resampling whole patients within each.

    The same multiplicities apply to both policies and every round. The variance
    decomposition describes this finite mixture, with no independent-fit claim.
    """
    summarize_refits(history, eeg=eeg)
    old, new = ("fixed", "adaptive") if eeg else ("lower", "v_cost")
    rng = np.random.default_rng([seed, len(history)])
    design = PatientDesign.create(history, draws, rng)
    result = {"seed": seed, "draws": draws, "contrast": new + "_minus_" + old, "effects": {}}
    for metric in history[design.subjects[0]][0][old]:
        supported = np.array([history[s][0][old][metric] is not None for s in design.subjects])
        weights = design.counts[design.draws, supported]
        valid = weights.sum(axis=1) > 0
        out = {"eligible": int(supported.sum()), "valid": int(valid.sum())}
        result["effects"][metric] = out
        if not valid.any():
            continue
        changes = np.array([[r[new][metric] - r[old][metric] for r in history[s]]
                            for s, keep in zip(design.subjects, supported) if keep])
        weights = weights[valid]
        means = (weights @ changes) / weights.sum(axis=1, keepdims=True)
        out.update(round_changes=changes.mean(axis=0).tolist(),
                   scenario_range=np.quantile(means, [.025, .975]).tolist(),
                   within_variance=float(means.var(axis=0).mean()),
                   between_variance=float(means.mean(axis=0).var()),
                   total_variance=float(means.var()))
    return result
