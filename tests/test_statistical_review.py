"""Negative controls for the Part 6 statistical review."""
from types import SimpleNamespace

import numpy as np
import pytest

from biomed.evaluation.patient_refits import (
    composition_sensitivity, fit_pair, pair_rounds, summarize_refits,
)
from biomed.evaluation.patient_statistics import PatientDesign, common_delay, eeg_metrics
from scripts.analyse_patient_statistics import analyse
from scripts.report_patient_statistics import check_rate, check_refits
from scripts.simulate_patient_statistics import run


def test_patient_identity_and_deletion_influence():
    d = PatientDesign.create(iter([2, 0, 1]), 20, np.random.default_rng(42))
    assert d.subjects == (0, 1, 2)
    a = d.combine({0: 0, 1: 0, 2: 0})
    b = d.combine({0: 3, 1: -1, 2: -1})
    row = d.compare(a, b, family_size=8)
    assert row["patient"]["delete_sign_reversals"] == 1
    assert row["patient"]["max_abs_delete_shift"] == pytest.approx(4/3)
    with pytest.raises(ValueError):
        PatientDesign.create([1, np.nan], 20, np.random.default_rng(42))


@pytest.mark.parametrize("bad", [[1, 0, .1, 3, 1], [1, 1, 0, np.inf, 1], [1, 0, 2, 1]])
def test_reject_invalid_eeg_observations(bad):
    with pytest.raises(ValueError):
        eeg_metrics([bad])


@pytest.mark.parametrize("delay", [-1, np.inf, np.nan])
def test_unmatched_detection_is_still_validated(delay):
    d = PatientDesign.create([0, 1], 20, np.random.default_rng(42))
    with pytest.raises(ValueError, match="delay"):
        common_delay(d, {0: {"e": None}, 1: {}}, {0: {"e": delay}, 1: {}})


def test_one_sided_mechanical_gains_cannot_advance_holm():
    ids = list("abcdefghij")
    eeg = {k: {s: [1, 1, int(k == "tree_fixed" and s != "a"), 3600, 20] for s in ids}
           for k in ("tree_fixed", "tree_adaptive", "logistic_adaptive")}
    latency = {k: {s: {"event": 1.} for s in ids} for k in eeg}
    ecg = {k: {s: np.diag([2, 2, 2, 2, 0]) for s in ids}
           for k in ("original", "lower", "v_cost")}
    # Keep macro-F1 unchanged by exchanging N and V reference errors.
    for matrix in ecg["v_cost"].values():
        matrix[0, :3] = [1, 0, 1]
    for k in ("original", "lower"):
        for matrix in ecg[k].values():
            matrix[2, :3] = [1, 0, 1]
    result, _ = analyse(eeg, latency, ecg, draws=50)
    reserved = result["ecg"]["contrasts"]["v_cost_minus_lower"]["V_recall"]
    assert reserved["positive"] == 10 and reserved["holm_p"] is None
    tested = result["eeg"]["contrasts"]["tree_adaptive_minus_tree_fixed"]["false_per_h"]
    assert tested["nonzero_pairs"] == 9
    assert tested["holm_p"] == 8 * 2 / 2**9
    ecg["v_cost"]["a"][0, :3] = [1, 1, 0]
    with pytest.raises(ValueError, match="outside V"):
        analyse(eeg, latency, ecg, draws=50)
    ecg["v_cost"]["a"][0, :3] = [1, 0, 1]
    ecg["v_cost"]["a"][2, :3] = [2, 0, 0]
    with pytest.raises(ValueError, match="V recall"):
        analyse(eeg, latency, ecg, draws=50)
    latency["tree_fixed"]["a"]["event"] = None
    with pytest.raises(ValueError, match="Delay support"):
        analyse(eeg, latency, ecg, draws=50)


def history():
    data = {s: [] for s in "abcd"}
    for i, round_pairs in enumerate(pair_rounds(data)):
        for held in round_pairs:
            for s in held:
                row = {"excluded": list(held), "training": sorted(set(data) - set(held)),
                       "lower": dict(macro_nsvf=.5, v_recall=None if s == "d" else .4),
                       "v_cost": dict(macro_nsvf=.5, v_recall=None if s == "d" else
                                      .4 + .1 * (i + "abc".index(s)))}
                if not i:
                    row["importance"] = {"rhythm": 0., "shape": 0.}
                data[s].append(row)
    return data


def test_mixture_by_expanding_draws_and_preserving_rounds():
    data = history()
    report = composition_sensitivity(data, eeg=False, draws=5000)
    counts = np.random.default_rng([6042, 4]).multinomial(4, [.25]*4, 5000)
    expanded = [np.repeat(np.arange(3), row[:3]) for row in counts if row[:3].sum()]
    means = np.array([.1 * (x.mean() + np.arange(3)) for x in expanded])
    effect = report["effects"]["v_recall"]
    assert effect["eligible"] == 3 and effect["valid"] == len(means) < 5000
    np.testing.assert_allclose(effect["round_changes"], [.1, .2, .3])
    np.testing.assert_allclose(effect["scenario_range"], np.percentile(means, [2.5, 97.5]))
    assert effect["between_variance"] == pytest.approx(np.var([.1, .2, .3]))
    assert effect["within_variance"] + effect["between_variance"] == pytest.approx(means.var())
    assert effect["total_variance"] == pytest.approx(means.var())
    assert report["effects"]["macro_nsvf"]["total_variance"] == 0


def test_reject_changed_membership_support_or_outcome():
    with pytest.raises(ValueError, match="held pair"):
        fit_pair([SimpleNamespace(subject=s, record=s) for s in "abcd"], "aab", False)
    data = history()
    data["a"][1]["training"].append("a")
    with pytest.raises(ValueError, match="membership"):
        summarize_refits(data, eeg=False)
    data = history()
    data["d"][2]["lower"]["v_recall"] = .1
    with pytest.raises(ValueError, match="support"):
        summarize_refits(data, eeg=False)
    data = history()
    data["a"][1]["lower"]["macro_nsvf"] = np.nan
    with pytest.raises(ValueError, match="outcome"):
        summarize_refits(data, eeg=False)


def test_report_checks_person_and_reference_support():
    data = history()
    paired = {"subjects": sorted(data), "counts": {"lower": {
        s: np.diag([1, 2, int(s != "d"), 1, 0]) for s in data}}}
    entry = summarize_refits(data, eeg=False)
    check_refits("ecg", data, paired, entry)
    paired["counts"]["lower"]["d"][2, 2] = 3
    with pytest.raises(ValueError, match="support"):
        check_refits("ecg", data, paired, entry)
    with pytest.raises(ValueError, match="summaries"):
        check_refits("ecg", data, paired, dict(entry, fits=7))
    with pytest.raises(ValueError, match="cohort"):
        check_refits("ecg", data, dict(paired, subjects=list("abce")), entry)


def test_simulation_seed_and_rate_integrity():
    result = run(repetitions=5, draws=20)
    assert result == run(repetitions=5, draws=20)
    assert result["family"]["holm"]["count"] <= result["family"]["unadjusted"]["count"]
    assert set(result["scenarios"]) == {"10", "17", "22"}
    check_rate({"count": 0, "rate": 0., "mc_se": 0.})
    with pytest.raises(ValueError, match="Inconsistent"):
        check_rate({"count": 0, "rate": 1., "mc_se": 0.})
