"""Patient-level inference controls with explicit small-sample references."""
from itertools import product

import numpy as np
import pytest

from biomed.evaluation import patient_refits as refits
from biomed.evaluation.patient_statistics import (
    PatientDesign, common_delay, ecg_metrics, eeg_metrics, exact_sign_flip, holm,
)
from biomed.evaluation.chbmit_events import Recording
from scripts.analyse_patient_statistics import analyse, match_labels


def design(n=3):
    return PatientDesign.create(list("abcd"[:n]), 200, np.random.default_rng(42))


@pytest.mark.parametrize("effects", [[1, 0, 0], [1, -2, 1, 3], [0, 0], [1, 2, 3, 4],
                                     [.1, -.2, .3, -.4, .5]])
def test_exact_against_all_signs(effects):
    signs = np.array(list(product([-1, 1], repeat=len(effects))))
    p = np.mean(np.abs(signs @ effects) >= abs(sum(effects)) - 1e-12)
    assert exact_sign_flip(effects) == p
    assert exact_sign_flip(-np.asarray(effects)) == p
    assert exact_sign_flip(effects[::-1]) == p


def test_exact_extreme_including_ties():
    assert exact_sign_flip(np.ones(22)) == 2 / 2**22
    assert exact_sign_flip([1, 1] + [0] * 100) == .5
    with pytest.raises(ValueError):
        exact_sign_flip([0, np.nan])


def test_holm_step_down_ties_and_bounds():
    p = {"d": .7, "a": .01, "b": .03, "c": .03}
    assert holm(p) == pytest.approx({"a": .04, "b": .09, "c": .09, "d": .7})
    assert holm({"a": .9, "b": 1.}) == {"a": 1., "b": 1.}
    with pytest.raises(ValueError):
        holm({"a": np.nan})


def test_explicit_patient_draws_and_pooled_ratio():
    d = design()
    old = {"c": [5, 0, 2, 7200, 12], "a": [1, 1, 0, 3600, 1], "b": [0, 0, 1, 900, 0]}
    new = {"a": [1, 0, 0, 3600, 0], "b": [0, 0, 0, 900, 0], "c": [5, 2, 0, 7200, 0]}
    a, b = [eeg_metrics(d.combine(rows))["sensitivity"] for rows in (old, new)]
    r = d.compare(a, b, family_size=8)
    assert r["patient"]["change"]["estimate"] == pytest.approx(-.3)
    assert r["pooled"]["change"]["estimate"] == pytest.approx(1/6)
    assert r["eligible"] == 2 and r["positive"] == r["negative"] == 1
    assert r["bonferroni"]["level"] == .99375
    macro, micro = [], []
    for counts in d.counts[d.draws]:
        cases = np.repeat(d.subjects, counts)
        rows = [s for s in cases if old[s][0]]
        if not rows:
            continue
        macro.append(np.mean([(new[s][1] - old[s][1])/old[s][0] for s in rows]))
        micro.append(sum(new[s][1] - old[s][1] for s in rows) / sum(old[s][0] for s in rows))
    for key, dist in (("patient", macro), ("pooled", micro)):
        info = r[key]["change"]
        assert info["valid"] == len(dist) < 200
        assert info["interval"] == pytest.approx(np.percentile(dist, [2.5, 97.5]))
        rev = d.compare(b, a)[key]["change"]
        assert rev["interval"] == pytest.approx([-x for x in reversed(info["interval"])])


def test_pooled_macro_recomputed_after_duplicating_matrices():
    d = design(2)
    a, b = np.zeros((2, 5, 5), dtype=int)
    a[0, 0] = 100
    b[0, 4] = 1
    b[4, 0] = 1
    b[2, 2] = 1
    totals = d.combine({"a": a, "b": b})
    m = ecg_metrics(totals)
    assert m["macro_nsvf"][0] == pytest.approx((200/202 + 1)/4)
    assert m["macro_supported"][0] == pytest.approx((200/202 + 1)/2)
    assert m["macro_nsvf"][1] == .25
    assert np.isnan(m["F_recall"]).all()
    assert np.all(m["F_f1"] == 0)
    assert np.isnan(m["V_recall"][d.draws]).sum() == np.sum(d.counts[d.draws, 1] == 0)
    assert d.compare(m["F_recall"], m["F_recall"])["patient"]["change"]["interval"] is None
    with pytest.raises(ValueError):
        d.compare(m["F_recall"], m["F_recall"], family_size=8)


def test_conditional_delay_excludes_unpaired_hits_without_hiding_support():
    d = design(2)
    a = {"a": {"event1": 4, "event2": 1}, "b": {"event3": None}}
    b = {"a": {"event1": 7, "event2": None}, "b": {"event3": 99}}
    result = common_delay(d, a, b)
    assert result["common_events"] == result["eligible"] == 1
    assert result["patient"]["change"]["estimate"] == 3
    assert result["pooled"]["change"]["valid"] < 200
    del b["a"]["event2"]
    with pytest.raises(ValueError, match="event"):
        common_delay(d, a, b)


def test_reject_subject_clock_and_reference_errors():
    with pytest.raises(ValueError):
        PatientDesign.create(["a", "a"], 10, np.random.default_rng())
    with pytest.raises(ValueError):
        design().combine({"a": 1, "b": 2})
    with pytest.raises(ValueError):
        eeg_metrics([[1, 2, 0, 4, 0]])
    with pytest.raises(ValueError):
        match_labels(np.array([1, 1]), [(10, 0)])
    y = match_labels(np.array([46, 201, 500]), [(100, 2), (202, -2), (445, 1)])
    assert y.tolist() == [2, -2, -1]


def test_round_robin_no_reuse_of_pair_and_deterministic_order():
    subjects = list("abcdef")
    rounds = list(refits.pair_rounds(subjects, rounds=5))
    assert rounds == list(refits.pair_rounds(subjects[::-1], rounds=5))
    assert all(sorted(s for pair in pairs for s in pair) == subjects for pairs in rounds)
    assert len({frozenset(pair) for pairs in rounds for pair in pairs}) == 15
    with pytest.raises(ValueError):
        list(refits.pair_rounds(subjects[:-1]))


def test_pair_fit_excludes_both_patients_and_guards(monkeypatch):
    rows = [Recording(s, str(i), np.full((3, 2), i), np.array([0, 1, -1]), ())
            for i, s in enumerate("abcdd")]

    def spy(model, x, y, groups):
        assert groups.tolist() == ["a", "a", "b", "b"]
        assert x[:, 0].tolist() == [0, 0, 1, 1]
        assert y.tolist() == [0, 1] * 2
        assert model.early_stopping is False
        return model

    monkeypatch.setattr(refits, "fit_model", spy)
    refits.fit_pair(rows, ("c", "d"), True)
    with pytest.raises(ValueError):
        refits.fit_pair(rows, ("a", "a"), True)


def test_blocks_keep_tail_joint_structure_constant_and_input():
    x = np.column_stack((np.arange(23), np.arange(23) + 10, np.full(23, 8), np.arange(23)))
    saved = x.copy()
    y = refits.shuffle_blocks(x, [0, 1, 2], 5, np.random.default_rng(42))
    np.testing.assert_array_equal(x, saved)
    np.testing.assert_array_equal(y[-3:], x[-3:])
    np.testing.assert_array_equal(y[:, 2:], x[:, 2:])
    np.testing.assert_array_equal(y[:, 1] - y[:, 0], 10)
    np.testing.assert_array_equal(np.diff(y[:20, 0].reshape(-1, 5), axis=1), 1)
    assert sorted(y[:, 0]) == list(range(23)) and not np.array_equal(x, y)
    with pytest.raises(ValueError):
        refits.shuffle_blocks(x, [1, 1], 5, np.random.default_rng(42))


def test_integrated_family_under_null_and_misaligned_inputs():
    ids = list("abcd")
    eeg = {k: {s: [1, 1, 2, 3600, 20] for s in ids}
           for k in ("tree_fixed", "tree_adaptive", "logistic_adaptive")}
    latency = {k: {s: {"event": 1.} for s in ids} for k in eeg}
    cm = np.diag([2, 2, 2, 2, 0])
    ecg = {k: {s: cm.copy() for s in ids} for k in ("original", "lower", "v_cost")}
    a, _ = analyse(eeg, latency, ecg, draws=100)
    primary = [r for m in a.values() for arm in m["contrasts"].values()
               for r in arm.values() if "holm_p" in r]
    assert len(primary) == 8
    reserved = a["ecg"]["contrasts"]["v_cost_minus_lower"]["V_recall"]
    assert reserved["holm_p"] is None and reserved["sign_flip_p"] is None
    assert reserved["bonferroni"]["interval"] == [0., 0.]
    for r in (item for item in primary if item is not reserved):
        assert r["holm_p"] == r["sign_flip_p"] == 1
        assert r["bonferroni"]["interval"] == [0., 0.]
    ecg["original"]["a"][0, 0] += 1
    with pytest.raises(ValueError, match="support"):
        analyse(eeg, latency, ecg, draws=100)
    eeg["tree_fixed"]["a"][3] += 1
    with pytest.raises(ValueError, match="exposure"):
        analyse(eeg, latency, ecg, draws=100)
