"""Independent arithmetic and publishing checks for the aggregate evidence."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def report(stem):
    return json.loads((DOCS / f"{stem}_summary.json").read_bytes())


def test_documentation_is_current(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts/build_research_docs.py"), "--check"],
                   cwd=tmp_path, check=True)


@pytest.mark.parametrize("damage", ["source", "duplicate", "stale_score", "changed_image"])
def test_docs_fail_closed_on_drift(tmp_path, damage):
    """A rebuild must never reattribute changed input to the frozen commit."""
    index = json.loads((DOCS / "results_index.json").read_bytes())
    docs = tmp_path / "docs"
    docs.mkdir()
    script = Path("scripts/build_research_docs.py")
    (tmp_path / "scripts").mkdir()
    shutil.copyfile(ROOT / script, tmp_path / script)
    home = tmp_path / "README.md"
    shutil.copyfile(ROOT / home.name, home)
    for path in [DOCS / "RESULTS.md", *DOCS.glob("model_card_*.md"), DOCS / "results_index.json",
                 *(DOCS / r["file"] for r in index["reports"].values()),
                 *(DOCS / name for name in index["figures"])]:
        shutil.copyfile(path, docs / path.name)

    flags = ["--check"]
    if damage == "source":
        path = docs / "external_validation_summary.json"
        data = json.loads(path.read_bytes())
        data["eeg"]["results"]["pooled"]["detected"] += 1
        path.write_text(json.dumps(data), encoding="utf-8")
        flags = []
        expected = "Source reports differ"
    elif damage == "duplicate":
        home.write_bytes(home.read_bytes() * 2)
        expected = "Unexpected result blocks"
    elif damage == "stale_score":
        home.write_bytes(home.read_bytes().replace(b"0.5459", b"0.9459"))
        expected = "Stale results in README.md"
    else:
        (docs / "incart_recall.png").write_bytes(b"corrupt")
        expected = "Stale results in results_index.json"
    before = {p: p.read_bytes() for p in (home, *docs.iterdir())}
    result = subprocess.run([sys.executable, str(script), *flags], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode != 0 and expected in result.stderr
    assert all(p.read_bytes() == value for p, value in before.items())


def test_local_links_and_heading_targets():
    # Resolve exact spelling even on case-insensitive development filesystems.
    pages = [ROOT / "README.md", DOCS / "RESULTS.md", *DOCS.glob("model_card_*.md"),
             *(DOCS / name for name in ("LIMITATIONS.md", "CHBMIT.md", "EEG.md",
                                        "ECG.md", "ECG_STRICT.md"))]
    for page in pages:
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://")):
                continue
            path, _, anchor = link.partition("#")
            target = page
            if path:
                target = page.parent
                for part in Path(path).parts:
                    if part == "..":
                        target = target.parent
                        continue
                    assert part in {child.name for child in target.iterdir()}, (page.name, link)
                    target /= part
                assert target.resolve().is_relative_to(ROOT)
            if anchor:
                headings = re.findall(r"^#+ (.*)$", target.read_text(encoding="utf-8"), re.M)
                assert anchor in {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                                  for h in headings}, (page.name, link)


def test_scored_exposure_and_event_accounting():
    offline = report("chbmit_events")
    c = offline["coverage"]
    seconds = c["file_s"] - c["unscored_tail_s"]
    assert c["windows"] * c["window_samples"] / c["fs"] == seconds == 105384
    causal = report("causal_replay")["eeg"]
    assert offline["budget_infeasible_folds"] == offline["outer_folds"] == 10
    assert causal["budget_infeasible_folds"] == 9 and causal["outer_folds"] == 10
    tree = report("generalization")["eeg"]["arms"]["tree"]
    adaptive = report("generalization_review")["eeg"]["tree"]["adaptive"]
    siena = report("external_validation")["eeg"]["results"]
    for row in [offline["fixed"], offline["nested"], causal["fixed"], causal["nested"],
                tree["fixed"], adaptive, siena]:
        p = row["pooled"]
        assert p["hours"] == pytest.approx(4.16 if row is siena else seconds / 3600)
        assert p["events"] == p["detected"] + p["missed"]
        assert p["alarms"] == p["detected"] + p["duplicates"] + p["false"]
        assert p["sensitivity"] == pytest.approx(p["detected"] / p["events"])
        assert p["false_per_h"] == pytest.approx(p["false"] / p["hours"])
        assert p["time_in_warning"] == pytest.approx(p["warning_s"] / (3600 * p["hours"]))
        assert (p["median_latency_s"] is None) == (p["detected"] == 0)
    assert (adaptive["pooled"]["detected"], siena["pooled"]["detected"]) == (20, 0)


def test_incart_includes_misses_and_extras():
    results = report("external_validation")["ecg"]["results"]
    cm = results["matrix"]
    detector = results["detector"]
    assert sum(cm[4]) == detector["extras"]
    assert sum(map(sum, cm[:4])) + sum(results["unsupported"].values()) == detector["references"]
    scores = []
    for i, label in enumerate("NSVF"):
        tp, actual, predicted = cm[i][i], sum(cm[i]), sum(row[i] for row in cm)
        stats = results["per_class"][label]
        recall = results["metrics"][label + "_recall"]
        assert actual == stats["support"]
        assert tp / predicted == pytest.approx(stats["precision"])
        assert tp / actual == pytest.approx(recall["pooled"]["estimate"])
        scores.append(2 * tp / (actual + predicted))
        assert scores[-1] == pytest.approx(stats["f1"])
    assert sum(scores) / 4 == pytest.approx(results["metrics"]["macro_nsvf"]["pooled"]["estimate"])
    assert results["metrics"]["S_recall"]["patient"]["estimate"] == pytest.approx(.2679, abs=.00005)


def test_strict_identity_and_population():
    protocols = report("ecg_strict")["models"]["hist_gb"]["protocols"]
    strict = protocols["strict_patient_disjoint"]["split_audit"]
    conventional = protocols["conventional_de_chazal"]["split_audit"]
    assert conventional["train"] == strict["train"]
    assert set(conventional["test"]["record_ids"]) - set(strict["test"]["record_ids"]) == {"202"}
    assert conventional["subject_overlap"] == ["mitbih_201_202"]
    assert not set(strict["train"]["subject_ids"]) & set(strict["test"]["subject_ids"])
    assert strict["test"]["n_subjects"] == 21
    for part in (strict["train"], strict["test"], conventional["test"]):
        assert sum(part["class_counts"].values()) == part["n_samples"]


def test_window_counts_and_grouping_units():
    tasks = report("eeg_interictal")["tasks"]
    for data in tasks.values():
        assert data["n_recordings"] == 100 * len(data["sets"])
        assert data["n_samples"] == data["n_recordings"] * (4097 // 178)
    sampled = report("chbmit")
    subjects = list(sampled["cohort"].values())
    assert len(subjects) == sampled["n_patients"] == 10
    assert sum(s["n_pos"] for s in subjects) == 367
    assert sum(s["n_neg"] for s in subjects) == 3670
    assert sum(s["n_total"] for s in subjects) == sampled["n_samples"] == 4037


def test_heart_draws_and_fold_selection():
    archive = report("nested_bootstrap")
    nested = archive["heart"]["models"]["logreg_nested"]
    assert nested["selected_params"] == [{"C": 0.05}] * 5
    interval = nested["bootstrap_ci"]["metrics"]["roc_auc"]
    assert interval["n_valid"] == archive["n_boot"] == 2000
    assert interval["ci_low"] < interval["estimate"] < interval["ci_high"]
    assert interval["estimate"] != nested["cv_summary"]["roc_auc"]


def test_calibration_preserves_probability_metrics_under_decision_weights():
    methods = report("ecg_calibration_nested")["models"]["hist_gb"]["methods"]
    for rule in ("sigmoid_f1", "sigmoid_f0_historical"):
        for metric in ("brier", "ece", "log_loss"):
            assert methods[rule]["pooled"][metric] == methods["sigmoid"]["pooled"][metric]
    suppressed = methods["sigmoid_f0_historical"]["pooled"]["confusion_matrix"]
    assert sum(row[3] for row in suppressed) == 0
    assert sum(map(sum, suppressed)) == 50969


@pytest.mark.parametrize("model", ["hist_gb", "hist_gb_75", "rf", "logreg"])
def test_strict_raw_scores_from_counts(model):
    study = report("ecg_calibration_nested")
    assert study["models"]["hist_gb"]["config"]["params"]["max_iter"] == 25
    assert study["separate_iteration_study"]["selected_max_iter"] == 75
    holdout = report("ecg_holdout")
    if model.startswith("hist_gb"):
        assert holdout["lock"]["models"][model]["n_iter"] == (25 if model == "hist_gb" else 75)
    data = holdout["protocols"]["strict_patient_disjoint"]["metrics"][model + "/raw"]
    cm = data["confusion_matrix"]
    assert [sum(row) for row in cm] == [42159, 1781, 3200, 387]
    f1 = [2 * cm[i][i] / (sum(cm[i]) + sum(row[i] for row in cm)) for i in range(4)]
    assert sum(f1[:3]) / 3 == pytest.approx(data["macro_f1_nsv"])
    assert sum(f1) / 4 == pytest.approx(data["macro_f1_nsvf"])
