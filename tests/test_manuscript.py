"""Audit the article against frozen aggregates without loading patient data."""
import csv
import json
import re
import subprocess
import sys
from itertools import product

import pytest

from scripts import build_manuscript as paper


@pytest.fixture(scope="module")
def reports():
    return paper.load_reports(paper.DOCS)


def test_primary_tables_and_markers(reports):
    data = paper.tables(reports)
    saved = paper.ARTICLE.read_text(encoding="utf-8")
    assert paper.synchronize(saved, data) == saved
    assert len(data) == 4
    with pytest.raises(ValueError, match="boundaries"):
        paper.synchronize(saved.replace("<!-- table:matrix -->", ""), data)


def test_changed_source_is_rejected(tmp_path):
    for name in paper.INPUTS:
        (tmp_path / name).write_bytes((paper.DOCS / name).read_bytes())
    path = tmp_path / "external_validation_summary.json"
    changed = json.loads(path.read_bytes())
    changed["eeg"]["results"]["pooled"]["detected"] += 1
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="inventory"):
        paper.load_reports(tmp_path)


def test_csv_export_is_exclusive_and_matches_tables(tmp_path, reports):
    folder = tmp_path / "tables"
    cmd = [sys.executable, paper.__file__, "--csv", str(folder)]
    subprocess.run(cmd, check=True, cwd=tmp_path)
    for name, rows in paper.tables(reports).items():
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            assert list(csv.reader(stream)) == [list(map(str, row)) for row in rows]
    assert subprocess.run(cmd, cwd=tmp_path, capture_output=True).returncode != 0


def test_siena_exposure_and_score_masks(reports):
    eeg = reports["external_validation"]["eeg"]["results"]
    pool = eeg["pooled"]
    assert pool["hours"] * 3600 == pytest.approx(15041 - eeg["end_trim_s"] - eeg["tail_s"])
    assert pool["events"] == pool["missed"] == 4
    assert pool["false"] == 4 and pool["detected"] == 0
    assert pool["median_latency_s"] is None
    assert eeg["patient_bootstrap"]["pooled"]["sensitivity"]["percentile_95"] == [0, 0]
    scores = reports["external_review"]["eeg"]["siena"]["scores"]
    for field, n in (("decision", 63), ("contained", 61), ("expanded", 103)):
        assert scores[field]["n"] == n
        assert scores[field]["above_gate"] == 0
        assert scores[field]["maximum"] < .5
    assert scores["nearby"]["above_gate"] == 1


def test_source_exclusions_and_alarm_accounting(reports):
    source = reports["external_validation"]
    chb = reports["generalization_review"]["eeg"]["tree"]["adaptive"]["pooled"]
    assert chb["detected"] + chb["false"] + chb["duplicates"] == chb["alarms"] == 111
    for modality, total in (("eeg", 26346), ("ecg", 51045)):
        fit = source[modality]["source"]
        assert sum(fit["classes"]) == fit["fitted_rows"]
        assert fit["fitted_rows"] + fit["excluded_rows"] == total
        assert fit["parameters"]["early_stopping"] is False
        assert fit["iterations"] == (40 if modality == "eeg" else 50)


def test_incart_counts_cover_detection_and_classification(reports):
    result = reports["external_validation"]["ecg"]["results"]
    counts, detector = result["matrix"], result["detector"]
    matched = sum(sum(row[:4]) for row in counts[:4])
    assert matched == result["matched_calibration"]["rows"] == 76799
    assert sum(counts[4]) == detector["candidates"] - detector["matched"] == 1758
    assert sum(map(sum, counts[:4])) == detector["references"] - sum(result["unsupported"].values())
    assert detector["matched"] - matched == 11
    assert paper.ecg_scores(counts) == pytest.approx((.5459049073, .6270527226))
    with pytest.raises(ValueError):
        paper.ecg_scores([row[:4] for row in counts[:4]])


@pytest.mark.parametrize("index,label,wrong,misses", [(1, "S", 307, 7), (3, "F", 98, 8)])
def test_review_diagnostic_matches_primary_matrix(reports, index, label, wrong, misses):
    row = reports["external_validation"]["ecg"]["results"]["matrix"][index]
    detail = reports["external_review"]["ecg"][label]
    assert row == detail["true_row"]
    assert sum(row[:4]) - row[index] == wrong
    assert row[-1] == misses == detail["missed"]
    assert detail["matched"] == sum(row[:4])


def test_small_cohort_uncertainty(reports):
    results = reports["external_validation"]["eeg"]["results"]
    exact = results["exact_duration_only"]
    assert (exact["records"], exact["events"], exact["alarms"]) == (1, 1, 0)
    assert results["pooled"]["warning_s"] == 16
    assert results["pooled"]["false_per_h"] == pytest.approx(4 * 3600 / 14976)
    # One person accounts for all onsets. Ordered samples have equal probability.
    assert sum(0 not in sample for sample in product(range(4), repeat=4)) == 81
    assert 100 * (1 - .025**.25) == pytest.approx(60.24, abs=.005)


def test_incart_class_denominators_and_sensitivity(reports):
    ecg = reports["external_validation"]["ecg"]["results"]
    diagnostic = reports["external_review"]["ecg"]
    matrix = ecg["matrix"]
    for i, label in enumerate("NSVF"):
        actual = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        hit = matrix[i][i]
        row = ecg["per_class"][label]
        assert (actual, predicted) == (row["support"], row["predicted"])
        assert row["precision"] == pytest.approx(hit / predicted)
        assert row["recall"] == pytest.approx(hit / actual)
        assert row["f1"] == pytest.approx(2 * hit / (predicted + actual))
    for label, count, zero in [("S", 18, 8), ("F", 10, 6)]:
        assert ecg["metrics"][label + "_recall"]["eligible"] == diagnostic[label]["eligible"] == count
        assert diagnostic[label]["zero_hits"] == zero
    assert diagnostic["native_clock_changed_pairs"] == 4
    assert all(matrix[i] == diagnostic["native_clock_matrix"][i] for i in [1, 3])
    assert ecg["metrics"]["macro_supported"]["patient"]["estimate"] == pytest.approx(.62771, abs=5e-6)
    assert ecg["metrics"]["macro_supported"]["pooled"] == ecg["metrics"]["macro_nsvf"]["pooled"]
    calls = diagnostic["secondary_matched_confidence"]["incart"]["F"]
    assert calls["calls"] == ecg["per_class"]["F"]["predicted"] - matrix[4][3]
    assert (calls["incorrect_ge_99"], calls["calls_ge_99"]) == (640, 680)


def test_exploratory_holm_family(reports):
    stats = reports["patient_statistics"]
    slots = [row for kind in ("eeg", "ecg") for pair in stats[kind]["contrasts"].values()
             for row in pair.values() if "holm_p" in row]
    tested = sorted((r["sign_flip_p"], r["holm_p"]) for r in slots if r["holm_p"] is not None)
    assert len(slots) == stats["family_size"] == 8
    assert len(tested) == stats["tested_endpoints"] == 7
    assert stats["reserved_holm_input"] == 1
    running = 0
    for rank, (p, adjusted) in enumerate(tested):
        running = min(1, max(running, (len(slots) - rank) * p))
        assert adjusted == pytest.approx(running)
    assert tested[0][1] == pytest.approx(.09375)


def test_article_contains_references_and_public_links():
    article = paper.ARTICLE.read_text(encoding="utf-8")
    body, refs = article.split("### References")
    numbers = re.findall(r"^(\d+)\. .*?\]\(https://", refs, flags=re.M)
    assert list(map(int, numbers)) == list(range(1, 14))
    cited = set()
    for group in re.findall(r"\[([\d, -]+)\]", body):
        for token in group.split(","):
            bounds = list(map(int, token.split("-")))
            cited.update(range(bounds[0], bounds[-1] + 1))
    assert cited == set(map(int, numbers))
    for href in re.findall(r"\]\(([^)]+)\)", article):
        if href.startswith("https://"):
            continue
        path = (paper.PAPER / href).resolve()
        assert path.is_relative_to(paper.DOCS) and path.is_file()
        assert path.name not in {"baseline_summary.json", "RESEARCH_AUDIT.md"}
