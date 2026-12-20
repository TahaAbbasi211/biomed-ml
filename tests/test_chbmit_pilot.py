"""Synthetic tests for the pinned CHB-MIT background pilot."""
import hashlib
import io
import json
from types import SimpleNamespace

import pytest

from biomed.datasets import chbmit_pilot as pilot


@pytest.mark.parametrize("change", ["empty", "partial", "order", "annotation", "subject", "checksum"])
def test_direct_extraction_requires_frozen_plan(change, tmp_path, monkeypatch):
    plan = {"protocol": "fixture", "records": [
        {"subject": "chb01", "intervals_s": [(2, 6)], "sha256": "abc"},
        {"subject": "chb02", "intervals_s": [], "sha256": "def"},
    ]}
    encoded = json.dumps(plan, indent=2) + "\n"
    monkeypatch.setattr(pilot, "PLAN_SHA256", hashlib.sha256(encoded.encode()).hexdigest())
    calls = []
    monkeypatch.setattr(pilot, "_extract_records", lambda p, *_: calls.append(p))
    out = tmp_path / "output"
    pilot.extract_pilot(plan, tmp_path, tmp_path, out)
    assert calls == [json.loads(encoded)]
    rows = plan["records"]
    if change == "empty":
        rows.clear()
    elif change == "partial":
        rows.pop()
    elif change == "order":
        rows.reverse()
    elif change == "annotation":
        rows[0]["intervals_s"] = [(3, 7)]
    elif change == "subject":
        rows[0]["subject"] = "chb03"
    else:
        rows[0]["sha256"] = "altered"
    with pytest.raises(ValueError, match="frozen"):
        pilot.extract_pilot(plan, tmp_path, tmp_path, out)
    assert len(calls) == 1
    assert not out.exists()


def test_pilot_uses_release_order_and_rejects_disputed_records(monkeypatch, tmp_path):
    names = [f"chb01/chb01_{n}.edf" for n in ("09", "03", "08", "02", "01")]
    hashes = dict.fromkeys(names + ["chb01/chb01-summary.txt"], "abc")
    positive = {names[0], names[1]}
    sidecars = {names[1]}
    summary = "".join(
        f"File Name: {record.split('/')[1]}\nNumber of Seizures in File: "
        + ("1\nSeizure Start Time: 0 seconds\nSeizure End Time: 5 seconds\n"
           if record in sidecars else "0\n")
        for record in names if record != names[2]
    )
    monkeypatch.setattr(pilot, "DEFAULT_COHORT_FILES", {"chb01": ["chb01_03.edf"]})
    monkeypatch.setattr(pilot, "_release", lambda *_: (hashes, names, positive, sidecars))
    monkeypatch.setattr(pilot, "_metadata", lambda *_: summary)
    plan = pilot.pilot_plan(tmp_path, tmp_path)
    assert [r["record"] for r in plan["records"]] == [names[1], names[3]]
    assert plan["records"][1]["intervals_s"] == []
    positive.update(names[3:])
    with pytest.raises(ValueError, match="Incomplete pilot"):
        pilot.pilot_plan(tmp_path, tmp_path)


@pytest.fixture
def background(monkeypatch):
    row = {
        "record": "chb01/chb01_01.edf", "annotation": "zero_declared",
        "intervals_s": [], "sha256": hashlib.sha256(b"payload").hexdigest(),
    }
    monkeypatch.setattr(pilot.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**10))

    def download(url, timeout):
        assert url == pilot.BASE_URL + row["record"]
        response = io.BytesIO(b"payload")
        response.headers = {}
        return response

    monkeypatch.setattr(pilot.urllib.request, "urlopen", download)
    return row


def test_download_reuse_and_no_overwrite(background, monkeypatch, tmp_path):
    assert pilot.acquire_background(background, tmp_path) == "downloaded"
    monkeypatch.setattr(pilot.urllib.request, "urlopen", lambda *_: pytest.fail("unexpected fetch"))
    assert pilot.acquire_background(background, tmp_path) == "reused"
    target = tmp_path / background["record"]
    target.write_bytes(b"existing")
    with pytest.raises(ValueError, match="Existing file"):
        pilot.acquire_background(background, tmp_path)
    assert target.read_bytes() == b"existing"


@pytest.mark.parametrize("reason", ["checksum", "size", "space", "unknown", "path"])
def test_failed_download_leaves_no_edf(reason, background, monkeypatch, tmp_path):
    if reason == "checksum":
        background["sha256"] = "0" * 64
    elif reason == "size":
        monkeypatch.setattr(pilot, "MAX_EDF_BYTES", 5)
    elif reason == "space":
        monkeypatch.setattr(pilot, "RESERVE_BYTES", 10**11)
    elif reason == "unknown":
        background["annotation"] = "unknown"
    else:
        background["record"] = "../unsafe.edf"
    with pytest.raises((OSError, ValueError)):
        pilot.acquire_background(background, tmp_path)
    assert not list(tmp_path.rglob("*.edf"))
