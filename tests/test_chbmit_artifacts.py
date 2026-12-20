"""Controls for the descriptive artifact review. No patient data or network required."""
import hashlib
import json

import numpy as np
import pytest

from biomed.datasets import chbmit_artifacts as review


def test_spectrum_separates_tones_and_preserves_input():
    t = np.arange(1024) / 256
    x = np.stack([100 * np.sin(2 * np.pi * 60 * t)] * 3)
    saved = x.copy()
    stats, freq, power = review.spectral_profile(x, -800, 800)
    assert stats["peak_hz"] == freq[power.argmax()] == 60
    assert stats["median_59_61_fraction"] == pytest.approx(1)
    assert stats["median_40_100_fraction"] == pytest.approx(1)
    np.testing.assert_array_equal(x, saved)
    other, _, _ = review.spectral_profile(np.sin(2 * np.pi * 10 * t)[None], -800, 800)
    assert other["peak_hz"] == 10 and other["median_40_100_fraction"] < 1e-10


def test_spectrum_does_not_invent_peak_or_jumps_for_discontinuous_flat_rows():
    x = np.array([[-800.0] * 1024, [900.0] * 1024])
    stats, _, _ = review.spectral_profile(x, -800, 800)
    assert stats["zero_band_power"] == 2
    assert stats["peak_hz"] is None and stats["median_40_100_fraction"] is None
    assert stats["rail_sample_fraction"] == stats["constant_pair_fraction"] == 1
    assert stats["step_pair_fraction"] == 0
    json.dumps(stats, allow_nan=False)


@pytest.mark.parametrize("x", [np.zeros((0, 1024)), np.ones((1, 1000)), np.full((1, 1024), np.nan)])
def test_bad_windows_rejected(x):
    with pytest.raises(ValueError, match="complete"):
        review.spectral_profile(x, -800, 800)


def test_reference_never_overlaps_target_or_includes_guard_or_ictal():
    target, reference = review.comparison_masks(np.array([0, 1, 0, 1, -1, 0]), 0, 8)
    assert target.tolist() == [True, True, False, False, False, False]
    assert np.flatnonzero(reference).tolist() == [2, 5]
    with pytest.raises(ValueError, match="align"):
        review.comparison_masks(np.zeros(4), 1, 5)
    with pytest.raises(ValueError, match="comparator"):
        review.comparison_masks(np.zeros(4), 0, 16)


def test_impact_counts_partial_guard_overlap_and_does_not_bridge_unobserved_tail():
    events = [[0, 64], [1024, 2048], [2048, 3200]]
    _, _, overlap = review.window_grid(3200, events)
    result = review.exclusion_impact(
        np.array([True, False, True]), np.array([-1, 1, 1]), overlap, events
    )
    assert result == {
        "windows": 2, "ictal_rows": 1, "background_rows": 0, "guard_rows": 1,
        "ictal_samples": 1088, "events_touched": 2, "events_fully_covered_by_flags": 1,
    }


@pytest.mark.parametrize("alter", ["digest", "identity", "time", "overlap", "unknown_bit"])
def test_quality_binding_blocks_changed_inputs(tmp_path, alter):
    path = tmp_path / "a.edf.quality.npz"
    row = dict(record="case/a.edf", subject="case", file_samples=1024, case_offset_samples=100, events=[])
    args = dict(record=row["record"], subject="case", start_sample=[0], end_sample=[1024],
                ictal_samples=[0], case_start_sample=[100], flags=np.zeros((1, 18), dtype="u1"),
                labels=[0])
    np.savez(path, **args)
    row["quality_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert review.checked_flags(tmp_path, row)[0].shape == (1, 18)
    if alter == "identity":
        args["subject"] = "other"
    elif alter == "time":
        args["case_start_sample"] = [101]
    elif alter == "overlap":
        args["ictal_samples"] = [1]
    elif alter == "unknown_bit":
        args["flags"][0, 0] = 32
    np.savez(path, **args)
    row["quality_sha256"] = "invalid" if alter == "digest" else hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="digest|alignment"):
        review.checked_flags(tmp_path, row)


def test_index_rejects_bad_digest_before_parsing(tmp_path):
    (tmp_path / "quality.json").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="digest"):
        review.load_index(tmp_path, "wrong", {})


def test_digital_limit_counts_are_distinct_and_include_tails(tmp_path):
    header = bytearray(b" " * 512)
    header[184:192] = b"512     "
    header[236:244] = b"5       "
    header[376:384] = b"-2048   "
    header[384:392] = b"2047    "
    header[472:480] = b"256     "
    signal = np.zeros(5 * 256, dtype="<i2")
    signal[:4] = [-2048, 2047, -2049, 2048]
    signal[-1] = -2050
    path = tmp_path / "synthetic.edf"
    path.write_bytes(header + signal.tobytes())
    info = {"channels": 1, "indices": [0]}
    assert review.digital_audit(path, info, np.array([[2]])) == {
        "at_limit": 2, "outside": 3, "channel_samples": 1280,
    }
    with pytest.raises(ValueError, match="disagree"):
        review.digital_audit(path, info, np.array([[0]]))
