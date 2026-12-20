import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from biomed import pipeline
from biomed.data import SignalBatch
from biomed.datasets import CHBMITDataset
from biomed.datasets import chbmit_manifest as inventory
from biomed.datasets import chbmit_quality as quality
from biomed.datasets.chbmit_pilot import _extract_records, recording_features
from biomed.datasets.chbmit import COMMON_18_CHANNELS, iter_chbmit_blocks, parse_summary, read_edf
from biomed.features import MultiChannelEEGFeatures

ROOT = Path(__file__).resolve().parents[1]


def write_synthetic_edf(path, signals, fs=256.0, channel_names=COMMON_18_CHANNELS,
                        phys_min=-500.0, phys_max=500.0, n_records_header=None):
    """Write a minimal valid 16-bit standard EDF file for testing."""
    sig = np.asarray(signals, dtype=float)
    n_sig, total_samples = sig.shape
    assert len(channel_names) == n_sig
    rec_dur = 1.0
    ns_rec = int(round(fs * rec_dur))
    n_rec = total_samples // ns_rec
    assert n_rec > 0

    header_bytes = 256 + n_sig * 256
    hdr_rec = n_rec if n_records_header is None else int(n_records_header)
    fixed = (
        f"{'0':<8}"
        f"{'SYNTH_PATIENT':<80}"
        f"{'SYNTH_REC':<80}"
        f"{'01.01.00':<8}"
        f"{'00.00.00':<8}"
        f"{header_bytes:<8}"
        f"{'':<44}"
        f"{hdr_rec:<8}"
        f"{rec_dur:<8g}"
        f"{n_sig:<4}"
    ).encode("ascii")
    assert len(fixed) == 256

    def _pack(vals, width):
        return "".join(f"{str(v)[:width]:<{width}}" for v in vals).encode("ascii")

    per_sig = b"".join([
        _pack(channel_names, 16),
        _pack([""] * n_sig, 80),
        _pack(["uV"] * n_sig, 8),
        _pack([f"{phys_min:.6g}"] * n_sig, 8),
        _pack([f"{phys_max:.6g}"] * n_sig, 8),
        _pack([-32768] * n_sig, 8),
        _pack([32767] * n_sig, 8),
        _pack([""] * n_sig, 80),
        _pack([ns_rec] * n_sig, 8),
        _pack([""] * n_sig, 32),
    ])
    assert len(per_sig) == n_sig * 256

    dig_scale = (32767.0 - (-32768.0)) / (phys_max - phys_min)
    dig = np.round((sig[:, : n_rec * ns_rec] - phys_min) * dig_scale - 32768.0)
    dig = np.clip(dig, -32768, 32767).astype("<i2")
    payload = dig.reshape(n_sig, n_rec, ns_rec).transpose(1, 0, 2).reshape(-1)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(fixed)
        f.write(per_sig)
        f.write(payload.tobytes())
    return path


def test_streaming_edf_reorders_and_scales_bounded_blocks(tmp_path):
    channels = COMMON_18_CHANNELS[::-1]
    x = np.random.default_rng(42).normal(size=(18, 256 * 5))
    path = write_synthetic_edf(tmp_path / "source.edf", x, channel_names=channels)
    blocks = list(iter_chbmit_blocks(path, 2))
    assert [b.shape[1] for b in blocks] == [512, 512, 256]
    expected, _, _ = read_edf(path, COMMON_18_CHANNELS)
    np.testing.assert_array_equal(np.concatenate(blocks, axis=1), expected)
    with pytest.raises(ValueError):
        list(iter_chbmit_blocks(path, 0))
    wrong = write_synthetic_edf(tmp_path / "wrong.edf", x, fs=128)
    with pytest.raises(ValueError, match="256 Hz"):
        list(iter_chbmit_blocks(wrong))


@pytest.mark.parametrize("offset,value", [
    (192, b"EDF+D"), (256 + 96 * 18, b"mV      "), (236, b"1       "),
    (256 + 128 * 18, b"-32768  "),
])
def test_streaming_edf_rejects_discontinuity_wrong_units_or_bad_range(tmp_path, offset, value):
    path = write_synthetic_edf(tmp_path / "source.edf", np.zeros((18, 512)))
    with path.open("r+b") as f:
        f.seek(offset)
        f.write(value)
    with pytest.raises(ValueError):
        list(iter_chbmit_blocks(path))


def test_read_edf_roundtrip_scaling_and_channel_normalization(tmp_path):
    rng = np.random.default_rng(42)
    fs = 128.0
    n_samples = int(fs * 6)
    ch_names = ["FP1-F7", "T8-P8", "FZ-CZ", "T8-P8", "CZ-PZ"]
    t = np.arange(n_samples) / fs
    sigs = np.vstack([
        120.0 * np.sin(2.0 * np.pi * 6.0 * t),
        55.0 * np.cos(2.0 * np.pi * 10.0 * t),
        rng.normal(0.0, 25.0, size=n_samples),
        np.full(n_samples, -300.0),  # duplicate T8-P8 should be ignored (first kept)
        80.0 * np.sin(2.0 * np.pi * 3.0 * t),
    ])

    edf_p = write_synthetic_edf(
        tmp_path / "rec.edf", sigs, fs=fs, channel_names=ch_names, n_records_header=-1
    )
    loaded, got_fs, matched = read_edf(edf_p, channels=["T8-P8", "FZ-CZ", "FP1-F7"])
    assert got_fs == fs
    assert matched == ["T8-P8", "FZ-CZ", "FP1-F7"]
    assert loaded.shape == (3, n_samples)
    assert loaded.dtype == np.float32
    assert np.allclose(loaded[0], sigs[1], atol=0.05)  # picked first T8-P8, not -300
    assert np.allclose(loaded[1], sigs[2], atol=0.05)
    assert np.allclose(loaded[2], sigs[0], atol=0.05)

    # Numeric suffix normalization (e.g. T8-P8-0 -> T8-P8)
    edf_suf = write_synthetic_edf(
        tmp_path / "rec_suf.edf", sigs[:2], fs=fs, channel_names=["FP1-F7", "T8-P8-0"]
    )
    loaded_suf, _, matched_suf = read_edf(edf_suf, channels=["T8-P8"])
    assert matched_suf == ["T8-P8"]
    assert np.allclose(loaded_suf[0], sigs[1], atol=0.05)

    with pytest.raises(ValueError, match="Missing requested EDF channel"):
        read_edf(edf_p, channels=["NONEXISTENT-CH"])


def test_parse_summary_and_chbmit_dataset_patient_groups_and_cache(tmp_path):
    summary_text = """Data Sampling Rate: 256 Hz
File Name: chb01_01.edf
Number of Seizures in File: 0

File Name: chb01_02.edf
File Start Time: 00:00:00
File End Time: 00:02:00
Number of Seizures in File: 2
Seizure 1 Start Time: 40 seconds
Seizure 1 End Time: 56 seconds
Seizure 2 Start Time: 88 seconds
Seizure 2 End Time: 100 seconds
"""
    sum1 = tmp_path / "chb01" / "chb01-summary.txt"
    sum1.parent.mkdir(parents=True, exist_ok=True)
    sum1.write_text(summary_text, encoding="utf-8")
    parsed = parse_summary(sum1)
    assert parsed["chb01_01.edf"] == []
    assert parsed["chb01_02.edf"] == [(40, 56), (88, 100)]

    sum2 = tmp_path / "chb02" / "chb02-summary.txt"
    sum2.parent.mkdir(parents=True, exist_ok=True)
    sum2.write_text(
        "File Name: chb02_01.edf\nNumber of Seizures in File: 1\n"
        "Seizure Start Time: 44 seconds\nSeizure End Time: 64 seconds\n",
        encoding="utf-8",
    )

    rng = np.random.default_rng(11)
    fs = 256.0
    dur = 120
    t = np.arange(int(fs * dur)) / fs
    n_ch = 4
    chs = ("FP1-F7", "F7-T7", "FZ-CZ", "CZ-PZ")

    for pid, fname, (s, e) in [
        ("chb01", "chb01_02.edf", (40, 56)),
        ("chb02", "chb02_01.edf", (44, 64)),
    ]:
        sig = rng.normal(0.0, 15.0, size=(n_ch, int(fs * dur)))
        m_ict = (t >= s) & (t < e)
        sig[:, m_ict] += 140.0 * np.sin(2.0 * np.pi * 6.0 * t[m_ict])
        write_synthetic_edf(tmp_path / pid / fname, sig, fs=fs, channel_names=chs)

    ds_sub = CHBMITDataset(
        root=tmp_path, channels=chs, max_neg_per_pos=1, guard_sec=10.0, use_cache=True
    )
    batch_sub, y_sub, g_sub = ds_sub.load()
    assert isinstance(batch_sub, SignalBatch)
    assert batch_sub.shape[1:] == (4, 512)
    assert set(g_sub.tolist()) == {"chb01", "chb02"}
    assert set(y_sub.tolist()) == {0, 1}
    assert len(list(tmp_path.glob("chbmit_cache_*.npz"))) == 1

    # Cache hit returns identical arrays without creating duplicate cache
    batch_cached, y_cached, g_cached = ds_sub.load()
    assert np.array_equal(batch_sub.signals, batch_cached.signals)
    assert np.array_equal(y_sub, y_cached)
    assert np.array_equal(g_sub, g_cached)
    assert len(list(tmp_path.glob("chbmit_cache_*.npz"))) == 1

    # Without negative subsampling (None), we retain more negative background windows
    ds_all = CHBMITDataset(
        root=tmp_path, channels=chs, max_neg_per_pos=None, guard_sec=10.0, use_cache=False
    )
    _, y_all, _ = ds_all.load()
    assert (y_all == 0).sum() > (y_sub == 0).sum()


def test_multichannel_eeg_features_shape_names_invariance_and_edge_cases():
    fe = MultiChannelEEGFeatures(fs=128.0, nperseg=128)
    assert len(fe.feature_names) == 52
    assert len(set(fe.feature_names)) == 52

    rng = np.random.default_rng(7)
    X_3d = rng.normal(size=(10, 18, 512))
    out_3d = fe.transform(X_3d)
    assert out_3d.shape == (10, 52)
    assert np.isfinite(out_3d).all()

    out_batch = fe.transform(SignalBatch(X_3d))
    assert np.allclose(out_batch, out_3d)

    out_2d = fe.transform(rng.normal(size=(6, 256)))
    assert out_2d.shape == (6, 52)
    assert np.isfinite(out_2d).all()

    # Edge cases: zero, constant, short signals (< nperseg), and empty batch
    edge = np.zeros((3, 6, 32))
    edge[1] = 12.5
    edge[2] = rng.normal(size=(6, 32))
    out_edge = fe.transform(edge)
    assert out_edge.shape == (3, 52)
    assert np.isfinite(out_edge).all()
    assert np.allclose(out_edge[0], 0.0)
    assert fe.transform(np.empty((0, 18, 512))).shape == (0, 52)

    # Neurophysiological directionality: focal spike -> spatial_rms_ratio; shared wave -> corr
    uniform = rng.normal(0.0, 1.0, size=(1, 18, 512))
    focal = uniform.copy()
    focal[0, 0] *= 10.0
    t = np.arange(512) / 128.0
    sync = np.tile(20.0 * np.sin(2.0 * np.pi * 6.0 * t), (1, 18, 1)) + rng.normal(0.0, 0.2, (1, 18, 512))

    feats_dir = fe.transform(np.vstack([uniform, focal, sync]))
    idx_rms_ratio = fe.feature_names.index("spatial_rms_ratio")
    idx_corr = fe.feature_names.index("mean_abs_corr")
    assert feats_dir[1, idx_rms_ratio] > 3.0 * feats_dir[0, idx_rms_ratio]
    assert feats_dir[2, idx_corr] > 0.9
    assert feats_dir[0, idx_corr] < 0.2

    with pytest.raises(ValueError, match="Segment length"):
        fe.transform(np.zeros((2, 4, 3)))
    with pytest.raises(ValueError, match="fs"):
        MultiChannelEEGFeatures(fs=-1)
    with pytest.raises(ValueError, match="nperseg"):
        MultiChannelEEGFeatures(nperseg=2)


def test_chbmit_pipeline_and_eval_script_synthetic(tmp_path):
    rng = np.random.default_rng(21)
    fs = 128.0
    dur = 160
    t = np.arange(int(fs * dur)) / fs
    chs = ("FP1-F7", "F7-T7", "FZ-CZ", "CZ-PZ")
    data_root = tmp_path / "chbmit_synth"

    for i in range(4):
        pid = f"chb{i + 1:02d}"
        pdir = data_root / pid
        pdir.mkdir(parents=True, exist_ok=True)
        fname = f"{pid}_01.edf"
        (pdir / f"{pid}-summary.txt").write_text(
            f"File Name: {fname}\nNumber of Seizures in File: 1\n"
            "Seizure Start Time: 56 seconds\nSeizure End Time: 88 seconds\n",
            encoding="utf-8",
        )
        sig = rng.normal(0.0, 12.0, size=(len(chs), int(fs * dur)))
        m_ict = (t >= 56) & (t < 88)
        sig[:, m_ict] = (
            120.0 * np.sin(2.0 * np.pi * 6.0 * t[m_ict])
            + rng.normal(0.0, 5.0, size=(len(chs), int(m_ict.sum())))
        )
        write_synthetic_edf(pdir / fname, sig, fs=fs, channel_names=chs)

    cfg = {
        "experiment": "test_chbmit_synth",
        "dataset": {
            "name": "chbmit",
            "params": {"root": str(data_root), "channels": list(chs), "max_neg_per_pos": 2, "use_cache": False},
            "positive_labels": [1],
        },
        "features": [{"name": "eeg_multichannel", "params": {"fs": 128.0, "nperseg": 128}}],
        "model": {"name": "logreg"},
        "cv": {"n_splits": 4, "seed": 42, "grouped": True},
        "output_dir": str(tmp_path / "outputs"),
    }
    folds, summary = pipeline.run_experiment(cfg, save=True)
    assert len(folds) == 4
    assert summary["roc_auc"] > 0.85

    ds = CHBMITDataset(root=data_root, channels=chs, max_neg_per_pos=2, use_cache=False)
    batch, y, g = ds.load()
    eval_path = ROOT / "scripts" / "eval_chbmit.py"
    spec = importlib.util.spec_from_file_location("eval_chbmit", eval_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    res = mod.evaluate_chbmit(
        batch, y, g, n_splits=4, seed=42, n_boot=30, n_repeats=2,
        include_cnn=False, include_importance=True,
    )
    assert res["status"] == "ok"
    assert res["n_patients"] == 4
    assert res["patient_wise_cv"]["cnn1d"]["status"] == "skipped"
    assert len(res["lopo"]["rf"]["per_patient"]) == 4
    assert len(res["heldout_importance"]) == 15

    png_path = tmp_path / "chbmit_analysis.png"
    out_png = mod.plot_chbmit_analysis(res, png_path)
    assert out_png == png_path
    assert png_path.exists() and png_path.stat().st_size > 5000


def test_stage_e_configs_are_valid_yaml():
    expected = [
        ("chbmit_logreg.yaml", False, 52),
        ("chbmit_rf.yaml", False, 52),
        ("chbmit_hist_gb.yaml", False, 52),
        ("chbmit_cnn.yaml", True, 2),
    ]
    for fname, is_stateful, n_feats in expected:
        cfg = pipeline.load_config(ROOT / "configs" / fname)
        assert cfg["dataset"]["name"] == "chbmit"
        assert cfg["dataset"]["positive_labels"] == [1]
        assert cfg["cv"]["grouped"] is True
        fe = pipeline.make_feature_factory(cfg)()
        assert fe.is_stateful is is_stateful
        if not is_stateful:
            assert len(fe.feature_names) == n_feats


@pytest.mark.parametrize("body", [
    "",
    "Number of Seizures in File: 1\n",
    "Number of Seizures in File: 0\nSeizure Start Time: 3 seconds\n",
    "Number of Seizures in File: 0\nNumber of Seizures in File: 0\n",
    "Number of Seizures in File: 1\nSeizure Start Time: 7 seconds\nSeizure End Time: 4 seconds",
    "Number of Seizures in File: 2\nSeizure 1 Start Time: 2951 seconds\n"
    "Seizure 1 End Time: 3030 seconds\nSeizure 2 Start Time: 9196 seconds\n"
    "Seizure 1 End Time: 9267 seconds",
    "Number of Seizures in File: 0\nFile Name: case.edf\nNumber of Seizures in File: 0\n",
])
def test_summary_rejects_unreconciled_events(tmp_path, body):
    path = tmp_path / "summary.txt"
    path.write_text("File Name: case.edf\n" + body)
    with pytest.raises(ValueError, match="case.edf"):
        parse_summary(path)


def _zero_case(root, case, number="01"):
    path = root / case / f"{case}_{number}.edf"
    write_synthetic_edf(path, np.zeros((18, 8 * 256)))
    summary = path.parent / f"{case}-summary.txt"
    summary.write_text(f"File Name: {path.name}\nNumber of Seizures in File: 0\n")
    return path, summary


def test_case_identity_precedes_cache_and_unknown_is_not_negative(tmp_path):
    _zero_case(tmp_path, "chb01")
    path, summary = _zero_case(tmp_path, "chb21")
    ds = CHBMITDataset(root=tmp_path)
    for _ in range(2):
        _, y, groups = ds.load()
        assert y.tolist() == [0] * 4
        assert groups.tolist() == ["chb01"] * 4
    summary.write_text("File Name: unrelated.edf\nNumber of Seizures in File: 0\n")
    with pytest.raises(ValueError, match="Missing summary entry"):
        ds.load()
    summary.write_text(f"File Name: {path.name}\nNumber of Seizures in File: 1\n"
                       "Seizure Start Time: 1 seconds\nSeizure End Time: 9 seconds\n")
    with pytest.raises(ValueError, match="beyond EDF"):
        ds.load()


@pytest.mark.parametrize("number", ["18", "19"])
def test_chb07_disagreement_blocks_window_generation(tmp_path, number):
    _zero_case(tmp_path, "chb07", number)
    with pytest.raises(ValueError, match="Conflicting release"):
        CHBMITDataset(root=tmp_path).load()


@pytest.mark.parametrize("issue", ["duplicate", "unit", "scale", "rate", "channel", "payload"])
def test_inventory_rejects_invalid_edf(tmp_path, issue):
    names = [*COMMON_18_CHANNELS, "T8-P8"]
    signals = np.zeros((len(names), 256))
    if issue == "duplicate":
        signals[-1, -1] = 100
    if issue == "channel":
        names[0] = "unknown"
    path = write_synthetic_edf(tmp_path / "rec.edf", signals, channel_names=names,
                               fs=128 if issue == "rate" else 256)
    if issue in {"unit", "scale", "payload"}:
        data = path.read_bytes()
        if issue == "unit":
            data = data.replace(b"uV      ", b"mV      ", 1)
        elif issue == "scale":
            data = data.replace(b"32767   ", b"-32768  ", 1)
        else:
            data = data[:-1]
        path.write_bytes(data)
    with pytest.raises(ValueError, match="duplicate|units|scale|frequency|channel|payload"):
        inventory.inspect_edf(path)


def test_pinned_inventory_reconciliation_and_local_integrity(tmp_path, monkeypatch):
    metadata = tmp_path / "release"
    metadata.mkdir()
    root = tmp_path / "data"
    edf, summary = _zero_case(root, "chb01")
    first = "chb01/chb01_01.edf"
    second = "chb01/chb01_02.edf"
    unknown = "chb01/chb01_03.edf"
    disputed = "chb01/chb01_04.edf"
    paths = [first, second, unknown, disputed]
    twin = edf.with_name("chb01_02.edf")
    twin.write_bytes(edf.read_bytes().replace(b"00.00.00", b"00.00.12", 1))
    summary.write_text(summary.read_text() +
                       "File Name: chb01_02.edf\nNumber of Seizures in File: 1\n"
                       "Seizure Start Time: 1 seconds\nSeizure End Time: 4 seconds\n"
                       "File Name: chb01_04.edf\nNumber of Seizures in File: 0\n")
    entries = {
        first: edf.read_bytes(), second: twin.read_bytes(), unknown: b"", disputed: b"",
        "chb01/chb01-summary.txt": summary.read_bytes(),
        "RECORDS": "\n".join(paths).encode(),
        "RECORDS-WITH-SEIZURES": f"{second}\n{disputed}".encode(),
        second + ".seizures": b"",
    }
    for key in ("RECORDS", "RECORDS-WITH-SEIZURES"):
        (metadata / key).write_bytes(entries[key])
    index = "".join(f"{hashlib.sha256(data).hexdigest()} {key}\n" for key, data in entries.items())
    (metadata / "SHA256SUMS.txt").write_bytes(index.encode())
    monkeypatch.setattr(inventory, "CHECKSUM_INDEX_SHA256", hashlib.sha256(index.encode()).hexdigest())

    report = inventory.build_manifest(root, metadata)
    serialized = json.dumps(report, allow_nan=False)
    assert "SYNTH_PATIENT" not in serialized and "SYNTH_REC" not in serialized
    assert report["summary"]["annotations"] == {"zero_declared": 1, "seizure": 1, "unknown": 2}
    assert report["summary"]["checked_file_seconds"] == 16
    assert report["summary"]["checked_events"] == 1
    assert report["recordings"][1]["gap_from_previous_local_s"] == 4
    assert report["recordings"][2]["intervals_s"] is None
    assert report["recordings"][3]["intervals_s"] is None
    edf.write_bytes(edf.read_bytes()[:-1] + b"\x7f")
    altered = inventory.build_manifest(root, metadata)
    assert altered["summary"]["local_with_issues"] == 1
    assert altered["summary"]["checked_file_seconds"] == 8
    (metadata / "RECORDS").write_bytes(b"")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        inventory.build_manifest(root, metadata)


@pytest.mark.parametrize("batch_size", [1, 3, 32])
def test_pilot_batches_match_full_record_without_dropping_guards(tmp_path, batch_size):
    rng = np.random.default_rng(42)
    signals = rng.normal(0, 40, size=(18, 256 * 59))
    path = write_synthetic_edf(tmp_path / "test.edf", signals)
    intervals = [(18, 27)]
    result = recording_features(path, intervals, tmp_path, batch_size=batch_size)
    ds = CHBMITDataset(max_neg_per_pos=None, use_cache=False)
    windows, labels = ds._extract_file_windows(path, intervals)
    keep = result["labels"] != -1
    assert 0 < keep.sum() < len(keep)
    assert result["labels"][4] == 1  # 2 s ictal overlap takes precedence
    np.testing.assert_array_equal(result["start_sample_256hz"], np.arange(14) * 1024)
    np.testing.assert_array_equal(result["labels"][keep], labels)
    expected = MultiChannelEEGFeatures().transform(windows)
    np.testing.assert_allclose(result["features"][keep], expected, atol=1e-12, rtol=1e-12)
    assert [p.name for p in tmp_path.iterdir()] == ["test.edf"]


def test_pilot_preserves_background_and_rejects_bad_hash(tmp_path, monkeypatch):
    monkeypatch.setattr("biomed.datasets.chbmit_pilot.RESERVE_BYTES", 0)
    path, _ = _zero_case(tmp_path, "chb01")
    row = {
        "record": "chb01/chb01_01.edf", "subject": "chb01",
        "annotation": "zero_declared", "intervals_s": [], "sha256": "wrong",
    }
    plan = {"protocol": "test", "release": "test", "records": [row]}
    output = tmp_path / "shards"
    with pytest.raises(ValueError, match="Checksum"):
        _extract_records(plan, tmp_path, tmp_path, output)
    assert not output.exists()
    row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="duplicate pilot identity"):
        _extract_records({**plan, "records": [row, row]}, tmp_path, tmp_path, output)
    with pytest.raises(ValueError, match="identity"):
        _extract_records({**plan, "records": [{**row, "subject": "chb02"}]},
                         tmp_path, tmp_path, output)
    report = _extract_records(plan, tmp_path, tmp_path, output)
    assert report["records"][0]["background"] == 2
    with np.load(output / "chb01_01.edf.npz", allow_pickle=False) as shard:
        assert shard["features"].shape == (2, 52)
        assert shard["labels"].tolist() == [0, 0]
        assert shard["start_sample_256hz"].tolist() == [0, 1024]
        assert shard["subject"].item() == "chb01"
    with pytest.raises(FileExistsError):
        _extract_records(plan, tmp_path, tmp_path, output)


def test_feature_conversion_is_limited_to_one_chunk(monkeypatch):
    fe = MultiChannelEEGFeatures()
    data = np.random.default_rng(7).normal(size=(130, 3, 128)).astype(np.float32)
    expected = fe._transform_chunk(data.astype(np.float64))
    sizes = []
    transform = fe._transform_chunk

    def observe(block):
        sizes.append(len(block))
        assert block.dtype == np.float64
        return transform(block)

    monkeypatch.setattr(fe, "_transform_chunk", observe)
    np.testing.assert_allclose(fe.transform(data), expected, atol=1e-12, rtol=1e-12)
    assert sizes == [64, 64, 2]


def test_pilot_never_caps_seizure_free_hour(tmp_path):
    ds = CHBMITDataset(root=tmp_path)
    labels = ds.window_labels(900, [])
    np.testing.assert_array_equal(labels, np.zeros(900))
    with pytest.raises(ValueError, match="batch_size"):
        recording_features(tmp_path / "unused.edf", [], tmp_path, batch_size=65)


def test_quality_index_retains_flat_windows_and_binds_source_summary(tmp_path, monkeypatch):
    monkeypatch.setattr("biomed.datasets.chbmit_pilot.RESERVE_BYTES", 0)
    path, _ = _zero_case(tmp_path, "chb01")
    row = {
        "record": "chb01/chb01_01.edf", "subject": "chb01", "intervals_s": [],
        "annotation": "zero_declared", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    plan = {"protocol": "fixture", "release": "fixture", "records": [row]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    _extract_records(plan, tmp_path, tmp_path, tmp_path / "features")
    summary = tmp_path / "features/summary.json"
    digest = hashlib.sha256(summary.read_bytes()).hexdigest()
    monkeypatch.setattr(quality, "frozen_plan_json", json.dumps)
    monkeypatch.setattr(quality, "_release", lambda *_: ({}, [], set(), set()))
    monkeypatch.setattr(quality, "_disputed", lambda *_: [])
    output = tmp_path / "index"
    args = (plan, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, output)
    with pytest.raises(ValueError, match="digest"):
        quality.quality_report(*args, "wrong")
    assert not output.exists()
    report = quality.quality_report(*args, digest)
    assert report["totals"]["flagged_windows"] == report["totals"]["windows"] == 2
    with np.load(output / "chb01_01.edf.quality.npz", allow_pickle=False) as index:
        assert index["labels"].tolist() == [0, 0]
        assert index["flags"].shape == (2, 18)
        assert np.all(index["flags"] == 1)
        assert index["case_start_sample"].tolist() == [0, 1024]
    with pytest.raises(FileExistsError):
        quality.quality_report(*args, digest)
