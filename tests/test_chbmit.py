import importlib.util
from pathlib import Path

import numpy as np
import pytest

from biomed import pipeline
from biomed.data import SignalBatch
from biomed.datasets import CHBMITDataset
from biomed.datasets.chbmit import COMMON_18_CHANNELS, parse_summary, read_edf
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
