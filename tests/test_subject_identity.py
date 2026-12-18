import hashlib
import json

import numpy as np
import pytest

from biomed.data import SampleMetadata, SignalBatch
from biomed.datasets.mitbih import (DS1, DS2, MITBIHDataset, PACED, beat_ids,
                                    subject_ids_for)


def test_physionet_identity_and_legacy_lists():
    assert DS1 == "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
    assert DS2 == "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234".split()
    assert len(set(subject_ids_for(DS1 + DS2))) == 43
    assert len(set(subject_ids_for(DS1 + DS2 + PACED))) == 47
    assert subject_ids_for(["202", "201"]).tolist() == ["mitbih_201_202"] * 2
    assert len(MITBIHDataset().subjects_for_subset("DS2_STRICT")) == 21
    with pytest.raises(ValueError, match="999"):
        subject_ids_for(["999"])
    assert subject_ids_for(["999"], {"999": "fixture"}).tolist() == ["fixture"]
    with pytest.raises(ValueError, match="override"):
        subject_ids_for(["201"], {"201": "other"})


@pytest.mark.parametrize("index", [slice(1, 4), np.array([3, 0, 1]),
                                   np.array([True, False, False, True]), -1])
def test_metadata_alignment_and_immutability(index):
    r = np.array(["100", "201", "202", "100"])
    pos = np.array([30, 40, 50, 60])
    meta = SampleMetadata(subject_ids_for(r), r, beat_ids(r, pos), pos)
    X = pos[:, None]
    batch = SignalBatch(X, aux=X)
    sub = meta[index]
    np.testing.assert_array_equal(sub.sample_positions, np.atleast_1d(X[index, 0]))
    np.testing.assert_array_equal(sub.sample_positions, batch[index].signals[:, 0, 0])
    np.testing.assert_array_equal(sub.sample_positions, batch[index].aux[:, 0])
    np.testing.assert_array_equal(sub.record_ids, np.atleast_1d(r[index]))
    with pytest.raises(ValueError):
        sub.sample_positions[0] = 123


def test_metadata_invalid():
    with pytest.raises(ValueError, match="length"):
        SampleMetadata(["s"], ["r", "q"], ["r:1"], [1])
    with pytest.raises(ValueError, match="Duplicate"):
        SampleMetadata(["s", "s"], ["r", "r"], ["r:1"] * 2, [1, 1])


def test_real_annotation_identity_roundtrip_and_leads(tmp_path, monkeypatch):
    pytest.importorskip("wfdb")
    from tests.test_mitbih import PAIRS, write_record

    root = tmp_path / "mitdb"
    for r in ["201", "202"]:
        write_record(root, r, PAIRS)
    ds = MITBIHDataset(root=root)
    X, y, m = ds.load_with_metadata()
    assert m.sample_positions.tolist() == [800, 1300, 1700, 2100, 2500] * 2
    assert len(set(m.sample_ids)) == 10
    assert set(m.record_ids) == {"201", "202"}
    assert len(set(m.subject_ids)) == 1
    assert m.sample_ids[0] == "201:800"
    monkeypatch.setattr(ds, "_beats_of_record", lambda r: pytest.fail("cache missed"))
    cached, labels, meta = ds.load_with_metadata()
    np.testing.assert_array_equal(cached, X)
    np.testing.assert_array_equal(y, labels)
    for col in vars(meta):
        np.testing.assert_array_equal(getattr(m, col), getattr(meta, col))
    np.testing.assert_array_equal(ds.load()[2], m.record_ids)
    dual = MITBIHDataset(root=root, as_batch=True, extra_leads=["secondary"])
    batch, _, meta = dual.load_with_metadata()
    assert batch.n_channels == 2
    np.testing.assert_array_equal(meta.sample_ids, m.sample_ids)
    _, _, subset = MITBIHDataset(root=root, records=["202"]).load_with_metadata()
    np.testing.assert_array_equal(subset.sample_ids, m.sample_ids[5:])
    assert len(list(tmp_path.glob("beats_cache_*.npz"))) == 3


def test_v2_cache_never_supplies_synthetic_positions(tmp_path):
    pytest.importorskip("wfdb")
    from tests.test_mitbih import PAIRS, write_record

    root = tmp_path / "mitdb"
    write_record(root, "201", PAIRS)
    old = json.dumps(dict(v=2, records=["201"], lead="MLII", pre=90, post=110,
                          fs=360, bp_low=0.5, bp_high=40., bp_order=3), sort_keys=True)
    tag = hashlib.md5(old.encode()).hexdigest()[:10]
    cache = tmp_path / f"beats_cache_{tag}.npz"
    np.savez(cache, meta=old, X=np.zeros((1, 202)), groups=["201"], y=[0])
    before = cache.read_bytes()
    X, _, m = MITBIHDataset(root=root).load_with_metadata()
    assert len(X) == 5 and m.sample_ids[0] == "201:800"
    assert cache.read_bytes() == before
    assert list(tmp_path.glob("*.npz")) == [cache]
