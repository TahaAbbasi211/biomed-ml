import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from ..artifacts import cache_identity, read_cache, write_cache
from ..data import SampleMetadata, SignalBatch
from .base import BaseDataset

FS = 360  # Hz
PRE, POST = 90, 110  # samples before / after the R peak
BP_LOW, BP_HIGH, BP_ORDER = 0.5, 40.0, 3
CACHE_VERSION = 4

# AAMI classes as label codes 0..3. Q (unclassifiable) is dropped.
CLASSES = ["N", "S", "V", "F"]
LABEL_OF = {c: i for i, c in enumerate(CLASSES)}

# MIT-BIH beat annotation symbol -> AAMI class. Symbols that are not beats
# (rhythm changes, noise marks, ...) are not in this map and are ignored.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

# Records with a pacemaker are excluded (AAMI recommendation).
PACED = ["102", "104", "107", "217"]

# Conventional de Chazal lists. The records are disjoint, the subjects are not.
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]

DS2_STRICT = [r for r in DS2 if r != "202"]

# PhysioNet explicitly links 201 and 202. These are local grouping keys only.
# https://physionet.org/physiobank/database/html/mitdbdir/intro.htm
SUBJECT_BY_RECORD = {r: f"mitbih_{r}" for r in DS1 + DS2 + PACED}
SUBJECT_BY_RECORD["201"] = SUBJECT_BY_RECORD["202"] = "mitbih_201_202"


def subject_ids_for(record_ids, extra_subjects=None):
    """Resolve a record list or aligned row vector. Only fixtures need extra IDs."""
    records, inverse = np.unique(np.asarray(record_ids, dtype=str), return_inverse=True)
    if extra_subjects and set(extra_subjects).intersection(SUBJECT_BY_RECORD):
        raise ValueError("Cannot override verified MIT-BIH subject identities")
    mapping = {**SUBJECT_BY_RECORD, **(extra_subjects or {})}
    unknown = [str(r) for r in records if not isinstance(mapping.get(r), str)
               or not mapping[r].strip()]
    if unknown:
        raise ValueError(f"Unknown MIT-BIH subject identity for records {unknown}")
    return np.array([mapping[r] for r in records], dtype=str)[inverse]


def beat_ids(records, positions):
    return np.char.add(np.char.add(records, ":"), positions.astype(str))


DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "data" / "ecg" / "mitdb"


def _bandpass(sig, fs=FS, low=BP_LOW, high=BP_HIGH, order=BP_ORDER):
    b, a = butter(order, [low, high], btype="band", fs=fs)
    return filtfilt(b, a, sig)


class MITBIHDataset(BaseDataset):
    """MIT-BIH Arrhythmia Database cut into single beats.

    load() returns:
      X      (n, n_leads * (pre + post) + 2) float32 (or SignalBatch if
             as_batch=True): the beat window(s) around the annotated R peak
             followed by two columns, the R-R interval before and after the
             beat (in samples)
      y      label codes 0..3 for the AAMI classes N, S, V, F
      groups record ID of every beat (use load_with_metadata for patient splits)

    subset="DS1", "DS2" or "DS2_STRICT" loads only that group. The same names
    can be used in an evaluation config (train_groups / test_groups).
    extra_leads (e.g., ["secondary"] or ["V1"]) adds complementary leads.
    """

    name = "mitbih"
    named_splits = {"DS1": DS1, "DS2": DS2, "DS2_STRICT": DS2_STRICT}

    def __init__(self, root=DEFAULT_ROOT, records=None, subset=None,
                 exclude_paced=True, lead="MLII", extra_leads=None,
                 pre=PRE, post=POST, bp_low=BP_LOW, bp_high=BP_HIGH,
                 bp_order=BP_ORDER, use_cache=True, as_batch=False, extra_subjects=None):
        self.root = Path(root)
        self.records = None if records is None else [str(r) for r in records]
        self.subset = subset
        self.exclude_paced = exclude_paced
        self.lead = lead
        self.extra_leads = [str(l) for l in extra_leads] if extra_leads else None
        self.pre = pre
        self.post = post
        self.bp_low = bp_low
        self.bp_high = bp_high
        self.bp_order = bp_order
        self.use_cache = use_cache
        self.as_batch = as_batch
        self.extra_subjects = extra_subjects
        self.resolved_leads = {}

    def subject_ids(self, records):
        return subject_ids_for(records, self.extra_subjects)

    def subjects_for_subset(self, subset):
        return np.unique(self.subject_ids(self.named_splits[subset]))

    def _lead_names(self):
        return [self.lead] + ([] if self.extra_leads is None else list(self.extra_leads))

    def _resolve_channels(self, sig_names):
        names = list(sig_names)
        channels = []
        for i, spec in enumerate(self._lead_names()):
            if i and spec == "secondary":
                available = [j for j in range(len(names)) if j not in channels]
                if not available:
                    raise ValueError("No distinct secondary ECG lead")
                index = next((j for j in available if names[j] == "V1"), available[0])
            elif names.count(spec) == 1 and names.index(spec) not in channels:
                index = names.index(spec)
            else:
                raise ValueError(f"Missing, duplicate or ambiguous ECG lead {spec!r}: {names}")
            channels.append(index)
        return channels

    def to_batch(self, X):
        """Split a loaded beat array into a multi-modal SignalBatch."""
        beat_len = self.pre + self.post
        lead_names = self._lead_names()
        n_leads = len(lead_names)
        sig_end = n_leads * beat_len
        if n_leads == 1:
            signals = X[:, :beat_len]
        else:
            signals = X[:, :sig_end].reshape(len(X), n_leads, beat_len)
        return SignalBatch(
            signals=signals,
            aux=X[:, sig_end:sig_end + 2],
            signal_names=lead_names,
            aux_names=["prev_rr", "next_rr"],
        )

    def _record_ids(self):
        if self.records is not None:
            return self.records
        if self.subset is not None:
            if self.subset not in self.named_splits:
                raise KeyError(f"Unknown subset '{self.subset}'. "
                               f"Available: {list(self.named_splits)}")
            return list(self.named_splits[self.subset])
        ids = sorted(p.stem for p in self.root.glob("*.hea"))
        if not ids:
            raise FileNotFoundError(
                f"No MIT-BIH records (.hea files) found in {self.root}")
        if self.exclude_paced:
            ids = [i for i in ids if i not in PACED]
        return ids

    def _beats_of_record(self, rec):
        import wfdb  # imported here so the rest of the package works without it

        base = str(self.root / rec)
        record = wfdb.read_record(base, layout="uniform")
        channels = self._resolve_channels(record.sig_name)
        if record.fs != FS or any(record.units[i] != "mV" for i in channels):
            raise ValueError(f"Expected {FS} Hz and mV for record {rec}")
        self.resolved_leads[rec] = [record.sig_name[i] for i in channels]
        sigs = [
            _bandpass(
                record.p_signal[:, ch].astype(float),
                fs=FS,
                low=self.bp_low,
                high=self.bp_high,
                order=self.bp_order,
            )
            for ch in channels
        ]
        ann = wfdb.read_annotations(base, annotator="atr")

        samples, classes = [], []
        for s, sym in zip(ann.sample, ann.symbol):
            cls = AAMI_MAP.get(sym)
            if cls is not None:
                samples.append(int(s))
                classes.append(cls)

        sig_len = len(sigs[0])
        X, y, positions = [], [], []
        for k in range(1, len(samples) - 1):
            p = samples[k]
            if classes[k] not in LABEL_OF:
                continue
            if p - self.pre < 0 or p + self.post > sig_len:
                continue
            windows = [sig[p - self.pre:p + self.post] for sig in sigs]
            rr = [samples[k] - samples[k - 1], samples[k + 1] - samples[k]]
            X.append(np.concatenate(windows + [rr]))
            y.append(LABEL_OF[classes[k]])
            positions.append(p)
        n_cols = len(sigs) * (self.pre + self.post) + 2
        if not X:
            return (np.empty((0, n_cols), dtype=np.float32),
                    np.empty(0, dtype=int), np.empty(0, dtype=np.int64))
        return (np.array(X, dtype=np.float32), np.array(y, dtype=int),
                np.asarray(positions, dtype=np.int64))

    def load(self):
        """Historical three-tuple with record groups."""
        X, y, records, _ = self._load()
        return X, y, records

    def load_with_metadata(self):
        """Return X, labels and immutable identities from the same WFDB rows."""
        X, y, records, positions = self._load()
        metadata = SampleMetadata(self.subject_ids(records), records,
                                  beat_ids(records, positions), positions)
        metadata.validate_alignment(X, y, records)
        return X, y, metadata

    def _load(self):
        ids = self._record_ids()
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Empty or duplicated MIT-BIH record list {ids}")
        files = [self.root / (r + ext) for r in ids for ext in (".hea", ".dat", ".atr")]
        missing = [p.name for p in files if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing MIT-BIH record files {missing}")
        meta_dict = {
            "v": CACHE_VERSION,
            "records": ids,
            "lead": self.lead,
            "pre": self.pre,
            "post": self.post,
            "fs": FS,
            "bp_low": float(self.bp_low),
            "bp_high": float(self.bp_high),
            "bp_order": int(self.bp_order),
        }
        if self.extra_leads is not None:
            meta_dict["extra_leads"] = list(self.extra_leads)

        def cache_path(key):
            tag = hashlib.md5(key.encode()).hexdigest()[:10]
            return self.root.parent / f"beats_cache_{tag}.npz"

        # A v2 cache cannot establish the original R locations. Regenerate in
        # memory when it exists rather than storing another full waveform copy.
        legacy = cache_path(json.dumps({**meta_dict, "v": 2}, sort_keys=True))
        self.resolved_leads = {}
        if self.use_cache:
            meta, tag = cache_identity(self.root, files, __file__, meta_dict,
                                       ("numpy", "scipy", "wfdb"))
            cache = self.root.parent / f"beats_cache_{tag}.npz"
            if cache.exists():
                X, y, groups, positions, leads = read_cache(
                    cache, meta, "X", "y", "groups", "positions", "leads")
                width = len(self._lead_names()) * (self.pre + self.post) + 2
                if (X.shape != (len(y), width) or y.shape != groups.shape
                        or positions.shape != y.shape or y.ndim != 1
                        or not np.isin(groups, ids).all()):
                    raise ValueError(f"Misaligned MIT-BIH cache {cache.name}")
                self.resolved_leads = json.loads(str(leads))
                return self.to_batch(X) if self.as_batch else X, y, groups, positions

        Xs, ys, gs, ps = [], [], [], []
        for rec in ids:
            X, y, positions = self._beats_of_record(rec)
            Xs.append(X)
            ys.append(y)
            gs.append(np.full(len(y), rec))
            ps.append(positions)
        X, y, groups = np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
        positions = np.concatenate(ps)

        if self.use_cache and not legacy.exists():
            write_cache(cache, meta, X=X, y=y, groups=groups, positions=positions,
                        leads=np.array(json.dumps(self.resolved_leads)))
        X_out = self.to_batch(X) if self.as_batch else X
        return X_out, y, groups, positions
