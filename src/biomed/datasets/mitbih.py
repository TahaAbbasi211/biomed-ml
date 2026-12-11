import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from ..data import SignalBatch
from .base import BaseDataset

FS = 360  # Hz
PRE, POST = 90, 110  # samples before / after the R peak
BP_LOW, BP_HIGH, BP_ORDER = 0.5, 40.0, 3
CACHE_VERSION = 2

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

# Inter-patient split of de Chazal et al. (2004): 22 records each.
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]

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
      groups record id of every beat (use it to split by patient)

    subset="DS1" or "DS2" loads only that group of records. The same names
    can be used in an evaluation config (train_groups / test_groups).
    extra_leads (e.g., ["secondary"] or ["V1"]) adds complementary leads.
    """

    name = "mitbih"
    named_splits = {"DS1": DS1, "DS2": DS2}

    def __init__(self, root=DEFAULT_ROOT, records=None, subset=None,
                 exclude_paced=True, lead="MLII", extra_leads=None,
                 pre=PRE, post=POST, bp_low=BP_LOW, bp_high=BP_HIGH,
                 bp_order=BP_ORDER, use_cache=True, as_batch=False):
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

    def _lead_names(self):
        return [self.lead] + ([] if self.extra_leads is None else list(self.extra_leads))

    def _resolve_channels(self, sig_names):
        names = list(sig_names)
        primary = names.index(self.lead) if self.lead in names else 0
        channels = [primary]
        if not self.extra_leads:
            return channels

        for spec in self.extra_leads:
            if spec == "secondary":
                if "V1" in names and names.index("V1") not in channels:
                    channels.append(names.index("V1"))
                    continue
            elif spec in names:
                channels.append(names.index(spec))
                continue
            fallback = next((i for i in range(len(names)) if i not in channels), primary)
            channels.append(fallback)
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
        X, y = [], []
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
        n_cols = len(sigs) * (self.pre + self.post) + 2
        if not X:
            return (np.empty((0, n_cols), dtype=np.float32),
                    np.empty(0, dtype=int))
        return np.array(X, dtype=np.float32), np.array(y, dtype=int)

    def load(self):
        ids = self._record_ids()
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
        meta = json.dumps(meta_dict, sort_keys=True)
        tag = hashlib.md5(meta.encode()).hexdigest()[:10]
        cache = self.root.parent / f"beats_cache_{tag}.npz"
        if self.use_cache and cache.exists():
            d = np.load(cache)
            if str(d["meta"]) == meta:
                X_out = self.to_batch(d["X"]) if self.as_batch else d["X"]
                return X_out, d["y"], d["groups"]

        Xs, ys, gs = [], [], []
        for rec in ids:
            X, y = self._beats_of_record(rec)
            Xs.append(X)
            ys.append(y)
            gs.append(np.full(len(y), rec))
        X, y, groups = np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)

        if self.use_cache:
            np.savez_compressed(cache, X=X, y=y, groups=groups,
                                meta=np.array(meta))
        X_out = self.to_batch(X) if self.as_batch else X
        return X_out, y, groups
