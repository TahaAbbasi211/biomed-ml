"""CHB-MIT Scalp EEG Database loader with zero-dependency pure-NumPy EDF reader."""
import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from ..artifacts import cache_identity, read_cache, write_cache
from ..data import SignalBatch
from .base import BaseDataset

COMMON_18_CHANNELS = (
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
)

# 10 guaranteed distinct subjects (chb21 is the same volunteer as chb01 recorded 1.5 years later).
DEFAULT_COHORT_FILES = {
    "chb01": ("chb01_03.edf", "chb01_04.edf"),
    "chb02": ("chb02_16.edf", "chb02_16+.edf"),
    "chb03": ("chb03_01.edf", "chb03_02.edf"),
    "chb05": ("chb05_06.edf", "chb05_13.edf"),
    "chb08": ("chb08_02.edf", "chb08_05.edf"),
    "chb11": ("chb11_82.edf", "chb11_92.edf"),
    "chb18": ("chb18_29.edf", "chb18_30.edf"),
    "chb19": ("chb19_28.edf", "chb19_29.edf"),
    "chb20": ("chb20_12.edf", "chb20_13.edf"),
    "chb22": ("chb22_20.edf", "chb22_25.edf"),
}
DEFAULT_PATIENTS = tuple(DEFAULT_COHORT_FILES.keys())
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "data" / "chbmit"
CACHE_VERSION = 3


def _decode_field(raw_bytes):
    return raw_bytes.decode("ascii", errors="replace").strip("\x00 ").strip()


def _split_fields(buf, offset, n_signals, width):
    fields = []
    for i in range(n_signals):
        s = offset + i * width
        fields.append(_decode_field(buf[s:s + width]))
    return fields, offset + n_signals * width


def _match_channels(raw_labels, requested):
    """Resolve requested channels cleanly, picking first match on duplicates."""
    normalized = [_decode_field(lbl.encode("ascii", "replace")).upper() for lbl in raw_labels]
    if requested is None:
        return list(range(len(raw_labels))), list(normalized)

    selected_idx = []
    matched_names = []
    missing = []
    for req in requested:
        target = str(req).strip().upper()
        found = None
        for idx, lbl in enumerate(normalized):
            if lbl == target:
                found = idx
                break
        if found is None:
            prefix = f"{target}-"
            for idx, lbl in enumerate(normalized):
                if lbl.startswith(prefix) and lbl[len(prefix):].isdigit():
                    found = idx
                    break
        if found is None:
            missing.append(str(req))
        else:
            selected_idx.append(found)
            matched_names.append(target)

    if missing:
        raise ValueError(
            f"Missing requested EDF channel(s) {missing}. Available: {normalized}"
        )
    return selected_idx, matched_names


def read_edf(path, channels=None):
    """Read a standard 16-bit EDF file using NumPy only.

    Returns `(signals, fs, channel_names)` with `signals` shaped `(n_ch, n_samples)`
    as float32 physical units.
    """
    names = []
    for i, (signal, fs, name, count) in enumerate(_scaled_channels(path, channels)):
        if i == 0:
            signals = np.empty((count, len(signal)), dtype=np.float32)
        signals[i] = signal
        names.append(name)
    return signals, fs, names


def iter_edf_channels(path, channels=None):
    """Yield one scaled float32 channel at a time from a read-only EDF mapping."""
    for signal, fs, name, _ in _scaled_channels(path, channels):
        yield signal, fs, name


def _edf_layout(path, channels, *, strict=False):
    edf_path = Path(path)
    file_size = edf_path.stat().st_size
    with edf_path.open("rb") as f:
        fixed = f.read(256)
        if len(fixed) < 256:
            raise ValueError(f"Truncated EDF header in {edf_path}")

        header_bytes = int(_decode_field(fixed[184:192]))
        n_records = int(_decode_field(fixed[236:244]))
        record_duration = float(_decode_field(fixed[244:252]))
        n_signals = int(_decode_field(fixed[252:256]))
        if n_signals <= 0 or record_duration <= 0:
            raise ValueError(f"Invalid EDF header parameters in {edf_path}")
        if header_bytes < 256 + n_signals * 256:
            raise ValueError(f"Invalid EDF header_bytes={header_bytes} in {edf_path}")

        sig_hdr = f.read(header_bytes - 256)
        if len(sig_hdr) < n_signals * 256:
            raise ValueError(f"Truncated EDF signal headers in {edf_path}")

        off = 0
        raw_labels, off = _split_fields(sig_hdr, off, n_signals, 16)
        off += n_signals * 80  # skip transducer type
        units, off = _split_fields(sig_hdr, off, n_signals, 8)
        pmin_str, off = _split_fields(sig_hdr, off, n_signals, 8)
        pmax_str, off = _split_fields(sig_hdr, off, n_signals, 8)
        dmin_str, off = _split_fields(sig_hdr, off, n_signals, 8)
        dmax_str, off = _split_fields(sig_hdr, off, n_signals, 8)
        off += n_signals * 80  # skip prefiltering
        nsamp_str, off = _split_fields(sig_hdr, off, n_signals, 8)

        phys_min = [float(x) for x in pmin_str]
        phys_max = [float(x) for x in pmax_str]
        dig_min = [int(float(x)) for x in dmin_str]
        dig_max = [int(float(x)) for x in dmax_str]
        n_samples_per_rec = [int(x) for x in nsamp_str]
        if strict and (min(n_samples_per_rec) <= 0 or not np.isfinite(record_duration)
                       or n_records <= 0 or fixed[192:236].strip().startswith(b"EDF+D")):
            raise ValueError("Expected complete contiguous EDF records")

        sel_idx, matched_names = _match_channels(raw_labels, channels)
        ns_set = {n_samples_per_rec[i] for i in sel_idx}
        if len(ns_set) != 1:
            raise ValueError(
                f"Selected EDF channels have inconsistent sampling rates: {ns_set}"
            )
        ns_ch = next(iter(ns_set))
        fs = float(ns_ch) / float(record_duration)

        total_per_rec = sum(n_samples_per_rec)
        payload_bytes = file_size - header_bytes
        if strict and payload_bytes != n_records * total_per_rec * 2:
            raise ValueError("EDF payload size disagrees with the declared record count")
        if n_records < 0:
            n_records = payload_bytes // (total_per_rec * 2)
        if n_records <= 0:
            raise ValueError(f"EDF file contains zero data records: {edf_path}")
        need_samples = n_records * total_per_rec
        if payload_bytes < need_samples * 2:
            raise ValueError(
                f"Truncated EDF data payload in {edf_path}: expected {need_samples * 2} B, got {payload_bytes} B"
            )

        raw = np.memmap(f, mode="r", dtype="<i2", offset=header_bytes,
                        shape=(n_records, total_per_rec))

    offsets = np.cumsum([0] + n_samples_per_rec)
    layout = []
    for out_i, ch_i in enumerate(sel_idx):
        s0, s1 = int(offsets[ch_i]), int(offsets[ch_i + 1])
        dmin = dig_min[ch_i]
        dmax = dig_max[ch_i]
        pmin = phys_min[ch_i]
        pmax = phys_max[ch_i]
        if strict and (dmax <= dmin or not np.isfinite([pmin, pmax]).all() or pmax <= pmin):
            raise ValueError("Invalid physical or digital EDF range")
        scale = (pmax - pmin) / (dmax - dmin) if dmax != dmin else 1.0
        layout.append((slice(s0, s1), dmin, scale, pmin, units[ch_i]))
    if strict:
        if len(set(matched_names)) != len(matched_names):
            raise ValueError("Duplicate requested EDF channel")
        for i, name in zip(sel_idx, matched_names):
            for j, other in enumerate(raw_labels):
                if i == j or not re.fullmatch(re.escape(name) + r"(?:-\d+)?", other.upper()):
                    continue
                if any(v[i] != v[j] for v in (units, phys_min, phys_max, dig_min,
                                               dig_max, n_samples_per_rec)):
                    raise ValueError(f"Conflicting duplicate header for {name}")
                for start in range(0, n_records, 64):
                    block = raw[start:start + 64]
                    if not np.array_equal(block[:, offsets[i]:offsets[i+1]],
                                          block[:, offsets[j]:offsets[j+1]]):
                        raise ValueError(f"Conflicting duplicate samples for {name}")
    return raw, fs, matched_names, layout


def _physical(raw, spec):
    section, dmin, scale, pmin, _ = spec
    sig = raw[:, section].reshape(-1).astype(np.float32)
    sig -= np.float32(dmin)
    sig *= np.float32(scale)
    sig += np.float32(pmin)
    return sig


def _scaled_channels(path, channels):
    raw, fs, names, layout = _edf_layout(path, channels)
    for spec, name in zip(layout, names):
        yield _physical(raw, spec), fs, name, len(layout)


def iter_chbmit_blocks(path, records_per_block=1):
    """Replay bounded EDF blocks in the frozen 18-channel, 256 Hz microvolt layout."""
    if type(records_per_block) is not int or records_per_block < 1:
        raise ValueError("Expected a positive EDF block size")
    raw, fs, names, layout = _edf_layout(path, COMMON_18_CHANNELS, strict=True)
    if (fs != 256 or tuple(names) != COMMON_18_CHANNELS
            or any(unit != "uV" or not np.isfinite(scale) or scale <= 0
                   for _, _, scale, _, unit in layout)):
        raise ValueError("Expected the CHB-MIT 256 Hz microvolt montage")
    for i in range(0, len(raw), records_per_block):
        block = raw[i:i + records_per_block]
        yield np.stack([_physical(block, spec) for spec in layout])


def subject_id(case):
    """Use one subject for the two CHB-MIT cases recorded from the same person."""
    return "chb01" if case.lower() in {"chb01", "chb21"} else case.lower()


def summary_blocks(text):
    """Index file blocks without letting duplicate annotations overwrite one another."""
    blocks = {}
    for block in re.split(r"(?m)^[ \t]*File Name:[ \t]*", text)[1:]:
        name, _, body = block.partition("\n")
        name = name.strip()
        if not name or name in blocks:
            raise ValueError(f"Missing or duplicate summary filename: {name!r}")
        blocks[name] = body
    return blocks


def summary_intervals(name, block):
    """Accept an empty event list only for an explicit, consistent zero count."""
    if block is None:
        raise ValueError(f"Missing summary entry for {name}")
    counts = re.findall(r"(?m)^Number of Seizures in File:\s*(\d+)[ \t]*$", block)
    lines = [line.strip() for line in block.splitlines() if line.strip().lower().startswith("seizure")]
    if (
        len(counts) != 1 or block.count("Number of Seizures") != 1
        or len(lines) != 2 * int(counts[0])
    ):
        raise ValueError(f"Missing or inconsistent seizure count for {name}")

    intervals = []
    for i in range(0, len(lines), 2):
        times = []
        for line, kind in zip(lines[i:i + 2], ("Start", "End")):
            match = re.fullmatch(rf"Seizure(?:\s+(\d+))?\s+{kind} Time:\s*(\d+) seconds", line)
            if not match or (match[1] is not None and int(match[1]) != i // 2 + 1):
                raise ValueError(f"Invalid event order or numbering for {name}")
            times.append(int(match[2]))
        start, end = times
        if start >= end or (intervals and start < intervals[-1][1]):
            raise ValueError(f"Invalid seizure interval for {name}")
        intervals.append((start, end))
    return intervals


def parse_summary(path):
    """Read declared counts and ordered event pairs from a CHB-MIT summary."""
    blocks = summary_blocks(Path(path).read_text(encoding="utf-8"))
    return {name: summary_intervals(name, block) for name, block in blocks.items()}


class CHBMITDataset(BaseDataset):
    """CHB-MIT Scalp EEG seizure detection dataset cut into multi-channel windows."""

    name = "chbmit"

    def __init__(
        self,
        root=DEFAULT_ROOT,
        patients=None,
        channels=COMMON_18_CHANNELS,
        window_sec=4.0,
        target_fs=128.0,
        bp_low=0.5,
        bp_high=40.0,
        bp_order=3,
        max_neg_per_pos=10,
        guard_sec=10.0,
        use_cache=True,
    ):
        self.root = Path(root)
        self.patients = None if patients is None else [str(p) for p in patients]
        self.channels = None if channels is None else tuple(str(c) for c in channels)
        self.window_sec = float(window_sec)
        self.target_fs = float(target_fs)
        self.bp_low = float(bp_low)
        self.bp_high = float(bp_high)
        self.bp_order = int(bp_order)
        self.max_neg_per_pos = None if max_neg_per_pos is None else float(max_neg_per_pos)
        self.guard_sec = float(guard_sec)
        self.use_cache = bool(use_cache)

    def _discover_patient_files(self):
        if self.patients is not None:
            patient_dirs = [self.root / p for p in self.patients]
        else:
            if not self.root.exists():
                raise FileNotFoundError(
                    f"CHB-MIT root does not exist: {self.root}. "
                    "Run: python scripts/download_chbmit.py"
                )
            patient_dirs = sorted(
                d for d in self.root.iterdir()
                if d.is_dir() and d.name.lower().startswith("chb")
            )

        manifest = []
        for pdir in patient_dirs:
            if not pdir.is_dir():
                raise FileNotFoundError(f"Missing CHB-MIT patient folder: {pdir}")
            summaries = sorted(pdir.glob("*-summary.txt"))
            if len(summaries) > 1:
                raise ValueError(f"Ambiguous summary files for {pdir.name}")
            if not summaries:
                raise FileNotFoundError(f"Missing *-summary.txt in {pdir}")
            edfs = sorted(pdir.glob("*.edf"))
            if not edfs:
                raise FileNotFoundError(f"No .edf files found in {pdir}")
            manifest.append((pdir.name, summaries[0], edfs))

        if not manifest:
            raise FileNotFoundError(
                f"No CHB-MIT patient folders found under {self.root}. "
                "Run: python scripts/download_chbmit.py"
            )
        return manifest

    def _preprocess_signal(self, sig, fs):
        hi = min(self.bp_high, 0.49 * fs)
        if self.bp_low > 0 and self.bp_low < hi:
            sos = butter(
                self.bp_order, [self.bp_low, hi], btype="band", fs=fs, output="sos"
            )
            arr = sosfiltfilt(sos, sig.astype(np.float64), axis=-1)
        else:
            arr = sig.astype(np.float64)

        if abs(fs - self.target_fs) > 1e-3:
            ratio = fs / self.target_fs
            if self.target_fs < fs and abs(ratio - round(ratio)) < 1e-3:
                arr = arr[:, :: int(round(ratio))]
            else:
                up = int(round(self.target_fs))
                down = int(round(fs))
                arr = resample_poly(arr, up, down, axis=-1)
        return arr.astype(np.float32)

    def window_labels(self, n_win, intervals):
        """Classify full windows before sampling. Guarded windows have code -1."""
        labels = np.full(n_win, -1, dtype=np.int8)
        min_ictal_overlap = 0.5 * self.window_sec
        for w in range(n_win):
            t0 = w * self.window_sec
            t1 = (w + 1) * self.window_sec
            best_overlap = 0.0
            in_guard = False
            for s, e in intervals:
                overlap = min(t1, float(e)) - max(t0, float(s))
                if overlap > best_overlap:
                    best_overlap = overlap
                if min(t1, float(e) + self.guard_sec) > max(t0, float(s) - self.guard_sec):
                    in_guard = True

            if best_overlap >= min_ictal_overlap:
                labels[w] = 1
            elif not in_guard:
                labels[w] = 0

        return labels

    def _extract_file_windows(self, edf_path, intervals):
        raw, fs, names, layout = _edf_layout(edf_path, self.channels, strict=True)
        if any(spec[-1] != "uV" for spec in layout):
            raise ValueError("Expected CHB-MIT EEG in uV")
        sig = np.empty((len(names), len(raw) * (layout[0][0].stop - layout[0][0].start)),
                       dtype=np.float32)
        for i, spec in enumerate(layout):
            sig[i] = _physical(raw, spec)
        if intervals and intervals[-1][1] > sig.shape[1] / fs:
            raise ValueError(f"Seizure beyond EDF duration for {edf_path.name}")
        proc = self._preprocess_signal(sig, fs)
        win_len = int(round(self.window_sec * self.target_fs))
        n_win = proc.shape[1] // win_len
        if n_win == 0:
            n_ch = proc.shape[0]
            return (
                np.empty((0, n_ch, win_len), dtype=np.float32),
                np.empty(0, dtype=int),
            )

        trimmed = proc[:, : n_win * win_len]
        windows = trimmed.reshape(proc.shape[0], n_win, win_len).transpose(1, 0, 2)

        labels = self.window_labels(n_win, intervals)
        pos_idx = np.flatnonzero(labels == 1).tolist()
        neg_idx = np.flatnonzero(labels == 0).tolist()

        if self.max_neg_per_pos is not None and neg_idx:
            if pos_idx:
                k = min(len(neg_idx), int(round(self.max_neg_per_pos * len(pos_idx))))
            else:
                k = min(len(neg_idx), int(round(self.max_neg_per_pos * 10)))
            if k <= 0:
                neg_idx = []
            elif k < len(neg_idx):
                pick = np.round(np.linspace(0, len(neg_idx) - 1, k)).astype(int)
                neg_idx = [neg_idx[i] for i in pick]

        selected = sorted([(i, 1) for i in pos_idx] + [(i, 0) for i in neg_idx])
        if not selected:
            return (
                np.empty((0, proc.shape[0], win_len), dtype=np.float32),
                np.empty(0, dtype=int),
            )
        idx_arr = np.array([i for i, _ in selected], dtype=int)
        y_arr = np.array([lbl for _, lbl in selected], dtype=int)
        return windows[idx_arr].astype(np.float32, copy=False), y_arr

    def load(self):
        manifest = self._discover_patient_files()
        # Check selected entries before any cache hit. Other recordings in the
        # summary may be unavailable or awaiting annotation reconciliation.
        annotations = {}
        for case, summary, paths in manifest:
            blocks = summary_blocks(summary.read_text(encoding="utf-8"))
            for path in paths:
                if case.lower() == "chb07" and path.name.lower() in {"chb07_18.edf", "chb07_19.edf"}:
                    raise ValueError(f"Conflicting release annotation sources for {path.name}")
                annotations[path] = summary_intervals(path.name, blocks.get(path.name))

        files = [p for _, summary, edfs in manifest for p in (summary, *edfs)]
        if len(set(files)) != len(files):
            raise ValueError("Duplicate CHB-MIT input")
        meta_dict = {
            "v": CACHE_VERSION,
            "channels": None if self.channels is None else list(self.channels),
            "window_sec": self.window_sec,
            "target_fs": self.target_fs,
            "bp_low": self.bp_low,
            "bp_high": self.bp_high,
            "bp_order": self.bp_order,
            "max_neg_per_pos": self.max_neg_per_pos,
            "guard_sec": self.guard_sec,
        }
        if self.use_cache:
            meta_json, tag = cache_identity(self.root, files, __file__, meta_dict,
                                            ("numpy", "scipy"))
            cache_path = self.root / f"chbmit_cache_{tag}.npz"
            if cache_path.exists():
                x, y, groups, names = read_cache(cache_path, meta_json, "X", "y", "groups",
                                                "channel_names")
                if (y.shape != (len(x),) or groups.shape != y.shape or x.ndim != 3
                        or x.shape[2] != round(self.window_sec * self.target_fs)
                        or not np.isin(groups, [subject_id(pid) for pid, _, _ in manifest]).all()):
                    raise ValueError("Misaligned CHB-MIT cache")
                return SignalBatch(x, signal_names=list(names)), y, groups

        X_parts, y_parts, g_parts = [], [], []
        sig_names = None
        for pid, _, edfs in manifest:
            for edf_path in edfs:
                intervals = annotations[edf_path]
                X_f, y_f = self._extract_file_windows(edf_path, intervals)
                if len(y_f) == 0:
                    continue
                if sig_names is None:
                    sig_names = (
                        list(self.channels)
                        if self.channels is not None
                        else [f"ch_{i}" for i in range(X_f.shape[1])]
                    )
                X_parts.append(X_f)
                y_parts.append(y_f)
                g_parts.append(np.full(len(y_f), subject_id(pid)))

        if not X_parts:
            raise ValueError(f"No valid EEG windows extracted from {self.root}.")

        X_all = np.concatenate(X_parts, axis=0).astype(np.float32, copy=False)
        y_all = np.concatenate(y_parts, axis=0).astype(int, copy=False)
        g_all = np.concatenate(g_parts, axis=0)

        if self.use_cache:
            write_cache(cache_path, meta_json, X=X_all, y=y_all, groups=g_all,
                        channel_names=np.array(sig_names))
        return SignalBatch(X_all, signal_names=sig_names), y_all, g_all
