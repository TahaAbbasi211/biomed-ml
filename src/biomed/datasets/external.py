"""Strict adapters for the versioned Siena and INCART external pilot only."""
from datetime import datetime
import hashlib
from pathlib import Path
import re

import numpy as np
from scipy.signal import firwin, lfilter
import wfdb

from .chbmit import COMMON_18_CHANNELS, _edf_layout, _physical
from .mitbih import AAMI_MAP, LABEL_OF

INVENTORIES = {
    "inc": "73464e360b982c521c144c67dff4899a09a5caf2110c6d98be6115c0d79120e7",
    "siena": "855450dd7c7b1ea40c042a195eff8385994e6718b1c4c17951498ada78d5e568",
}
SIENA = ("PN00-4", "PN05-4", "PN06-5", "PN12-3")
PATIENT_FILE = "files-patients-diagnoses.txt"
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
ELECTRODES = sorted({name for pair in COMMON_18_CHANNELS for name in pair.split("-")})


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(root, key):
    """Pin upstream checksums independently of the files being validated."""
    path = root / (key + "_SHA256SUMS.txt")
    if digest(path) != INVENTORIES[key]:
        raise ValueError("Unverified PhysioNet inventory")
    return {name: sha for sha, name in (line.split() for line in path.read_text().splitlines())}


def verify(root, checks, names):
    for name in names:
        if digest(root / name) != checks[name]:
            raise ValueError(f"Unverified external input {name}")


def holters(text):
    """One excerpt per source, with the original 75-record partition checked."""
    rows = re.findall(r"^patient (\d+)\r?\n(I\d{2}(?: I\d{2})*)[ \t]*\r?$", text, re.M)
    if ([int(i) for i, _ in rows] != list(range(1, 33))
            or [r for _, line in rows for r in line.split()] != [f"I{i:02}" for i in range(1, 76)]):
        raise ValueError("Incomplete or ambiguous INCART patient map")
    return {line.split()[0]: int(i) for i, line in rows}


def siena_files(record):
    if record not in SIENA:
        raise ValueError("Outside locked Siena cohort")
    case = record[:4]
    return [f"{case}/{record}.edf", f"{case}/Seizures-list-{case}.txt"]


def verified_cohort(root, eeg):
    key = "siena" if eeg else "inc"
    checks = inventory(root, key)
    folder = root / key
    if eeg:
        cohort = {r: "siena_" + r[:4] for r in SIENA}
        names = [name for r in cohort for name in siena_files(r)]
    else:
        verify(folder, checks, [PATIENT_FILE])
        cohort = {r: f"incart_{i}" for r, i in holters((folder / PATIENT_FILE).read_text()).items()}
        names = [r + ext for r in cohort for ext in (".hea", ".dat", ".atr")]
    verify(folder, checks, names)
    return cohort


def montage(labels, text):
    """Require unique EEG electrodes, matching the published channel numbers."""
    entries = re.findall(r"^Channel (\d+):[ \t]*(\S+)", text, re.M)
    listed = {int(i): v.upper() for i, v in entries}
    if len(listed) != len(entries):
        raise ValueError("Duplicate channel number in Siena annotation")
    mapping = {}
    for i, label in enumerate(labels, 1):
        name = label.strip().upper()
        if not name.startswith("EEG "):
            continue
        token = name[4:].strip()
        canonical = ALIASES.get(token, token)
        if canonical not in ELECTRODES:
            continue
        special = (i, token, listed.get(i)) == (5, "O1", "1")
        if canonical in mapping or (listed.get(i) != token and not special):
            raise ValueError("Duplicate or unverified Siena electrode")
        mapping[canonical] = name
    if set(mapping) != set(ELECTRODES):
        raise ValueError("Incomplete 18-derivation montage")
    return [mapping[name] for name in ELECTRODES]


def _seconds(value):
    t = datetime.strptime(value.strip(), "%H.%M.%S")
    return t.hour * 3600 + t.minute * 60 + t.second


def siena_clock(record, text, start, duration):
    """Keep the common complete windows and reject ambiguous or censored events."""
    if (record not in SIENA or not text or text.splitlines()[0].strip() != record[:4]
            or re.findall(r"^Data Sampling Rate:[ \t]*(.*?)\s*$", text, re.M) != ["512 Hz"]):
        raise ValueError("Unexpected Siena case or frequency")
    blocks = re.split(r"(?im)^file name:\s*", text)[1:]
    selected = [b for b in blocks if b.splitlines()[0].strip() == record + ".edf"]
    if len(selected) != 1:
        raise ValueError("Expected one annotation block for the selected file")

    def clock(field):
        times = re.findall(rf"^{field} time:[ \t]*(\S+)", selected[0], re.M)
        if len(times) != 1:
            raise ValueError("Ambiguous seizure clock")
        return _seconds(times[0])

    origin = _seconds(start)
    seconds = (clock("Registration end") - origin) % 86400
    trim = duration - seconds
    if clock("Registration start") != origin or trim != (0 if record == "PN12-3" else 20):
        raise ValueError("EDF and registration clocks disagree")
    coverage = seconds - seconds % 4
    a, b = [(clock("Seizure " + field) - origin) % 86400 for field in ("start", "end")]
    if not 0 <= a < b <= coverage:
        raise ValueError("Seizure outside complete exposure")
    return coverage, ((a * 256, b * 256),), trim


def siena_blocks(raw, layout, seconds):
    """Convert calibrated referential channels to bipolar uV and decimate causally."""
    indices = np.array([[ELECTRODES.index(t) for t in pair.split("-")] for pair in COMMON_18_CHANNELS])
    taps = firwin(63, 100, fs=512, window=("kaiser", 7.5))
    state = np.zeros((len(indices), len(taps) - 1))
    for start in range(0, seconds, 32):
        chunk = raw[start:min(start + 32, seconds)]
        volts = np.stack([_physical(chunk, spec) for spec in layout])
        bipolar = volts[indices[:, 0]] - volts[indices[:, 1]]
        filtered, state = lfilter(taps, [1.], bipolar, axis=1, zi=state)
        yield filtered[:, 1::2]


def siena_record(folder, record):
    """Read one verified contiguous EDF. Seizure times never control the samples."""
    edf, info = [folder / k for k in siena_files(record)]
    text = info.read_text(encoding="latin1")
    with edf.open("rb") as f:
        fixed = f.read(256)
        n = int(fixed[252:256])
        if not 1 <= n <= 64 or float(fixed[244:252]) != 1:
            raise ValueError("Expected one-second EDF blocks")
        labels = [f.read(16).decode("ascii").strip() for _ in range(n)]
    names = montage(labels, text)
    raw, fs, actual, layout = _edf_layout(edf, names, strict=True)
    if fs != 512 or actual != names or any(spec[-1] != "uV" for spec in layout):
        raise ValueError("Unexpected Siena frequency, order or scale")
    seconds, events, trim = siena_clock(record, text, fixed[176:184].decode(), len(raw))
    return siena_blocks(raw, layout, seconds), events, dict(
        seconds=seconds, end_difference_s=trim, incomplete_tail_s=len(raw) - seconds - trim)


def interpolate_ii(values):
    """257 to 360 Hz at the original origin. No extrapolation or global scaling."""
    x = np.asarray(values)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Invalid lead II signal")
    grid = np.arange((len(x) - 1) * 360 // 257 + 1)
    return np.interp(grid * 257 / 360, np.arange(len(x)), x)


def incart_signal(path, subject):
    """Use physical II as an explicit proxy for the source MLII channel."""
    r = wfdb.read_record(str(path), layout="uniform")
    ids = [s for s in r.comments if s.lower().startswith("patient ")]
    if (not re.fullmatch(r"incart_([1-9]|[12]\d|3[0-2])", subject)
            or ids != ["patient " + subject.removeprefix("incart_")] or r.fs != 257
            or r.sig_name.count("II") != 1 or r.units[r.sig_name.index("II")] != "mV"
            or r.p_signal.shape != (462600, 12)):
        raise ValueError("Invalid INCART patient, signal or lead")
    return interpolate_ii(r.p_signal[:, r.sig_name.index("II")])


def incart_references(path):
    """Translate beat times only for scoring. Preserve unmapped beats as out of scope."""
    ann = wfdb.read_annotations(str(path), annotator="atr")
    times, labels, excluded = [], [], {}
    pre_start = []
    for i, (sample, symbol) in enumerate(zip(ann.sample, ann.symbol, strict=True)):
        if i == 0 and sample < 0:
            pre_start.append((int(sample), symbol))
            continue
        if not 0 <= sample < 462600:
            raise ValueError("Annotation outside recording")
        if symbol in ("+", "~", "|", "[", "]", "!"):
            continue
        if symbol not in AAMI_MAP and symbol not in ("n", "B", "r"):
            raise ValueError(f"Unreviewed annotation symbol {symbol!r}")
        label = LABEL_OF.get(AAMI_MAP.get(symbol), -2)
        if label == -2:
            excluded[symbol] = excluded.get(symbol, 0) + 1
        times.append((int(sample) * 360 + 128) // 257)
        labels.append(label)
    expected = {"I35": (-15, "V"), "I44": (-10, "V"), "I57": (-8, "N"),
                "I72": (-12, "N"), "I74": (-14, "N")}
    key = Path(path).name
    if pre_start != ([expected[key]] if key in expected else []):
        raise ValueError("Unexpected pre-start reference")
    if not labels or np.any(np.diff(times) <= 0):
        raise ValueError("Missing or repeated reference beat")
    return np.asarray(times), np.asarray(labels), excluded, [v for _, v in pre_start]
