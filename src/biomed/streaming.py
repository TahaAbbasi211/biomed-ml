"""Forward-only EEG and ECG processors. All clocks count original input samples.

Use one instance per live source. Reset explicitly at every gap or recording
change. A frame's exclusive available_at is the first sample it did not use.
Callers must also account for their transport, buffering and processing time.
"""
from collections import deque
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.signal import butter, firwin, lfilter, sosfilt, sosfilt_zi

from .datasets.chbmit import COMMON_18_CHANNELS
from .features.eeg_multichannel import MultiChannelEEGFeatures


@dataclass(frozen=True)
class Frame:
    schema: str
    record: str
    anchor: int
    available_at: int
    features: np.ndarray
    warmup: bool


def _position(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Expected a nonnegative integer sample offset")
    return int(value)


class _Stream:
    """Reject missing blocks, repeated samples and accidental cross-record carry."""
    def reset(self, record, start=0):
        if not isinstance(record, str) or not record.strip():
            raise ValueError("Expected a recording identifier")
        self.origin = self.next_sample = _position(start)
        self.record = record
        self._zi = None
        self._clear()

    def _accept(self, record, start, samples):
        if record != self.record or _position(start) != self.next_sample:
            raise ValueError("Record change or discontinuity. Reset before continuing.")
        x = np.asarray(samples, dtype=np.float64)
        if (x.ndim != 2 or x.shape[0] != self.channels or not x.shape[1]
                or not np.isfinite(x).all()):
            raise ValueError("Expected finite nonempty channels by samples")
        if self._zi is None:
            self._zi = sosfilt_zi(self._sos)[:, None, :] * x[None, :, :1]
        filtered, self._zi = sosfilt(self._sos, x, axis=-1, zi=self._zi)
        self.next_sample += x.shape[1]
        return filtered


class EEGStream(_Stream):
    """CHB-MIT 256 Hz uV to trailing four-second frames at 128 Hz.

    The causal FIR has a 31-input-sample group delay. No clock correction,
    lookahead, guard labels, per-file statistics or end padding are applied.
    """
    schema = "chbmit-causal-v1"
    channels = len(COMMON_18_CHANNELS)
    fs = 256
    width = 1024

    def __init__(self, record, *, fs, channels, unit):
        if fs != self.fs or tuple(channels) != COMMON_18_CHANNELS or unit != "uV":
            raise ValueError("Expected the ordered 18-channel CHB-MIT montage at 256 Hz in uV")
        self._sos = butter(3, [0.5, 40], btype="bandpass", fs=fs, output="sos")
        self._fir = firwin(63, 52, fs=fs, window=("kaiser", 7.5))
        self.extractor = MultiChannelEEGFeatures(fs=128)
        self.reset(record)

    def _clear(self):
        self._fir_state = np.zeros((self.channels, len(self._fir) - 1))
        self._pending = np.empty((self.channels, 0))
        self._window_start = self.origin

    def push(self, record, start, samples):
        """Return all newly complete frames. Keep less than one window of history."""
        filtered = self._accept(record, start, samples)
        low, self._fir_state = lfilter(self._fir, [1.], filtered, axis=-1, zi=self._fir_state)
        phase = 1 - ((int(start) - self.origin) % 2)
        buf = np.concatenate((self._pending, low[:, phase::2]), axis=1)
        n = buf.shape[1] // 512
        self._pending = buf[:, n * 512:].copy()
        if not n:
            return []
        windows = buf[:, :n * 512].reshape(self.channels, n, 512).transpose(1, 0, 2)
        features = self.extractor.transform(windows)
        frames = []
        for row in features:
            a = self._window_start
            self._window_start += self.width
            frames.append(Frame(self.schema, record, a, self._window_start, row.copy(),
                                a == self.origin))
        return frames


class ECGStream(_Stream):
    """Single MLII 360 Hz mV candidate detector and past-only beat descriptors.

    Detect a local maximum of fast QRS energy above a slow adaptive baseline.
    Locate the largest absolute wideband deflection in the trailing 180 ms.
    No annotations, next RR, post-anchor waveform or retrospective searchback.
    """
    schema = "mitbih-causal-v1"
    fs = 360
    channels = 1
    lookback = 65
    pre = 90
    refractory = 83
    energy_multiplier = 3.0
    feature_names = ("previous_rr_s", "prior_rr_median_s", "rr_history_count",
                     "anchor_mv", "range_mv", "rms_mv", "max_slope_mv_per_sample")

    def __init__(self, record, *, fs, lead, unit):
        if fs != self.fs or lead != "MLII" or unit != "mV":
            raise ValueError("Expected MLII at 360 Hz in mV")
        self._sos = butter(3, [0.5, 40], btype="bandpass", fs=fs, output="sos")
        self._qrs = butter(2, [5, 18], btype="bandpass", fs=fs, output="sos")
        self.reset(record)

    def _clear(self):
        self._qzi = np.zeros((len(self._qrs), 2))
        self._fast = self._slow = np.zeros(1)
        self._previous = np.zeros(2)
        self._history = np.empty(0)
        self._last = None
        self._rr = deque(maxlen=8)

    def push(self, record, start, samples):
        """Emit candidates at confirmation time, with an earlier estimated anchor."""
        x = self._accept(record, start, samples)[0]
        qrs, self._qzi = sosfilt(self._qrs, x, zi=self._qzi)
        power = qrs * qrs
        fast, self._fast = lfilter([.06], [1., -.94], power, zi=self._fast)
        slow, self._slow = lfilter([.002], [1., -.998], power, zi=self._slow)
        energy = np.concatenate((self._previous, fast))
        self._previous = energy[-2:].copy()
        peaks = np.flatnonzero((energy[:-2] < energy[1:-1]) & (energy[1:-1] >= energy[2:])
                               & (energy[1:-1] > np.maximum(.001, self.energy_multiplier * slow)))
        history = np.concatenate((self._history, x))
        offset = int(start) - len(self._history)
        self._history = history[-(self.pre + self.lookback):].copy()
        frames = []
        for i in peaks:
            end = int(start) + int(i) + 1
            if end - self.origin < self.pre + self.lookback:
                continue
            left = end - offset - self.lookback
            idx = left + int(np.argmax(np.abs(history[left:end - offset])))
            anchor = offset + idx
            if self._last is not None and anchor - self._last < self.refractory:
                continue
            wave = history[idx - self.pre:idx + 1]
            rr = (anchor - self._last) / self.fs if self._last is not None else 0.
            median = np.median(self._rr) if self._rr else 0.
            features = np.array([rr, median, len(self._rr), wave[-1], np.ptp(wave),
                                 np.sqrt(np.mean(wave ** 2)), np.max(np.abs(np.diff(wave)))])
            features = self._describe(features, wave)
            frames.append(Frame(self.schema, record, anchor, end, features, not self._rr))
            if self._last is not None:
                self._rr.append(rr)
            self._last = anchor
        return frames

    def _describe(self, features, wave):
        """Allow causal descriptors access only to the 91 samples through the anchor."""
        return features
