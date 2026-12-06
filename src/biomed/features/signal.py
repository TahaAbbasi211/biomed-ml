"""Waveform extractor emitting SignalBatch tensors for sequence/CNN models."""
import numpy as np

from ..data import SignalBatch
from .base import BaseFeatureExtractor


class SignalWaveformFeatures(BaseFeatureExtractor):
    """Prepare 1D/multi-channel waveforms as a SignalBatch for deep models.

    Supports optional median baseline centering, per-group (patient/recording)
    median template residual channel, and sample-wise or training-fold-only
    channel standardization.
    """

    def __init__(self, signal_len=None, center="none",
                 include_group_residual=False, normalize="none"):
        if center not in ("none", "median"):
            raise ValueError(f"Unknown center mode '{center}'. Use 'none' or 'median'.")
        if normalize not in ("none", "sample", "fold"):
            raise ValueError(
                f"Unknown normalize mode '{normalize}'. Use 'none', 'sample', or 'fold'."
            )
        self.signal_len = signal_len
        self.center = center
        self.include_group_residual = bool(include_group_residual)
        self.normalize = normalize
        self.mean_ = None
        self.std_ = None
        self.n_channels_ = None

    @property
    def is_stateful(self):
        return self.normalize == "fold"

    def _channel_names(self, n_ch):
        if self.include_group_residual and n_ch % 2 == 0:
            base = n_ch // 2
            return [f"signal_ch{i}" for i in range(base)] + [
                f"signal_ch{i}_residual" for i in range(base)
            ]
        return [f"signal_ch{i}" for i in range(n_ch)]

    @property
    def feature_names(self):
        if self.n_channels_ is not None:
            return self._channel_names(self.n_channels_)
        return self._channel_names(2 if self.include_group_residual else 1)

    def _prepare_signals(self, X, groups=None):
        if isinstance(X, SignalBatch):
            sig = np.asarray(X.signals, dtype=np.float32)
        else:
            arr = np.asarray(X, dtype=np.float32)
            if arr.ndim == 2:
                sig = arr[:, None, :]
            elif arr.ndim == 3:
                sig = arr
            else:
                raise ValueError(f"Expected 2D or 3D signals, got {arr.ndim}D.")

        if self.signal_len is not None:
            sig = sig[:, :, :self.signal_len]

        if self.center == "median":
            sig = sig - np.median(sig, axis=-1, keepdims=True)

        if self.include_group_residual:
            g = np.zeros(len(sig), dtype=int) if groups is None else np.asarray(groups)
            resid = np.empty_like(sig)
            for rec in np.unique(g):
                m = g == rec
                tmpl = np.median(sig[m], axis=0, keepdims=True)
                resid[m] = sig[m] - tmpl
            sig = np.concatenate([sig, resid], axis=1)

        return sig.astype(np.float32, copy=False)

    def fit(self, X, y=None, groups=None):
        if self.normalize == "fold":
            sig = self._prepare_signals(X, groups)
            self.n_channels_ = int(sig.shape[1])
            self.mean_ = sig.mean(axis=(0, 2), keepdims=True).astype(np.float32)
            self.std_ = np.maximum(
                sig.std(axis=(0, 2), keepdims=True), 1e-6
            ).astype(np.float32)
        return self

    def transform(self, X, groups=None):
        sig = self._prepare_signals(X, groups)
        self.n_channels_ = int(sig.shape[1])
        if self.normalize == "sample":
            mu = sig.mean(axis=-1, keepdims=True)
            sd = np.maximum(sig.std(axis=-1, keepdims=True), 1e-6)
            sig = (sig - mu) / sd
        elif self.normalize == "fold":
            if self.mean_ is None or self.std_ is None:
                raise RuntimeError(
                    "SignalWaveformFeatures must be fitted before transform when normalize='fold'."
                )
            sig = (sig - self.mean_) / self.std_
        return SignalBatch(
            sig.astype(np.float32, copy=False),
            aux=None,
            signal_names=self._channel_names(sig.shape[1]),
        )
