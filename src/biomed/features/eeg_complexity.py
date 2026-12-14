import numpy as np
from scipy.signal import welch

from .base import BaseFeatureExtractor


class EEGComplexityFeatures(BaseFeatureExtractor):
    """Scale- and offset-invariant neurophysiological complexity features for EEG."""

    def __init__(self, fs=173.61, nperseg=128, n_subwindows=4):
        fs_val = float(fs)
        if not np.isfinite(fs_val) or fs_val <= 0:
            raise ValueError(f"fs must be positive and finite, got {fs!r}.")
        nperseg_val = int(nperseg)
        if nperseg_val < 2:
            raise ValueError(f"nperseg must be >= 2, got {nperseg!r}.")
        n_sub_val = int(n_subwindows)
        if n_sub_val < 2:
            raise ValueError(f"n_subwindows must be >= 2, got {n_subwindows!r}.")

        self.fs = fs_val
        self.nperseg = nperseg_val
        self.n_subwindows = n_sub_val

    @property
    def feature_names(self):
        return [
            "hjorth_mobility",
            "hjorth_complexity",
            "spectral_entropy",
            "sef95",
            "petrosian_fd",
            "subwin_std_cv",
            "crest_factor",
        ]

    def transform(self, X, groups=None):
        """Extract 7 EEG complexity features per segment."""
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array (n_samples, n_points), got {X_arr.ndim}D.")
        n = X_arr.shape[1]
        min_len = max(4, self.n_subwindows)
        if n < min_len:
            raise ValueError(
                f"Segment length must be >= {min_len} for EEGComplexityFeatures, got {n}."
            )
        if len(X_arr) == 0:
            return np.empty((0, len(self.feature_names)), dtype=float)

        eps = 1e-12

        # 1-2. Hjorth mobility and complexity (frequency & bandwidth invariance).
        d1 = np.diff(X_arr, axis=1)
        d2 = np.diff(d1, axis=1)
        var0 = np.var(X_arr, axis=1)
        var1 = np.var(d1, axis=1)
        var2 = np.var(d2, axis=1)
        mob = np.where(var0 > eps, np.sqrt(var1 / np.maximum(var0, eps)), 0.0)
        mob_d1 = np.where(var1 > eps, np.sqrt(var2 / np.maximum(var1, eps)), 0.0)
        comp = np.where(mob > eps, mob_d1 / np.maximum(mob, eps), 0.0)

        # 3-4. Normalized Shannon spectral entropy and 95% spectral edge frequency.
        seg = min(self.nperseg, n)
        freqs, psd = welch(X_arr, fs=self.fs, nperseg=seg, axis=-1)
        psd = np.maximum(psd, 0.0)
        psd_sum = psd.sum(axis=-1)
        valid = psd_sum > eps
        p = np.zeros_like(psd, dtype=float)
        if np.any(valid):
            p[valid] = psd[valid] / psd_sum[valid, None]

        ent = np.zeros(len(X_arr), dtype=float)
        if np.any(valid) and psd.shape[1] > 1:
            pv = p[valid]
            log_pv = np.where(pv > 0.0, np.log(np.maximum(pv, eps)), 0.0)
            ent_vals = -np.sum(np.where(pv > 0.0, pv * log_pv, 0.0), axis=-1) / np.log(
                psd.shape[1]
            )
            ent[valid] = np.clip(ent_vals, 0.0, 1.0)

        cdf = np.cumsum(p, axis=-1)
        sef_idx = np.argmax(cdf >= 0.95, axis=-1)
        sef95 = np.where(valid, freqs[sef_idx], 0.0)

        # 5. Petrosian fractal dimension (counts slope sign reversals).
        n_delta = np.sum(np.diff(np.sign(d1), axis=1) != 0, axis=1)
        log_n = np.log10(float(n))
        pfd = log_n / (log_n + np.log10(n / (n + 0.4 * n_delta)))

        # 6. Sub-window amplitude non-stationarity (coefficient of variation of sub-window std).
        k = self.n_subwindows
        usable = (n // k) * k
        sub = X_arr[:, :usable].reshape(len(X_arr), k, usable // k)
        sub_stds = sub.std(axis=-1)
        mean_std = sub_stds.mean(axis=-1)
        subwin_std_cv = np.where(
            mean_std > eps,
            sub_stds.std(axis=-1) / np.maximum(mean_std, eps),
            0.0,
        )

        # 7. Crest factor of centered segment (peak amplitude vs RMS).
        centered = X_arr - X_arr.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(centered ** 2, axis=1))
        crest = np.where(
            rms > eps,
            np.max(np.abs(centered), axis=1) / np.maximum(rms, eps),
            0.0,
        )

        return np.column_stack([mob, comp, ent, sef95, pfd, subwin_std_cv, crest])
