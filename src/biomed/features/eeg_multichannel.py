"""Per-window feature extractor for multi-channel scalp EEG."""
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch

from ..data import SignalBatch
from .base import BaseFeatureExtractor

CHANNEL_FEATURES = (
    "log_rms",
    "log_line_length",
    "hjorth_mobility",
    "hjorth_complexity",
    "spectral_entropy",
    "sef95",
    "delta_rel",
    "theta_rel",
    "alpha_rel",
    "beta_rel",
    "gamma_rel",
    "crest_factor",
)
AGG_STATS = ("mean", "std", "q90", "max")
SPATIAL_FEATURES = (
    "spatial_rms_ratio",
    "spatial_ll_ratio",
    "mean_abs_corr",
    "q90_abs_corr",
)
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}


class MultiChannelEEGFeatures(BaseFeatureExtractor):
    """Extract 52 spatial-spectral features from multi-channel EEG windows."""

    def __init__(self, fs=128.0, nperseg=128):
        fs_val = float(fs)
        if not np.isfinite(fs_val) or fs_val <= 0:
            raise ValueError(f"fs must be positive and finite, got {fs!r}.")
        nperseg_val = int(nperseg)
        if nperseg_val < 4:
            raise ValueError(f"nperseg must be >= 4, got {nperseg!r}.")
        self.fs = fs_val
        self.nperseg = nperseg_val

    @property
    def feature_names(self):
        names = [f"{feat}_{stat}" for feat in CHANNEL_FEATURES for stat in AGG_STATS]
        names.extend(SPATIAL_FEATURES)
        return names

    def _transform_chunk(self, sig):
        """Extract features for a 3D chunk `(B, C, T)` float64 array."""
        eps = 1e-12
        B, C, T = sig.shape

        centered = sig - sig.mean(axis=-1, keepdims=True)
        rms = np.sqrt(np.mean(sig ** 2, axis=-1))
        log_rms = np.log1p(rms)

        d1 = np.diff(sig, axis=-1)
        d2 = np.diff(d1, axis=-1)
        ll = np.sum(np.abs(d1), axis=-1) / float(T)
        log_ll = np.log1p(ll)

        var0 = np.var(sig, axis=-1)
        var1 = np.var(d1, axis=-1)
        var2 = np.var(d2, axis=-1)
        mob = np.where(var0 > eps, np.sqrt(var1 / np.maximum(var0, eps)), 0.0)
        mob_d1 = np.where(var1 > eps, np.sqrt(var2 / np.maximum(var1, eps)), 0.0)
        comp = np.where(mob > eps, mob_d1 / np.maximum(mob, eps), 0.0)

        seg = min(self.nperseg, T)
        freqs, psd = welch(sig, fs=self.fs, nperseg=seg, axis=-1)
        psd = np.maximum(psd, 0.0)
        psd_sum = psd.sum(axis=-1)
        valid_sum = psd_sum > eps
        p = np.zeros_like(psd, dtype=float)
        if np.any(valid_sum):
            p[valid_sum] = psd[valid_sum] / psd_sum[valid_sum, None]

        ent = np.zeros((B, C), dtype=float)
        if np.any(valid_sum) and psd.shape[-1] > 1:
            pv = p[valid_sum]
            log_pv = np.where(pv > 0.0, np.log(np.maximum(pv, eps)), 0.0)
            ent_vals = -np.sum(np.where(pv > 0.0, pv * log_pv, 0.0), axis=-1) / np.log(
                psd.shape[-1]
            )
            ent[valid_sum] = np.clip(ent_vals, 0.0, 1.0)

        cdf = np.cumsum(p, axis=-1)
        sef_idx = np.argmax(cdf >= 0.95, axis=-1)
        sef95 = np.where(valid_sum, freqs[sef_idx], 0.0)

        total_pow = trapezoid(psd, freqs, axis=-1)
        valid_pow = total_pow > eps
        band_feats = []
        for lo, hi in BANDS.values():
            mask = (freqs >= lo) & (freqs < hi)
            if np.any(mask):
                bp = trapezoid(psd[..., mask], freqs[mask], axis=-1)
                rel = np.where(valid_pow, bp / np.maximum(total_pow, eps), 0.0)
            else:
                rel = np.zeros((B, C), dtype=float)
            band_feats.append(rel)

        rms_c = np.sqrt(np.mean(centered ** 2, axis=-1))
        crest = np.where(
            rms_c > eps,
            np.max(np.abs(centered), axis=-1) / np.maximum(rms_c, eps),
            0.0,
        )

        per_ch = [
            log_rms, log_ll, mob, comp, ent, sef95,
            band_feats[0], band_feats[1], band_feats[2], band_feats[3], band_feats[4],
            crest,
        ]
        cols = []
        for arr in per_ch:
            cols.append(arr.mean(axis=1))
            cols.append(arr.std(axis=1))
            cols.append(np.quantile(arr, 0.9, axis=1))
            cols.append(arr.max(axis=1))

        med_rms = np.median(rms, axis=1)
        spatial_rms_ratio = np.where(
            med_rms > eps, rms.max(axis=1) / np.maximum(med_rms, eps), 0.0
        )
        med_ll = np.median(ll, axis=1)
        spatial_ll_ratio = np.where(
            med_ll > eps, ll.max(axis=1) / np.maximum(med_ll, eps), 0.0
        )

        if C >= 2:
            norm = np.sqrt(np.sum(centered ** 2, axis=-1))
            unit = np.where(
                norm[:, :, None] > eps,
                centered / np.maximum(norm[:, :, None], eps),
                0.0,
            )
            corr = np.einsum("nct,ndt->ncd", unit, unit)
            triu_i, triu_j = np.triu_indices(C, k=1)
            off_abs = np.abs(corr[:, triu_i, triu_j])
            mean_abs_corr = off_abs.mean(axis=1)
            q90_abs_corr = np.quantile(off_abs, 0.9, axis=1)
        else:
            mean_abs_corr = np.zeros(B, dtype=float)
            q90_abs_corr = np.zeros(B, dtype=float)

        cols.extend([spatial_rms_ratio, spatial_ll_ratio, mean_abs_corr, q90_abs_corr])
        return np.column_stack(cols)

    def transform(self, X, groups=None):
        """Transform a SignalBatch, 3D `(N, C, T)`, or 2D `(N, T)` array into 52 features."""
        if isinstance(X, SignalBatch):
            sig = np.asarray(X.signals)
        else:
            arr = np.asarray(X)
            if arr.ndim == 2:
                sig = arr[:, None, :]
            elif arr.ndim == 3:
                sig = arr
            else:
                raise ValueError(f"Expected SignalBatch, 2D, or 3D array, got {arr.ndim}D.")

        if sig.shape[2] < 4:
            raise ValueError(
                f"Segment length must be >= 4 for MultiChannelEEGFeatures, got {sig.shape[2]}."
            )
        if len(sig) == 0:
            return np.empty((0, len(self.feature_names)), dtype=float)

        # Cast only the current batch, even for large float32 memory maps.
        result = np.empty((len(sig), len(self.feature_names)), dtype=np.float64)
        chunk_size = 64
        for start in range(0, len(sig), chunk_size):
            block = sig[start:start + chunk_size].astype(np.float64, copy=False)
            result[start:start + len(block)] = self._transform_chunk(block)
        return result
