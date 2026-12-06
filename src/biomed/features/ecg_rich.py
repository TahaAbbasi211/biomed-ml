"""Extended ECG rhythm-context and patient-template morphology features."""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from ..data import SignalBatch
from .base import BaseFeatureExtractor
from .ecg_beat import ECGBeatFeatures

RHYTHM_BASE_NAMES = [
    "prev_rr",
    "next_rr",
    "rr_ratio",
    "prev_rr_rel",
    "next_rr_rel",
]
RHYTHM_LOCAL_NAMES = [
    "rr_jump_local",
    "rr_comp_pause",
    "prev_rr_local_rel",
    "next_rr_local_rel",
    "prev_rr_local_z",
    "prev_rr_step",
    "next_rr_step",
    "rr_local_cv",
    "rr_asym",
    "rr_drop_local",
]
TEMPLATE_NAMES = [
    "tmpl_l2",
    "tmpl_max_diff",
    "tmpl_corr",
    "p_diff_l2",
    "p_corr",
    "p_energy",
    "qrs_diff_l2",
    "qrs_corr",
    "stt_diff_l2",
    "stt_corr",
    "p2p_rel",
    "amp_r_rel",
    "energy_rel",
    "width_rel",
]


def _unpack_beats_and_rr(X, beat_len):
    if isinstance(X, SignalBatch):
        if X.aux is None or X.aux.shape[1] < 2:
            raise ValueError(
                "ECG features require SignalBatch.aux with [prev_rr, next_rr]."
            )
        beats = np.asarray(X.signals[:, 0, :beat_len], dtype=float)
        rr = np.asarray(X.aux[:, :2], dtype=float)
    else:
        arr = np.asarray(X, dtype=float)
        beats = arr[:, :beat_len]
        rr = arr[:, beat_len:beat_len + 2]
    return beats, rr


def _corr_to_template(segment, tmpl):
    s0 = segment - segment.mean(axis=1, keepdims=True)
    t0 = tmpl - tmpl.mean()
    num = (s0 * t0[None, :]).sum(axis=1)
    den = np.sqrt((s0 ** 2).sum(axis=1) * (t0 ** 2).sum()) + 1e-8
    return num / den


class ECGRhythmFeatures(BaseFeatureExtractor):
    """15 R-R rhythm-context and prematurity features computed per record."""

    def __init__(self, beat_len=200, local_window=11):
        self.beat_len = beat_len
        self.local_window = local_window

    @property
    def feature_names(self):
        return list(RHYTHM_BASE_NAMES) + list(RHYTHM_LOCAL_NAMES)

    def transform(self, X, groups=None):
        if isinstance(X, SignalBatch):
            if X.aux is None or X.aux.shape[1] < 2:
                raise ValueError(
                    "ECGRhythmFeatures requires SignalBatch.aux with [prev_rr, next_rr]."
                )
            rr = np.asarray(X.aux[:, :2], dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            rr = arr[:, self.beat_len:self.beat_len + 2]

        n = len(rr)
        g = np.zeros(n, dtype=int) if groups is None else np.asarray(groups)
        out = np.zeros((n, len(self.feature_names)), dtype=float)

        for rec in np.unique(g):
            idx = np.where(g == rec)[0]
            pr = rr[idx, 0]
            nr = rr[idx, 1]
            m = len(idx)

            med_rr = float(np.median(pr))
            win = max(1, min(int(self.local_window), m))
            local_rr = median_filter(pr, size=win, mode="nearest")
            local_mean = uniform_filter1d(pr, size=win, mode="nearest")
            local_var = np.maximum(
                uniform_filter1d((pr - local_mean) ** 2, size=win, mode="nearest"),
                0.0,
            )
            local_std = np.sqrt(local_var)
            prev2 = np.concatenate([[pr[0]], pr[:-1]])
            next2 = np.concatenate([nr[1:], [nr[-1]]])

            s_nr = np.where(nr == 0, 1e-8, nr)
            s_med = 1e-8 if med_rr == 0 else med_rr
            s_loc = np.where(local_rr == 0, 1e-8, local_rr)
            s_p2 = np.where(prev2 == 0, 1e-8, prev2)
            s_n2 = np.where(next2 == 0, 1e-8, next2)

            out[idx] = np.column_stack([
                pr,
                nr,
                pr / s_nr,
                pr / s_med,
                nr / s_med,
                (nr - pr) / s_loc,
                (pr + nr) / (2.0 * s_loc),
                pr / s_loc,
                nr / s_loc,
                (pr - local_rr) / (local_std + 1.0),
                pr / s_p2,
                nr / s_n2,
                local_std / s_loc,
                (nr - pr) / (nr + pr + 1e-8),
                (pr - prev2) / s_loc,
            ])

        return out


class ECGBeatRichFeatures(BaseFeatureExtractor):
    """90 physiological ECG features combining base beat, local rhythm, and
    patient-median-template morphology features (including P/QRS/ST-T regions).
    """

    def __init__(self, beat_len=200, r_index=90, width_half=40, shape_step=5,
                 local_window=11, n_resid_samples=9):
        self.beat_len = beat_len
        self.r_index = r_index
        self.width_half = width_half
        self.shape_step = shape_step
        self.local_window = local_window
        self.n_resid_samples = n_resid_samples
        self._base = ECGBeatFeatures(
            beat_len=beat_len,
            r_index=r_index,
            width_half=width_half,
            shape_step=shape_step,
        )
        self._rhythm = ECGRhythmFeatures(
            beat_len=beat_len,
            local_window=local_window,
        )

    @property
    def feature_names(self):
        return (
            self._base.feature_names
            + list(RHYTHM_LOCAL_NAMES)
            + list(TEMPLATE_NAMES)
            + [f"resid_{i}" for i in range(self.n_resid_samples)]
        )

    def transform(self, X, groups=None):
        beats, _ = _unpack_beats_and_rr(X, self.beat_len)
        n = len(beats)
        g = np.zeros(n, dtype=int) if groups is None else np.asarray(groups)

        base = self._base.transform(X, g)
        rhythm_extra = self._rhythm.transform(X, g)[:, len(RHYTHM_BASE_NAMES):]

        base_names = self._base.feature_names
        p2p = base[:, base_names.index("p2p")]
        amp_r = base[:, base_names.index("amp_r")]
        energy = base[:, base_names.index("energy")]
        width = base[:, base_names.index("width")]

        centered = beats - np.median(beats, axis=1, keepdims=True)
        p_end = max(1, int(round(65 * self.beat_len / 200)))
        qrs_end = min(
            self.beat_len - 1,
            max(p_end + 1, int(round(115 * self.beat_len / 200))),
        )
        margin = max(0, self.beat_len // 20)
        resid_idx = np.linspace(
            margin, max(margin, self.beat_len - margin),
            self.n_resid_samples, dtype=int,
        )

        tmpl_feats = np.zeros(
            (n, len(TEMPLATE_NAMES) + self.n_resid_samples), dtype=float
        )
        for rec in np.unique(g):
            idx = np.where(g == rec)[0]
            br = centered[idx]
            tmpl = np.median(br, axis=0)
            tmpl_p2p = float(tmpl.max() - tmpl.min()) + 1e-8
            diff = br - tmpl[None, :]

            l2_all = np.sqrt((diff ** 2).mean(axis=1)) / tmpl_p2p
            max_diff = np.abs(diff).max(axis=1) / tmpl_p2p
            corr_all = _corr_to_template(br, tmpl)

            p_diff = np.sqrt((diff[:, :p_end] ** 2).mean(axis=1)) / tmpl_p2p
            p_corr = _corr_to_template(br[:, :p_end], tmpl[:p_end])
            p_energy = np.sqrt((br[:, :p_end] ** 2).mean(axis=1)) / tmpl_p2p

            qrs_diff = np.sqrt((diff[:, p_end:qrs_end] ** 2).mean(axis=1)) / tmpl_p2p
            qrs_corr = _corr_to_template(br[:, p_end:qrs_end], tmpl[p_end:qrs_end])

            stt_diff = np.sqrt((diff[:, qrs_end:] ** 2).mean(axis=1)) / tmpl_p2p
            stt_corr = _corr_to_template(br[:, qrs_end:], tmpl[qrs_end:])

            med_p2p = float(np.median(p2p[idx])) + 1e-8
            med_ar = float(np.median(np.abs(amp_r[idx]))) + 1e-8
            med_en = float(np.median(energy[idx])) + 1e-8
            med_w = float(np.median(width[idx])) + 1e-8

            tmpl_feats[idx] = np.column_stack([
                l2_all,
                max_diff,
                corr_all,
                p_diff,
                p_corr,
                p_energy,
                qrs_diff,
                qrs_corr,
                stt_diff,
                stt_corr,
                p2p[idx] / med_p2p,
                amp_r[idx] / med_ar,
                energy[idx] / med_en,
                width[idx] / med_w,
                diff[:, resid_idx] / tmpl_p2p,
            ])

        return np.hstack([base, rhythm_extra, tmpl_feats])
