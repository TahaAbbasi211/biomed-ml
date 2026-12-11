"""Extended ECG rhythm-context and patient-template morphology features."""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from ..data import SignalBatch
from .base import BaseFeatureExtractor
from .ecg_beat import ECGBeatFeatures, MORPH_NAMES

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
CROSS_LEAD_NAMES = [
    "xlead_corr",
    "xlead_p_corr",
    "xlead_qrs_corr",
    "xlead_p_amp_ratio",
    "xlead_p2p_ratio",
    "xlead_resid_corr",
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


def _unpack_dual_beats_and_rr(X, beat_len):
    if isinstance(X, SignalBatch):
        if X.n_channels < 2:
            raise ValueError(
                f"ECGBeatDualRichFeatures requires >=2 signal channels, got {X.n_channels}."
            )
        if X.aux is None or X.aux.shape[1] < 2:
            raise ValueError(
                "ECGBeatDualRichFeatures requires SignalBatch.aux with [prev_rr, next_rr]."
            )
        beats1 = np.asarray(X.signals[:, 0, :beat_len], dtype=float)
        beats2 = np.asarray(X.signals[:, 1, :beat_len], dtype=float)
        rr = np.asarray(X.aux[:, :2], dtype=float)
    else:
        arr = np.asarray(X, dtype=float)
        expected = 2 * beat_len + 2
        if arr.ndim != 2 or arr.shape[1] < expected:
            got = arr.shape[1] if arr.ndim == 2 else arr.ndim
            raise ValueError(
                f"ECGBeatDualRichFeatures requires at least {expected} columns "
                f"(2 x {beat_len}-sample leads + 2 R-R), got {got}."
            )
        beats1 = arr[:, :beat_len]
        beats2 = arr[:, beat_len:2 * beat_len]
        rr = arr[:, 2 * beat_len:2 * beat_len + 2]
    return beats1, beats2, rr


def _corr_to_template(segment, tmpl):
    s0 = segment - segment.mean(axis=1, keepdims=True)
    t0 = tmpl - tmpl.mean()
    num = (s0 * t0[None, :]).sum(axis=1)
    den = np.sqrt((s0 ** 2).sum(axis=1) * (t0 ** 2).sum()) + 1e-8
    return num / den


def _corr_pairwise(a, b):
    a0 = a - a.mean(axis=1, keepdims=True)
    b0 = b - b.mean(axis=1, keepdims=True)
    num = (a0 * b0).sum(axis=1)
    den = np.sqrt((a0 ** 2).sum(axis=1) * (b0 ** 2).sum(axis=1)) + 1e-8
    return num / den


def _compute_template_features(beats, g, p2p, amp_r, energy, width, beat_len,
                               n_resid_samples):
    """Per-record median template & P/QRS/ST-T features for one lead."""
    n = len(beats)
    p_end = max(1, int(round(65 * beat_len / 200)))
    qrs_end = min(
        beat_len - 1,
        max(p_end + 1, int(round(115 * beat_len / 200))),
    )
    margin = max(0, beat_len // 20)
    resid_idx = np.linspace(
        margin, max(margin, beat_len - margin), n_resid_samples, dtype=int,
    )

    tmpl_feats = np.zeros(
        (n, len(TEMPLATE_NAMES) + n_resid_samples), dtype=float
    )
    for rec in np.unique(g):
        idx = np.where(g == rec)[0]
        br = beats[idx] - np.median(beats[idx], axis=1, keepdims=True)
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
    return tmpl_feats


def _compute_cross_lead_features(beats1, beats2, g, p2p1, p2p2, p_energy1,
                                 p_energy2, beat_len):
    """Per-record cross-lead correlation and amplitude ratio features."""
    n = len(beats1)
    p_end = max(1, int(round(65 * beat_len / 200)))
    qrs_end = min(
        beat_len - 1,
        max(p_end + 1, int(round(115 * beat_len / 200))),
    )
    cross = np.zeros((n, len(CROSS_LEAD_NAMES)), dtype=float)
    cross[:, 3] = p_energy2 / (p_energy1 + 1e-8)
    cross[:, 4] = p2p2 / (p2p1 + 1e-8)

    for rec in np.unique(g):
        idx = np.where(g == rec)[0]
        br1 = beats1[idx] - np.median(beats1[idx], axis=1, keepdims=True)
        br2 = beats2[idx] - np.median(beats2[idx], axis=1, keepdims=True)
        t1 = np.median(br1, axis=0)
        t2 = np.median(br2, axis=0)
        d1 = (br1 - t1[None, :]) / (float(t1.max() - t1.min()) + 1e-8)
        d2 = (br2 - t2[None, :]) / (float(t2.max() - t2.min()) + 1e-8)

        cross[idx, 0] = _corr_pairwise(br1, br2)
        cross[idx, 1] = _corr_pairwise(br1[:, :p_end], br2[:, :p_end])
        cross[idx, 2] = _corr_pairwise(br1[:, p_end:qrs_end], br2[:, p_end:qrs_end])
        cross[idx, 5] = _corr_pairwise(d1, d2)
    return cross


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

        tmpl_feats = _compute_template_features(
            beats, g, p2p, amp_r, energy, width, self.beat_len, self.n_resid_samples
        )
        return np.hstack([base, rhythm_extra, tmpl_feats])


class ECGBeatDualRichFeatures(BaseFeatureExtractor):
    """171 dual-lead ECG features: Lead 1 rich (90) + Lead 2 morph/template (75)
    + cross-lead correlation & amplitude ratios (6).
    """

    def __init__(self, beat_len=200, r_index=90, width_half=40, shape_step=5,
                 local_window=11, n_resid_samples=9):
        self.beat_len = beat_len
        self.r_index = r_index
        self.width_half = width_half
        self.shape_step = shape_step
        self.local_window = local_window
        self.n_resid_samples = n_resid_samples
        self._lead1_rich = ECGBeatRichFeatures(
            beat_len=beat_len,
            r_index=r_index,
            width_half=width_half,
            shape_step=shape_step,
            local_window=local_window,
            n_resid_samples=n_resid_samples,
        )

    @property
    def feature_names(self):
        n_shape = len(range(0, self.beat_len, self.shape_step))
        lead2_names = (
            [f"lead2_{n}" for n in MORPH_NAMES]
            + [f"lead2_shape_{i}" for i in range(n_shape)]
            + [f"lead2_{n}" for n in TEMPLATE_NAMES]
            + [f"lead2_resid_{i}" for i in range(self.n_resid_samples)]
        )
        return (
            self._lead1_rich.feature_names
            + lead2_names
            + list(CROSS_LEAD_NAMES)
        )

    def transform(self, X, groups=None):
        beats1, beats2, rr = _unpack_dual_beats_and_rr(X, self.beat_len)
        n = len(beats1)
        g = np.zeros(n, dtype=int) if groups is None else np.asarray(groups)

        # Lead 1: full 90 rich physiological + rhythm features (single pass)
        lead1_input = SignalBatch(beats1, aux=rr)
        base1 = self._lead1_rich._base.transform(lead1_input, g)
        rhythm_extra = self._lead1_rich._rhythm.transform(lead1_input, g)[:, len(RHYTHM_BASE_NAMES):]
        base_names = self._lead1_rich._base.feature_names
        p2p1 = base1[:, base_names.index("p2p")]
        amp_r1 = base1[:, base_names.index("amp_r")]
        energy1 = base1[:, base_names.index("energy")]
        width1 = base1[:, base_names.index("width")]
        tmpl1 = _compute_template_features(
            beats1, g, p2p1, amp_r1, energy1, width1,
            self.beat_len, self.n_resid_samples,
        )
        p_energy1 = tmpl1[:, TEMPLATE_NAMES.index("p_energy")]
        f1 = np.hstack([base1, rhythm_extra, tmpl1])
        del lead1_input, base1, rhythm_extra, tmpl1

        # Lead 2: morphology, shape, and patient-template features (no R-R duplication)
        lead2_morph = self._lead1_rich._base._morph(beats2)
        p2p2 = lead2_morph[:, MORPH_NAMES.index("p2p")]
        amp_r2 = lead2_morph[:, MORPH_NAMES.index("amp_r")]
        energy2 = lead2_morph[:, MORPH_NAMES.index("energy")]
        width2 = lead2_morph[:, MORPH_NAMES.index("width")]
        lead2_tmpl = _compute_template_features(
            beats2, g, p2p2, amp_r2, energy2, width2,
            self.beat_len, self.n_resid_samples,
        )
        p_energy2 = lead2_tmpl[:, TEMPLATE_NAMES.index("p_energy")]

        # Cross-lead correlation & amplitude features (computed per record to stay lean)
        cross = _compute_cross_lead_features(
            beats1, beats2, g, p2p1, p2p2, p_energy1, p_energy2, self.beat_len
        )
        return np.hstack([f1, lead2_morph, lead2_tmpl, cross])
