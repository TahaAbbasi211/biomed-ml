import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import BonnEEGDataset, MITBIHDataset  # noqa: E402
from biomed.datasets.mitbih import FS as ECG_FS, PRE as ECG_PRE  # noqa: E402
from biomed.inference import (check_uploaded_waveforms, load_bundle, parse_ecg_beats,  # noqa: E402
                              parse_signal, predict_classes,
                              predict_positive_proba, predict_proba,
                              read_signal_text, split_segments)

EEG_MODEL_PATH = ROOT / "models" / "eeg_random_forest.joblib"
EEG_RAW_DIR = ROOT / "data" / "eeg" / "raw"
EEG_CLASS_NAMES = {
    1: "Seizure",
    2: "Tumor area",
    3: "Healthy area",
    4: "Eyes closed",
    5: "Eyes open",
}

ECG_MODEL_PATH = ROOT / "models" / "ecg_hist_gb_rich_ds1_cv.joblib"
ECG_RAW_DIR = ROOT / "data" / "ecg" / "mitdb"
ECG_CLASS_NAMES = {
    0: "N — Normal",
    1: "S — Supraventricular",
    2: "V — Ventricular",
    3: "F — Fusion",
}
ECG_SHORT_NAMES = ["N", "S", "V", "F"]

st.set_page_config(page_title="biomed-ml demo", page_icon="🩺")
st.title("biomed-ml signal demo")
st.warning("Educational demo only — not a medical device, not clinically validated.")


@st.cache_resource
def get_bundle(path_str):
    return load_bundle(path_str)


@st.cache_data
def get_local_eeg_data():
    return BonnEEGDataset().load()


@st.cache_data
def get_local_ecg_ds2_data():
    return MITBIHDataset(subset="DS2").load()


tab_eeg, tab_ecg = st.tabs([
    "🧠 EEG seizure detection",
    "❤️ ECG arrhythmia classification",
])

with tab_eeg:
    if not EEG_MODEL_PATH.exists():
        st.error("Model file not found. Run: "
                 "python -m biomed.train configs/eeg_rf.yaml")
    else:
        bundle = get_bundle(str(EEG_MODEL_PATH))
        seg_len = bundle["segment_len"]
        st.caption(f"Input: segments of {seg_len} samples (about 1 second at "
                   "173.61 Hz), the format of the Bonn dataset.")

        source = st.radio(
            "Signal source",
            ["Upload a file", "Pick a sample from local Bonn data"],
            key="eeg_source",
        )

        segments, true_label = None, None

        if source == "Upload a file":
            f = st.file_uploader(
                "Text or CSV file with numbers",
                type=["txt", "csv"],
                key="eeg_upload",
            )
            if f is not None:
                try:
                    text = read_signal_text(f)
                    values = parse_signal(text)
                    candidate = split_segments(values, seg_len)
                    check_uploaded_waveforms(candidate)
                    segments = candidate
                    if len(values) % seg_len:
                        st.info(f"Ignored {len(values) % seg_len} trailing samples.")
                except UnicodeDecodeError:
                    st.error(
                        "Could not decode the uploaded file as UTF-8 text. "
                        "Please upload a plain UTF-8 text or CSV file."
                    )
                except ValueError as e:
                    st.error(str(e))
        else:
            if not EEG_RAW_DIR.exists():
                st.info("Local data not found at data/eeg/raw. Use the upload option.")
            else:
                X_eeg, y_eeg, _ = get_local_eeg_data()
                cls = st.selectbox(
                    "Class",
                    list(EEG_CLASS_NAMES),
                    format_func=lambda c: EEG_CLASS_NAMES[c],
                    key="eeg_class",
                )
                pool = X_eeg[y_eeg == cls]
                i = st.slider("Sample index", 0, len(pool) - 1, 0, key="eeg_idx")
                segments, true_label = pool[i:i + 1], EEG_CLASS_NAMES[cls]

        if segments is not None:
            scores = predict_positive_proba(bundle, segments)
            mean_score = float(scores.mean())

            st.subheader("Result")
            if mean_score >= 0.5:
                st.error(f"Seizure-like activity: model score {mean_score:.1%}")
            else:
                st.success(f"No seizure detected: seizure model score {mean_score:.1%}")
            st.caption(
                "This model score is an uncalibrated Random Forest output, "
                "not a clinical probability."
            )
            if true_label:
                st.caption(f"True class of this sample: {true_label}")

            st.subheader("Signal (first segment)")
            st.line_chart(pd.DataFrame({"amplitude": segments[0]}))

            if len(segments) > 1:
                st.subheader("Per-segment model score")
                st.bar_chart(pd.DataFrame({"seizure model score": scores}))

with tab_ecg:
    if not ECG_MODEL_PATH.exists():
        st.error(
            "ECG model file not found. Run: "
            "python -m biomed.train configs/ecg_hist_gb_rich_ds1_cv.yaml"
        )
    else:
        ecg_bundle = get_bundle(str(ECG_MODEL_PATH))
        beat_len = 200
        st.caption(
            f"Input: {beat_len}-sample MLII beat windows around the R peak at "
            f"{ECG_FS} Hz plus pre/post R-R intervals (AAMI classes N, S, V, F; "
            "conventional DS2 has 21 subjects unseen in DS1 and one shared subject)."
        )
        if "provenance" not in ecg_bundle:
            st.caption("Legacy demo bundle. Training membership is unverified.")

        ecg_source = st.radio(
            "ECG beat source",
            ["Upload a beat file", "Pick a beat from local MIT-BIH DS2 data"],
            key="ecg_source",
        )

        ecg_proba = None
        ecg_pred = None
        ecg_beats = None
        ecg_meta = None

        if ecg_source == "Upload a beat file":
            c1, c2 = st.columns(2)
            pre_rr_ms = c1.slider(
                "Pre R-R (ms, used if file has 200 samples/beat)",
                300, 1500, 800, step=10, key="ecg_pre_rr",
            )
            post_rr_ms = c2.slider(
                "Post R-R (ms, used if file has 200 samples/beat)",
                300, 1500, 800, step=10, key="ecg_post_rr",
            )
            ecg_file = st.file_uploader(
                "Text or CSV file with ECG beat(s) (200 or 202 values per beat)",
                type=["txt", "csv"],
                key="ecg_upload",
            )
            if ecg_file is not None:
                try:
                    text = read_signal_text(ecg_file)
                    ecg_beats = parse_ecg_beats(
                        text,
                        beat_len=beat_len,
                        prev_rr=pre_rr_ms * ECG_FS / 1000.0,
                        next_rr=post_rr_ms * ECG_FS / 1000.0,
                    )
                    check_uploaded_waveforms(ecg_beats[:, :beat_len])
                    upload_groups = np.repeat("uploaded", len(ecg_beats))
                    ecg_proba = predict_proba(ecg_bundle, ecg_beats, groups=upload_groups)
                    ecg_pred = predict_classes(ecg_bundle, ecg_beats, groups=upload_groups)
                except UnicodeDecodeError:
                    st.error(
                        "Could not decode the uploaded file as UTF-8 text. "
                        "Please upload a plain UTF-8 text or CSV file."
                    )
                except ValueError as e:
                    st.error(str(e))
        else:
            has_local_ecg = ECG_RAW_DIR.exists() and any(ECG_RAW_DIR.glob("*.hea"))
            if not has_local_ecg:
                st.info("Local MIT-BIH data not found at data/ecg/mitdb. Use the upload option.")
            else:
                X_ecg, y_ecg, g_ecg = get_local_ecg_ds2_data()
                ecg_cls = st.selectbox(
                    "AAMI class (conventional DS2, 22 records)",
                    list(ECG_CLASS_NAMES),
                    format_func=lambda c: ECG_CLASS_NAMES[c],
                    key="ecg_class",
                )
                pool_idx = np.where(y_ecg == ecg_cls)[0]
                idx_pos = st.slider(
                    "Beat index", 0, len(pool_idx) - 1, 0, key="ecg_idx"
                )
                orig_idx = int(pool_idx[idx_pos])
                rec_id = str(g_ecg[orig_idx])
                rec_mask = g_ecg == rec_id
                rec_positions = np.where(rec_mask)[0]
                pos_in_rec = int(np.where(rec_positions == orig_idx)[0][0])

                if rec_id == "202":
                    st.warning("Record 202 shares a subject with DS1 record 201. "
                               "It is excluded from DS2_STRICT.")
                # Preserve recording-specific templates and R-R context.
                rec_proba = predict_proba(
                    ecg_bundle, X_ecg[rec_mask], groups=g_ecg[rec_mask]
                )
                rec_pred = predict_classes(
                    ecg_bundle, X_ecg[rec_mask], groups=g_ecg[rec_mask]
                )
                ecg_beats = X_ecg[orig_idx:orig_idx + 1]
                ecg_proba = rec_proba[pos_in_rec:pos_in_rec + 1]
                ecg_pred = rec_pred[pos_in_rec:pos_in_rec + 1]
                ecg_meta = {
                    "true_label": ECG_CLASS_NAMES[int(y_ecg[orig_idx])],
                    "record_id": rec_id,
                    "prev_rr_samples": float(X_ecg[orig_idx, beat_len]),
                    "next_rr_samples": float(X_ecg[orig_idx, beat_len + 1]),
                }

        if ecg_beats is not None and ecg_proba is not None and ecg_pred is not None:
            top_cls = int(ecg_pred[0])
            top_score = float(ecg_proba[0, top_cls])

            st.subheader("Result")
            msg = f"Predicted {ECG_CLASS_NAMES[top_cls]} (model score {top_score:.1%})"
            if top_cls == 0:
                st.success(msg)
            else:
                st.warning(msg)
            st.caption(
                "This model score is an uncalibrated classifier output, not a "
                "clinical probability. Note that inter-patient performance on "
                "class S and class F remains low."
            )

            if ecg_meta is not None:
                prev_ms = ecg_meta["prev_rr_samples"] / ECG_FS * 1000.0
                next_ms = ecg_meta["next_rr_samples"] / ECG_FS * 1000.0
                hr_bpm = (
                    60.0 * ECG_FS / ecg_meta["prev_rr_samples"]
                    if ecg_meta["prev_rr_samples"] > 0 else 0.0
                )
                st.caption(
                    f"True class: {ecg_meta['true_label']} | "
                    f"DS2 record: {ecg_meta['record_id']} | "
                    f"Pre/Post R-R: {prev_ms:.0f} / {next_ms:.0f} ms "
                    f"(~{hr_bpm:.0f} bpm)"
                )

            st.subheader("Per-class model score (first beat)")
            st.bar_chart(
                pd.DataFrame(
                    {"model score": ecg_proba[0]},
                    index=ECG_SHORT_NAMES,
                )
            )

            t_ms = (np.arange(beat_len) - ECG_PRE) / float(ECG_FS) * 1000.0
            st.subheader("ECG beat waveform (first beat)")
            st.line_chart(
                pd.DataFrame(
                    {"amplitude (mV)": ecg_beats[0, :beat_len]},
                    index=np.round(t_ms, 1),
                )
            )

            if len(ecg_beats) > 1:
                st.subheader("Uploaded beats summary")
                summary_df = pd.DataFrame(
                    {
                        "predicted_class": [ECG_SHORT_NAMES[int(c)] for c in ecg_pred],
                        "score_N": ecg_proba[:, 0],
                        "score_S": ecg_proba[:, 1],
                        "score_V": ecg_proba[:, 2],
                        "score_F": ecg_proba[:, 3],
                    }
                )
                st.dataframe(summary_df)
