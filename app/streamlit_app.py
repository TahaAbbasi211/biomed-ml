import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import BonnEEGDataset  # noqa: E402
from biomed.inference import (load_bundle, parse_signal,  # noqa: E402
                              predict_positive_proba, split_segments)

MODEL_PATH = ROOT / "models" / "eeg_random_forest.joblib"
RAW_DIR = ROOT / "data" / "eeg" / "raw"
CLASS_NAMES = {1: "Seizure", 2: "Tumor area", 3: "Healthy area",
               4: "Eyes closed", 5: "Eyes open"}

st.set_page_config(page_title="EEG seizure detector", page_icon="🧠")
st.title("EEG seizure detector")
st.warning("Educational demo only — not a medical device, not clinically validated.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run: "
             "python -m biomed.train configs/eeg_rf.yaml")
    st.stop()


@st.cache_resource
def get_bundle():
    return load_bundle(MODEL_PATH)


@st.cache_data
def get_local_data():
    return BonnEEGDataset().load()


bundle = get_bundle()
seg_len = bundle["segment_len"]
st.caption(f"Input: segments of {seg_len} samples (about 1 second at "
           "173.61 Hz), the format of the Bonn dataset.")

source = st.radio("Signal source",
                  ["Upload a file", "Pick a sample from local Bonn data"])

segments, true_label = None, None

if source == "Upload a file":
    f = st.file_uploader("Text or CSV file with numbers", type=["txt", "csv"])
    if f is not None:
        try:
            text = f.read().decode("utf-8")
            values = parse_signal(text)
            segments = split_segments(values, seg_len)
        except UnicodeDecodeError:
            st.error(
                "Could not decode the uploaded file as UTF-8 text. "
                "Please upload a plain UTF-8 text or CSV file."
            )
        except ValueError as e:
            st.error(str(e))
else:
    if not RAW_DIR.exists():
        st.info("Local data not found at data/eeg/raw. Use the upload option.")
    else:
        X, y, _ = get_local_data()
        cls = st.selectbox("Class", list(CLASS_NAMES),
                           format_func=lambda c: CLASS_NAMES[c])
        pool = X[y == cls]
        i = st.slider("Sample index", 0, len(pool) - 1, 0)
        segments, true_label = pool[i:i + 1], CLASS_NAMES[cls]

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
