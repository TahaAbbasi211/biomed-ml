"""Educational, local-first signal explorer. Only reviewed offline bundles can score."""
from base64 import b64encode
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets import BonnEEGDataset  # noqa: E402
from biomed.datasets.eeg_bonn import SEGMENT_LEN  # noqa: E402
from biomed.datasets.mitbih import DS2, DS2_STRICT, PRE, POST  # noqa: E402
from biomed.demo import (CONTRACTS, Recording, dispersion, example, local_ecg,  # noqa: E402
                         replay, reviewed_bundle, score_record, uploaded_record)
from biomed.inference import MAX_BYTES, read_signal_text  # noqa: E402

BONN = {"S": "Ictal", "F": "Interictal · seizure focus",
        "N": "Interictal · contralateral hippocampus",
        "O": "Eyes closed", "Z": "Eyes open"}
AAMI = ("N · Normal group", "S · Supraventricular", "V · Ventricular", "F · Fusion")
MAX_BUNDLE_BYTES = 4 * 1024**2


@st.cache_resource(max_entries=2)
def model_for(kind, blob):
    return reviewed_bundle(kind, blob)


def svg_image(svg, alt):
    """Render a self-contained, script-free image built only from numeric data and constants."""
    data = b64encode(svg.encode("ascii")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{data}" alt="{alt}">'


def chart(samples, fs, unit, origin=0):
    """Render a bounded numeric trace. Labels come only from the fixed app contracts."""
    low, high = float(np.min(samples)), float(np.max(samples))
    span = max(high - low, 1e-12)
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(
        np.linspace(0, 800, len(samples)), 180 - 160 * (samples - low) / span))
    ticks = "".join(f"<span>{t:.0f}</span>" for t in
                    np.linspace(-origin, len(samples)-1-origin, 5) * 1000 / fs)
    marker = ""
    if origin:
        position = 800 * origin / (len(samples) - 1)
        marker = f'<path d="M{position},0 v200" stroke="#ad540d" stroke-dasharray="5 5"/>'
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 200" preserveAspectRatio="none">
        {marker}<polyline fill="none" stroke="#007d76" stroke-width="2"
          stroke-linejoin="round" vector-effect="non-scaling-stroke" points="{points}"/>
      </svg>"""
    return f"""
    <div class="trace">{svg_image(svg, f"Signal waveform in {unit}, range {low:.3g} to {high:.3g}")}</div>
    <div class="ticks">{ticks}</div>
    <div class="foot">Time (ms){' relative to R peak' if origin else ''}
    &nbsp; · &nbsp; Range {low:.3g} to {high:.3g} &nbsp; · &nbsp; {unit}</div>"""


def window_overview(ictal, selected):
    """Keep short excursions visible without issuing a recording-level verdict."""
    width = 1000 / len(ictal)
    bars = []
    for i, score in enumerate(ictal):
        color = "#aa4d00" if i == selected else "#00786f"
        bars.append(f'<rect x="{i * width + .05 * width}" y="{60 * (1-score)}" '
                    f'width="{.9 * width}" height="{60 * score}" fill="{color}"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 60" '
           'preserveAspectRatio="none">' + "".join(bars) + "</svg>")
    st.html(f"""<div class="summary">
        <div class="ticks"><b>Ictal score per window · 0 to 1</b>
        <span>Selected · {selected+1}</span></div>
        {svg_image(svg, 'Ictal scores in order. Exact values are in the window table.')}
        </div>""")


def display_score(value, digits):
    """Keep rounding from implying exact certainty or an exact tie."""
    formatted = f"{value:.{digits}f}"
    if 0 < value < 1:
        if float(formatted) == 0:
            return f"&lt;{10**-digits:.{digits}f}"
        if float(formatted) == 1:
            return f"&gt;{1-10**-digits:.{digits}f}"
    return formatted


def score_panel(kind, scores, label):
    gap, entropy = dispersion(scores[None, :])
    names = CONTRACTS[kind].classes
    bars = "".join(
        f'<div class="bar"><span>{name}</span><div><i style="width:{score*100:.5f}%"></i>'
        f'</div><b>{display_score(score, 4)}</b></div>' for name, score in zip(names, scores))
    decision = ("Other pattern", "Ictal pattern")[label] if kind == "EEG" else AAMI[label]
    return f"""
    <section class="pane scores">
      <div class="eyebrow">Uncalibrated model scores</div><h3>{decision}</h3>
      {bars}
      <div class="stats">
        <div>Top-two gap<strong>{display_score(gap[0], 3)}</strong></div>
        <div>Entropy<strong>{display_score(entropy[0], 3)}</strong></div>
      </div>
    </section>"""


def clear_upload(version_key):
    """Retire the current widget and its declarations on the next rerun."""
    st.session_state[version_key] = st.session_state.get(version_key, 0) + 1


def upload(kind):
    spec = CONTRACTS[kind]
    st.info("Files are sent to the Streamlit server. Use authorized, de-identified research "
            "data only. Use a trusted local server. No patient names in files or filenames.")
    st.caption("UTF-8 TXT or CSV · 2 MiB · 200,000 numeric values · no header or missing cells.")
    if kind == "EEG":
        st.write("One channel in one row or column, in whole 178-sample windows. "
                 "A 4,097-sample Bonn trace is also accepted. Keep the original amplitude scale.")
    else:
        st.write("One ordered MLII recording. Each row needs 200 samples in mV "
                 "(90 before R, then R and 109 after), followed by measured previous and "
                 "next R–R in samples. Filter the whole record first using the MIT-BIH "
                 "loader's zero-phase 0.5–40 Hz filter. Waveform-only rows give a preview.")
    # Client-side rejection of an oversized replacement does not trigger a
    # server rerun. Lock the selected file while its result is on screen.
    version_key = kind + "_version"
    widget = f"{kind}_file_{st.session_state.get(version_key, 0)}"
    current = st.session_state.get(widget)
    locked = current is not None and st.session_state.get(kind + current.file_id + "_prepared", False)
    file = st.file_uploader(f"{kind} recording", type=["txt", "csv"], disabled=locked,
                            max_upload_size=MAX_BYTES // 1024**2, key=widget)
    if file is None:
        return None
    st.button("Clear upload", on_click=clear_upload, args=(version_key,), key=kind + "_clear")
    if locked:
        st.caption("Input locked. Clear this upload and its results before choosing another file.")
    # A new upload must receive its own declarations, even with an identical filename.
    key = kind + file.file_id
    fs = st.number_input("Declared sampling rate (Hz)", min_value=0., value=None,
                         placeholder=f"Expected {spec.fs} Hz", key=key + "_fs")
    confirmed = st.checkbox(
        f"I confirm {spec.channel.lower() if kind == 'EEG' else spec.channel}, "
        f"{spec.unit}, one recording and the preparation described above.",
        key=key + "_prepared")
    complete = kind == "ECG" and st.checkbox(
        "These rows include the entire ordered beat sequence with measured R–R intervals.",
        key=key + "_complete")
    if not confirmed or fs is None:
        st.caption("Confirm the source and sampling rate to continue. Text cannot verify them.")
        return None
    file.seek(0)
    try:
        return uploaded_record(kind, read_signal_text(file), fs=fs, unit=spec.unit,
                               channel=spec.channel, complete=complete)
    except UnicodeDecodeError:
        st.error("Use a plain UTF-8 text file.")
    except ValueError as exc:
        # Upload validators use fixed messages and never interpolate signal values.
        st.error(str(exc))
    return None


def local_record(kind):
    if os.environ.get("BIOMED_ENABLE_LOCAL_DATA") != "1":
        st.info("Local data access is disabled. See docs/STREAMLIT.md for private local use.")
        return None, None
    if kind == "EEG":
        group = st.selectbox("Bonn set", list(BONN), format_func=lambda k: f"{k} · {BONN[k]}")
        ds = BonnEEGDataset(root=ROOT / "data/eeg/raw", sets=[group])
        files = sorted(p for p in (ds.root / group).rglob("*") if p.suffix.lower() in {".mat", ".txt"})
        if not files:
            st.info("This Bonn set is unavailable locally. Try the synthetic example.")
            return None, None
        index = st.number_input("Recording number", 1, len(files), 1, key="bonn_" + group)
        signal = ds._read_signal(files[index - 1])
        n, tail = divmod(len(signal), SEGMENT_LEN)
        if len(signal) != 4097 or not np.isfinite(signal).all():
            raise ValueError("Expected one complete Bonn recording.")
        rows = signal[:n * SEGMENT_LEN].reshape(n, SEGMENT_LEN)
        st.caption("These examples may have been used in training. Bonn groups are recordings.")
        return Recording(kind, rows, group, tail=tail), None

    st.caption("Conventional DS2 has 22 records and 21 subjects unseen in DS1. "
               "DS2_STRICT excludes 202. This is sample inspection, not a held-out evaluation.")
    root = ROOT / "data/ecg/mitdb"
    protocol = st.selectbox("Record list", ["DS2_STRICT", "Conventional DS2"])
    available = [r for r in (DS2_STRICT if protocol == "DS2_STRICT" else DS2)
                 if all((root / (r + ext)).is_file() for ext in (".hea", ".dat", ".atr"))]
    if not available:
        st.info("No complete local MIT-BIH recordings. Try the synthetic example.")
        return None, None
    record = st.selectbox("Available recording", available)
    if record == "202":
        st.warning("Record 202 shares a subject with DS1 record 201.")
    return local_ecg(root, record)


def offline(kind):
    spec = CONTRACTS[kind]
    eeg = kind == "EEG"
    item = "Window" if eeg else "Beat"
    source = st.radio("Signal source", ["Synthetic example", "Upload", "Local recording"],
                      horizontal=True, key=kind + "_source", label_visibility="collapsed")
    references = None
    if source == "Upload":
        data = upload(kind)
    elif source == "Local recording":
        try:
            data, references = local_record(kind)
        except (OSError, ValueError, IndexError, KeyError, TypeError):
            st.error("Could not verify this local recording. Check its format and annotations.")
            return
    else:
        data = example(kind)
    if data is None:
        return
    if data.tail:
        st.info(f"Ignored {data.tail} trailing samples outside complete windows.")
    scores = decisions = None
    if data.preview_reason:
        st.warning("Preview only · " + data.preview_reason)
    else:
        try:
            path = ROOT / "models" / (spec.experiment + ".joblib")
            with path.open("rb") as stream:
                blob = stream.read(MAX_BUNDLE_BYTES + 1)
            bundle = model_for(kind, blob)
        except (OSError, ValueError, KeyError, AttributeError, ImportError, TypeError):
            st.error("Reviewed model missing or incompatible. Restore the original bundle "
                     "and tested dependencies. Scoring disabled.")
            return
        scores, decisions = score_record(bundle, data)

    total = len(data.rows)
    index = 0
    if total > 1:
        initial = 6 if eeg and source == "Synthetic example" else 1
        index = st.slider(item, 1, total, initial, key=f"{kind}_{source}_{data.record}_{total}") - 1
    wave = data.rows[index, :SEGMENT_LEN if eeg else PRE + POST]
    unit = "Synthetic units" if eeg and source == "Synthetic example" else spec.unit
    title = f"{item} {index+1} of {total}"
    st.html(f"""
      <div class="panels">
        <section class="pane">
          <div class="eyebrow">{source} &nbsp; / &nbsp; {kind} &nbsp; / &nbsp; {spec.fs} Hz</div>
          <h3>{title}</h3>
          {chart(wave, spec.fs, unit, 0 if eeg else PRE)}
        </section>
        {score_panel(kind, scores[index], decisions[index]) if scores is not None else ''}
      </div>""")
    if references is not None:
        st.caption(f"Reference annotation · {AAMI[references[index]]}")
    if not eeg and data.rows.shape[1] == spec.width:
        previous, following = data.rows[index, -2:]
        st.caption(f"R–R intervals · previous {previous:.0f} and next {following:.0f} samples")
    if scores is None:
        return
    if eeg:
        if total > 1:
            window_overview(scores[:, 1], index)
        st.caption("Bonn · Each 178-sample window has its own model score. "
                   "This is uncalibrated Random Forest output, not a clinical probability. "
                   "No seizure event or recording-level verdict is inferred.")
    else:
        st.caption("MIT-BIH · Uncalibrated HistGradientBoosting scores. Uses the full record, "
                   "future R–R and post-peak samples. S and F are particularly unreliable.")
    st.caption("A small gap or high entropy means scores are spread across classes. "
               "Even a concentrated score can be wrong.")
    if total > 1:
        gap, entropy = dispersion(scores)
        table = pd.DataFrame(scores, columns=spec.classes)
        table.insert(0, "Decision", np.asarray(spec.classes)[decisions])
        table.insert(0, item, np.arange(1, total + 1))
        table["Top-two gap"], table["Entropy"] = gap, entropy
        if references is not None:
            table["Reference"] = np.asarray(spec.classes)[references]
        with st.expander(f"All {total} {item.lower()}s · scores and uncertainty"):
            st.dataframe(table, hide_index=True)
    with st.expander("Model context and limits"):
        st.write("The top-two gap is the largest score minus the runner-up. Normalized entropy "
                 "runs from 0 for one concentrated class to 1 for equal scores. Neither measures "
                 "the chance of a correct prediction, dataset shift or a confidence interval. "
                 "Rounded scores may look equal. The decision uses the full model output.")
        st.write("Legacy offline bundle · training membership unverified. Synthetic examples "
                 "illustrate the interface only. Text uploads cannot establish signal provenance.")
        if not eeg:
            st.write("N includes several beat types. S, V and F represent supraventricular, "
                     "ventricular and fusion groups. Record context affects every score.")


def causal(kind):
    eeg = kind == "EEG"
    st.info("Synthetic replay only. No live device, offline classifier, diagnosis or alarm. "
            "Move the clock to inspect features available at that point.")
    st.caption("18-channel EEG · 256 Hz · 4 s trailing windows · first channel shown" if eeg else
               "MLII · 360 Hz · forward-only candidate detector · no beat classification")
    seconds = st.slider("Replay clock (seconds)", 1, 12, 8, key=kind + "_clock")
    wave, fs, events = replay(kind, seconds)
    label = "EEG frames" if eeg else "ECG candidates"
    st.html(f'<section class="pane"><div class="eyebrow">Synthetic replay · {fs} Hz</div>'
            f'<h3>{len(events)} {label} delivered by {seconds} s</h3>'
            + chart(wave, fs, "µV" if eeg else "mV") + '</section>')
    if events:
        st.dataframe(pd.DataFrame([{
            ("Window start (s)" if eeg else "Candidate (s)"): frame.anchor / fs,
            "Available (s)": frame.available_at / fs, "Delivered (s)": end / fs,
            "Features": len(frame.features), "Warm-up": frame.warmup
        } for frame, end in events]), hide_index=True)
    else:
        st.caption("Waiting for the first complete window or confirmed candidate.")
    st.caption("Available marks the first unused sample. Delivered includes buffering in "
               "blocks of up to 64 samples. Neither includes network or computation time.")


st.set_page_config(page_title="Signal explorer · biomed-ml", page_icon="〰️", layout="wide")
st.html(ROOT / "app/style.css")
left, right = st.columns([1.5, 1], vertical_alignment="center")
with left:
    logo = svg_image("""
      <svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 48 48">
        <rect width="48" height="48" rx="14" fill="#006962"/>
        <path d="M7 25h8l5-13 7 24 5-15 3 4h6" fill="none" stroke="#e0fff3"
              stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/></svg>""", "")
    st.html(f"""
      <div class="brand">{logo}
        <div><div class="eyebrow">biomed-ml &nbsp; / &nbsp; Research</div>
        <h1>Signal explorer</h1></div></div>""")
with right:
    mode = st.segmented_control("Processing mode", ["Offline scoring", "Causal replay"],
                                default="Offline scoring", required=True, width="stretch",
                                label_visibility="collapsed")
st.warning("Educational demo only — not a medical device, not clinically validated.")
tabs = st.tabs(["🧠 EEG seizure detection", "❤️ ECG arrhythmia classification"],
               on_change="rerun", key="modality")
for kind, tab in zip(("EEG", "ECG"), tabs):
    if tab.open:
        with tab:
            try:
                if mode == "Causal replay":
                    causal(kind)
                else:
                    offline(kind)
            except (ValueError, FloatingPointError):
                st.error("No result. Check the recording, signal variation and model compatibility.")
