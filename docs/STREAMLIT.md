# Part 9 · Signal explorer

Use this educational interface to inspect offline research models and the timing of causal features. It has no connection to a medical device, live alarm service or validated clinical decision process.

## Run locally

From the repository root with the [project dependencies](../README.md#quick-start) installed, run

```powershell
python -m streamlit run app/streamlit_app.py
```

Open the loopback address printed in the terminal. The project configuration binds to 127.0.0.1 by default. Choose a modality and processing mode. The deterministic synthetic examples work without downloaded datasets. They illustrate software behavior and have no ground-truth clinical interpretation.

![Synthetic EEG in the offline explorer](streamlit_explorer.png)

| Capability | Offline scoring | Causal replay |
|---|---|---|
| Input | Synthetic example, validated text upload or opt-in local record | Synthetic recording only |
| EEG | Bonn single-channel windows at 173.61 Hz | 18 channels at 256 Hz, trailing 4 s frames |
| ECG | Filtered MLII at 360 Hz with record context and both adjacent R–R intervals | MLII at 360 Hz, forward-only candidate detection |
| Output | Uncalibrated model scores, decisions and dispersion per row | Feature counts, warm-up state and sample clocks |
| Future information | Complete EEG window or complete ECG context | Only the prefix through the replay clock |

## Privacy and data access

Uploads travel to the Streamlit server. Use authorized de-identified research examples on a trusted local machine. Remove identifiers from filenames and contents. The application stores no uploaded signals in an application cache or output directory. Streamlit can retain uploaded bytes in session memory and the browser receives displayed waveforms and tables. Do not rely on immediate erasure. No telemetry, retention or access-control guarantee is made for an externally configured host.

Local browsing defaults to disabled. On a private machine only, start a separate local process with

```powershell
$env:BIOMED_ENABLE_LOCAL_DATA = "1"
python -m streamlit run app/streamlit_app.py --server.address=127.0.0.1
```

Stop the process and set `$env:BIOMED_ENABLE_LOCAL_DATA = "0"` before restarting to disable access. Enabling this option exposes the allowed local examples to **every session** on that server. Do not enable it on a shared service. Keep the data and model directories under trusted local control.

Only the two checked-in model files are accepted. Their exact SHA-256 values are pinned in `biomed.demo.CONTRACTS`. The app checks the bytes before deserialization and checks experiment identity, input width, model feature count and class order. Only these resources are cached. An alternate bundle requires a separate compatibility and provenance review. A matching digest does not establish historical training membership.

## Upload format

Use UTF-8 text or CSV with decimal points and no headers. Delimit numbers with spaces, tabs, commas or semicolons. Spaces can be repeated. Empty fields between explicit delimiters, blank rows and partial rows are rejected. Size limits are 2 MiB, 200,000 values and 64 characters per numeric token. The server allows 3 MiB to accommodate multipart overhead. Both the upload widget and the application byte reader enforce 2 MiB per file. The app rejects nonfinite inputs, flat waveforms and magnitudes above 10¹². The magnitude limit is a numerical guard. It cannot assess signal quality, artifacts or physiological plausibility.

Each new file requires a sampling rate and confirmation of channel, amplitude scale and preparation. The app does not infer these from numbers. There is no automatic conversion, resampling, beat detection or filter correction in upload mode.

Confirming preparation locks the file picker while viewing the result. Choose **Clear upload** to remove the current selection, waveform, scores and declarations before choosing a replacement. A browser can reject an oversized file without notifying the server. Locking prevents confusion with the previous file's results. Clearing a selection does not guarantee immediate erasure from memory.

### EEG

Provide a single channel as one row or column on the original Bonn amplitude scale. The app accepts complete 178-sample windows at 173.61 Hz, without overlap. A 4,097-sample Bonn recording yields 23 windows and explicitly reports the three ignored trailing samples. Other partial windows are rejected. The EEG score strip preserves time order. Select a window or expand the table for exact values.

The Random Forest uses 21 statistical and spectral features. Its positive class is Bonn set S. No whole-record decision, seizure count or false-alarm rate can be derived from this screen. The Bonn sets F and N are interictal recordings from the seizure focus and contralateral hippocampus respectively, as described in the [original methods](https://doi.org/10.1103/PhysRevE.64.061907). Treat all local Bonn examples as potential training samples.

### ECG

Use a **single** chronological recording. The [MIT-BIH loader](../src/biomed/datasets/mitbih.py) selects MLII in mV and applies a third-order 0.5–40 Hz Butterworth bandpass with forward-backward filtering to the complete recording. Each row has

1. 200 filtered waveform samples from the annotated R position minus 90 through R plus 109. The zero-based R index is 90.
2. The previous R–R interval and the following R–R interval, both in **samples** at 360 Hz. Use measured positive integers. The app caps them at 2²⁴ for exact float32 integer representation.

With 200 columns the waveform can be inspected without scoring. With 202 columns scoring requires confirmation of a complete sequence, at least 11 rows for the configured rhythm window and equal adjacent next/previous intervals. When neighboring R positions are fewer than 200 samples apart, the two windows must also agree on shared samples at loader float32 precision. A short sequence, missing declaration of completeness or discontinuity gives a preview only. A legitimate gap after annotation exclusions can also trigger this conservative check. Matching intervals cannot prove continuity, identity or correct filtering. Never concatenate recordings or replace missing intervals with constants.

The value cap allows 990 complete 202-column rows at most, with the byte limit potentially binding earlier. **Do not truncate a longer recording to fit.** Use the local MIT-BIH option for complete WFDB records. It reads one recording through the production loader with cache writes disabled and preserves the annotation context. Only available complete file sets appear. The default [strict list](ECG_STRICT.md) excludes record 202. Conventional DS2 includes 22 records, 21 subjects unseen in DS1 and the subject shared by 201 and 202. Selecting examples does not rerun or certify a holdout benchmark.

HistGradientBoosting consumes 90 features including record templates, centered local statistics and future R–R information. Changing the supplied context may change any beat's score. Interpret N/S/V/F as grouped annotation classes. S and F have important [generalization limitations](model_card_ecg.md).

## Reading uncertainty

For each window or beat the app uses the estimator's decision and displays the full aligned class vector. If the scores sorted in descending order are p₁, p₂, …, pₖ, the top-two gap is p₁ − p₂. Normalized entropy is −Σ pᵢ ln(pᵢ) / ln(K), with zero terms contributing zero. Equal scores give a gap of zero and entropy of one. A concentrated vector can still be wrong. Neither statistic estimates calibrated correctness, epistemic uncertainty, a confidence interval or out-of-distribution risk. No threshold on these quantities has been clinically validated.

For example, the synthetic EEG window in the screenshot has scores of 0.54 and 0.46. The gap is 0.08 and normalized entropy rounds to 0.995. The selected class has only a small lead. The score card uses inequalities when rounding would turn an interior value into an exact zero or one. The underlying score table preserves the original numeric values.

## Reading the replay clock

Moving the clock rebuilds the selected prefix through the [Part 4 processors](CAUSAL_SIGNALS.md). The first EEG frame appears at 4 s. ECG candidates have an estimated anchor and a later confirmation time. Availability is the exclusive end of the required signal. Delivery includes buffering through the end of the current block of at most 64 samples. Neither includes processor time, scheduling or network latency. There is no real-time acquisition or wall-clock guarantee. Offline classifiers never consume these causal features.

## Verification

```powershell
python -m pytest -q -rs tests/test_demo.py tests/test_streamlit_app.py
python -m pytest -q -rs tests/
```

Tests compare prepared synthetic inputs with production Bonn and WFDB loading and prediction. They cover invalid metadata, preview-only abstention, file changes, score alignment, dispersion limits, sparse positive windows, replay prefix invariance and buffering.

### Local review evidence

The Windows review used Python 3.12 and Streamlit 1.67.0 with one computational thread. The cached forest uses one prediction worker per request. The stored model files are unchanged.

- A Bonn F recording and MIT-BIH record 100 yielded 23 windows and 2,271 beats. The app and production paths produced identical feature arrays, aligned scores and decisions. These were compatibility checks without performance estimation.
- The displayed gap and entropy matched a separate scalar calculation using base-2 logarithms for 200 binary and 200 four-class vectors.
- For a repeatable boundary check, fill a single EEG row with 99,947 repetitions of the pair 1 and 2. For ECG, repeat a row of 0 through 199 followed by two 288-sample intervals 990 times. Pad with spaces before the final CRLF to reach 2,097,152 bytes per file. These synthetic fixtures test capacity only. Three parser-to-prediction runs per input returned identical scores.
- Two separate Chrome sessions on one local server processed those files concurrently. The 1,123 EEG windows and 990 ECG beats stayed in their respective views. Clearing a selection removed its displayed scores. Changing one session to replay left the other session unchanged. An additional byte was rejected. The server process peaked at approximately 266 MiB of working set in the final check, excluding the browsers.

This short smoke test cannot establish sustained throughput, secure multi-user deployment, device latency or clinical validity.
