import py_compile
from pathlib import Path
import tomllib

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app" / "streamlit_app.py"


def test_streamlit_app_compiles():
    py_compile.compile(str(APP_PATH), doraise=True)


def test_streamlit_app_ui_and_decode_guard():
    source = APP_PATH.read_text(encoding="utf-8")
    assert 'page_icon="??"' not in source
    assert 'errors="ignore"' not in source
    assert "UnicodeDecodeError" in source
    assert "Educational demo only — not a medical device, not clinically validated." in source
    assert "model score" in source
    assert "uncalibrated Random Forest output" in source
    assert "not a clinical probability" in source


def test_streamlit_app_renders_disclaimer():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run(timeout=30)
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("Educational demo only" in w for w in warnings)
    assert [t.label for t in at.tabs] == [
        "🧠 EEG seizure detection",
        "❤️ ECG arrhythmia classification",
    ]


def test_offline_and_causal_modes_are_separate(monkeypatch):
    from biomed import demo

    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at.error and not at.exception
    assert any("Signal waveform" in h.proto.body for h in at.get("html"))
    assert len(at.dataframe[0].value) == 12
    assert "Entropy" in at.dataframe[0].value

    def reject_scoring(*args):
        raise AssertionError("offline scoring during replay")

    monkeypatch.setattr(demo, "score_record", reject_scoring)
    at.segmented_control[0].select("Causal replay").run()
    assert not at.exception and not at.error
    assert at.dataframe[0].value["Available (s)"].tolist() == [4., 8.]
    assert not any("Uncalibrated model scores" in h.proto.body for h in at.get("html"))
    at.slider[0].set_value(3).run()
    assert not at.dataframe


def test_upload_requires_new_declaration_and_removes_old_result():
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    at.radio[0].set_value("Upload").run()
    assert not at.dataframe
    data = ",".join(map(str, range(356))).encode()
    at.file_uploader[0].set_value(("trace.csv", data, "text/csv")).run()
    assert not at.dataframe
    at.number_input[0].set_value(256)
    at.checkbox[0].check().run()
    assert at.error and not at.dataframe
    at.number_input[0].set_value(173.61).run()
    assert not at.exception and not at.error
    assert len(at.dataframe[0].value) == 2
    assert at.file_uploader[0].disabled
    at.button(key="EEG_clear").click().run()
    assert not at.dataframe and not at.checkbox and not at.number_input
    assert not at.file_uploader[0].disabled
    at.file_uploader[0].set_value(("trace.csv", b"\xff", "text/csv")).run()
    assert not at.checkbox[0].value and at.number_input[0].value is None
    assert not at.dataframe
    at.number_input[0].set_value(173.61)
    at.checkbox[0].check().run()
    assert "UTF-8" in at.error[0].value and not at.exception
    assert not at.dataframe


def test_replacing_unconfirmed_file_requires_new_rate():
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    at.radio[0].set_value("Upload").run()
    at.file_uploader[0].set_value(("trace.csv", b"1,2,3", "text/csv")).run()
    at.number_input[0].set_value(173.61).run()
    assert not at.file_uploader[0].disabled
    at.file_uploader[0].set_value(("trace.csv", b"4,5,6", "text/csv")).run()
    assert at.number_input[0].value is None and not at.checkbox[0].value
    assert not at.dataframe and not at.exception


def test_local_access_is_opt_in(monkeypatch):
    monkeypatch.delenv("BIOMED_ENABLE_LOCAL_DATA", raising=False)
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    at.radio[0].set_value("Local recording").run()
    assert "disabled" in at.info[0].value
    assert not at.dataframe and not at.exception


def test_upload_transport_includes_multipart_overhead():
    from biomed.inference import MAX_BYTES

    config = tomllib.loads((ROOT / ".streamlit/config.toml").read_text(encoding="utf-8"))
    assert config["server"]["address"] == "127.0.0.1"
    assert config["browser"]["gatherUsageStats"] is False
    assert config["client"]["showErrorDetails"] == "none"
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    at.radio[0].set_value("Upload").run()
    file_limit = at.file_uploader[0].proto.max_upload_size_mb
    assert file_limit * 1024**2 == MAX_BYTES
    assert config["server"]["maxUploadSize"] == file_limit + 1


def test_internal_errors_do_not_expose_values(monkeypatch):
    from biomed import demo

    def failed_feature(*args):
        raise ValueError("private-recording-marker")

    monkeypatch.setattr(demo, "score_record", failed_feature)
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at.exception and not at.dataframe
    assert "No result" in at.error[0].value
    assert "private-recording-marker" not in at.error[0].value


def test_extreme_scores_preserve_nonzero_mass(monkeypatch):
    import numpy as np
    from biomed import demo

    def near_one(bundle, data):
        return (np.tile([1e-6, 1 - 1e-6], (len(data.rows), 1)),
                np.ones(len(data.rows), dtype=int))

    monkeypatch.setattr(demo, "score_record", near_one)
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not at.exception and not at.error
    panel = next(h.proto.body for h in at.get("html") if "Uncalibrated model scores" in h.proto.body)
    assert "&gt;0.9999" in panel and "&lt;0.0001" in panel
    assert "&lt;0.001" in panel and "&gt;0.999" in panel
    assert (at.dataframe[0].value["Other"] == 1e-6).all()
