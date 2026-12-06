import py_compile
from pathlib import Path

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
