"""Check a source checkout without reading patient data or training any models."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from biomed import pipeline
from scripts.check_release import check_notebooks


def check_configs(folder):
    """Validate experiment definitions, stopping before loading or fitting."""
    paths = sorted(folder.glob("*.yaml"))
    if not paths:
        raise ValueError(f"No YAML experiments in {folder}")
    for path in paths:
        cfg = pipeline.load_config(path)
        dataset = pipeline.build_dataset(cfg["dataset"])
        pipeline.build_features(cfg["features"], dataset)
        pipeline.make_model_factory(cfg)()
    return len(paths)


def main():
    count = check_configs(ROOT / "configs")
    print(f"Validated {count} experiment configurations and constructors.")
    app = ROOT / "app" / "streamlit_app.py"
    compile(app.read_bytes(), str(app), "exec")
    check_notebooks()
    print("Checked app syntax and notebook portability. No experiments executed.")


if __name__ == "__main__":
    main()
