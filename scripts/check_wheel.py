"""Exercise installed CLI entry points outside the checkout, using synthetic data only."""
import argparse
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import pkgutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

import biomed
from biomed.datasets.heart import FEATURE_COLUMNS
from biomed.runs import verify_run


def smoke(root):
    scripts = Path(sysconfig.get_path("scripts"))
    if Path(sys.prefix).resolve() not in Path(biomed.__file__).resolve().parents:
        raise RuntimeError("Run with a wheel installed inside an isolated environment")
    for module in pkgutil.walk_packages(biomed.__path__, "biomed."):
        importlib.import_module(module.name)

    def cli(name, *args):
        path = scripts / (name + (".exe" if sys.platform == "win32" else ""))
        subprocess.run([str(path), *args], cwd=root, check=True)

    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.integers(1, 4, (60, 13)), columns=FEATURE_COLUMNS)
    df["target"] = [0, 1] * 30
    df.to_csv(root / "heart.csv", index=False)
    cfg = dict(experiment="smoke", dataset=dict(name="heart_cleveland", params=dict(path="heart.csv")),
               features=[dict(name="raw")], model=dict(name="logreg"), cv=dict(grouped=False, n_splits=3))
    (root / "smoke.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    cli("biomed-run", "smoke.yaml", "--output-dir", "original")
    cli("biomed-verify", "original/smoke", "--replay-to", "replay")
    verify_run(root / "replay/smoke")
    cli("biomed-train", "smoke.yaml")
    from biomed.inference import load_bundle, predict_proba
    bundle = load_bundle(root / "models/smoke.joblib")
    p = predict_proba(bundle, df[FEATURE_COLUMNS].to_numpy())
    np.testing.assert_allclose(p.sum(axis=1), 1)
    manifest = json.loads((root / "original/smoke/manifest.json").read_bytes())
    print("Wheel", version("biomed"), "verified", len(manifest["partitions"]), "folds")


def explain():
    from sklearn.ensemble import RandomForestClassifier
    from biomed.explain import shap_tree_importance

    x = np.arange(60).reshape(20, 3)
    model = RandomForestClassifier(n_estimators=5, random_state=42).fit(x, x[:, 0] > 30)
    df, message = shap_tree_importance(model, x, list("abc"))
    if (df is None or len(df) != 3 or not np.isfinite(df.mean_abs_shap).all()
            or df.mean_abs_shap.sum() <= 0):
        raise RuntimeError(f"TreeSHAP failed: {message}")
    print("SHAP", version("shap"), message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shap", action="store_true")
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.parent) as temp:
        smoke(Path(temp))
    if args.shap:
        explain()
