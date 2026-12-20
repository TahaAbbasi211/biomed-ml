"""Immutable local experiment directories. Only replay trusted local configurations."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory

from .artifacts import arrays_digest, code_digest, file_digest
from .evaluation._split import json_metadata


def environment():
    packages = {}
    for name in ("biomed", "numpy", "pandas", "scipy", "scikit-learn", "joblib", "wfdb",
                 "PyYAML", "torch", "threadpoolctl"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), system=platform.system(), packages=packages)


def source():
    package = Path(__file__).resolve().parent
    data = dict(code_sha256=code_digest(package.rglob("*.py")), commit=None, dirty=None)
    root = package.parent.parent
    if package.parent.name == "src" and (root / ".git").exists():
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=root, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        try:
            data.update(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
        except (OSError, subprocess.SubprocessError):
            pass
    return data


def population_digest(X, y, groups, metadata):
    """Include actual row order, signals, labels, recording context and patient identities."""
    extra = () if metadata is None else (metadata.subject_ids, metadata.sample_ids)
    return arrays_digest(X, y, groups, *extra)


def local_config(cfg, dataset):
    """Keep local paths in the private run so replay does not depend on the caller's cwd."""
    spec = cfg["dataset"]
    params = dict(spec.get("params", {}))
    for key in ("path", "root"):
        value = getattr(dataset, key, None)
        if isinstance(value, Path):
            params[key] = str(value.resolve())
    return dict(cfg, dataset=dict(spec, params=params))


def _encode(obj):
    def path_only(x):
        if isinstance(x, Path):
            return str(x)
        raise TypeError(f"Unsupported manifest value {type(x)}")
    return json.dumps(json_metadata(obj), indent=2, allow_nan=False, default=path_only) + "\n"


FILES = ("config.json", "summary.json", "folds.csv")
_PAIRS = "__biomed_key_value_pairs__"


def config_document(value):
    """Keep typed mapping keys (e.g. numeric class weights) through JSON replay."""
    if isinstance(value, dict):
        if _PAIRS in value or any(not isinstance(k, str) for k in value):
            return {_PAIRS: [[k, config_document(v)] for k, v in value.items()]}
        return {k: config_document(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [config_document(v) for v in value]
    return value


def _read_config(folder):
    def restore(mapping):
        return dict(mapping[_PAIRS]) if mapping.keys() == {_PAIRS} else mapping
    return json.loads((folder / "config.json").read_bytes(), object_hook=restore)


def publish(folder, cfg, folds, payload, data_digest, expected=None):
    """Publish a complete run by same-filesystem rename after successful serialization."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending-", dir=folder.parent) as temp:
        stage = Path(temp)
        folds.to_csv(stage / "folds.csv", index=False, lineterminator="\n")
        for file, value in (("config.json", config_document(cfg)), ("summary.json", payload)):
            (stage / file).write_bytes(_encode(value).encode())
        files = {f: file_digest(stage / f) for f in FILES}
        manifest = dict(schema=1, experiment=cfg["experiment"],
                        created_utc=datetime.now(timezone.utc).isoformat(),
                        source=source(), environment=environment(), population_sha256=data_digest,
                        partitions=folds.attrs["partitions"], files=files)
        if expected is not None:
            for field in ("population_sha256", "partitions"):
                if manifest[field] != expected[field]:
                    raise ValueError(f"Replay mismatch in {field}")
            for name in ("summary.json", "folds.csv"):
                if files[name] != expected["files"][name]:
                    raise ValueError(f"Replay mismatch in {name}")
            manifest["replayed_config_sha256"] = expected["files"]["config.json"]
        (stage / "manifest.json").write_bytes(_encode(manifest).encode())
        if folder.exists():
            raise FileExistsError(folder)
        stage.rename(folder)


def _check_manifest(manifest, name):
    """Require provenance even for verification without a replay."""
    try:
        src, env = manifest["source"], manifest["environment"]
        created = datetime.fromisoformat(manifest["created_utc"])
        valid = (
            manifest["schema"] == 1 and manifest["experiment"] == name
            and created.utcoffset() == timezone.utc.utcoffset(None)
            and isinstance(manifest["files"], dict) and set(manifest["files"]) == set(FILES)
            and isinstance(manifest["partitions"], list) and manifest["partitions"]
            and re.fullmatch("[0-9a-f]{64}", manifest["population_sha256"])
            and re.fullmatch("[0-9a-f]{64}", src["code_sha256"])
            and (src["commit"] is None or re.fullmatch("[0-9a-f]{40,64}", src["commit"]))
            and (src["dirty"] is None or type(src["dirty"]) is bool)
            and all(isinstance(env[k], str) and env[k] for k in ("python", "system"))
            and all(isinstance(env["packages"][k], str) and env["packages"][k]
                    for k in ("numpy", "pandas", "scipy", "scikit-learn"))
        )
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("Invalid run manifest schema, provenance or experiment")


def verify_run(folder):
    """Check a local run against its manifest. This is not a digital signature."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    _check_manifest(manifest, folder.name)
    for name in FILES:
        path = folder / name
        if not path.is_file() or path.is_symlink() or file_digest(path) != manifest["files"][name]:
            raise ValueError(f"Run integrity check failed for {name}")
    cfg = _read_config(folder)
    summary = json.loads((folder / "summary.json").read_bytes())
    if (summary.get("run_schema") != 1 or not isinstance(summary.get("summary"), dict)
            or cfg["experiment"] != folder.name or summary["experiment"] != folder.name
            or summary["partitions"] != manifest["partitions"]
            or summary["population_sha256"] != manifest["population_sha256"]):
        raise ValueError("Inconsistent manifest")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay-to", type=Path, help="New output root for a strict replay")
    args = parser.parse_args(argv)
    manifest = verify_run(args.folder)
    if args.replay_to:
        from .pipeline import run_experiment
        if source()["code_sha256"] != manifest["source"]["code_sha256"]:
            raise ValueError("Replay requires the recorded package source")
        cfg = _read_config(args.folder)
        cfg["output_dir"] = str(args.replay_to)
        run_experiment(cfg, expected=manifest)
        print("Reproduced all partitions, metrics and fold results.")
    else:
        print("Verified", manifest["experiment"])


if __name__ == "__main__":
    main()
