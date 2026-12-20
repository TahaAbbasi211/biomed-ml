"""Verify local biomed release candidates against a trusted checkout.

Read wheel and sdist members without extracting them. The optional installed
check uses only repository-pinned bundles and synthetic signals. Digests
identify bytes relative to this checkout and do not authenticate a publisher.
"""
import argparse
import base64
import configparser
import csv
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import sys
import tarfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
NAME = f"biomed-{PROJECT['version']}"
INFO = NAME + ".dist-info"
RECORD = INFO + "/RECORD"
WHEEL = NAME + "-py3-none-any.whl"
SDIST = NAME + ".tar.gz"
WHEEL_META = {"METADATA", "WHEEL", "entry_points.txt", "licenses/LICENSE", "top_level.txt", "RECORD"}
SOURCE_META = {"PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt",
               "requires.txt", "top_level.txt"}
SOURCE_FILES = {"LICENSE", "README.md", "MANIFEST.in", "pyproject.toml"}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def check_record(files):
    """Require one accurate RECORD row for every member, including RECORD itself."""
    seen = set()
    for path, checksum, size in csv.reader(io.StringIO(files[RECORD].decode())):
        if path in seen or path not in files:
            raise ValueError("Duplicate or unknown RECORD entry")
        seen.add(path)
        if path == RECORD:
            if checksum or size:
                raise ValueError("Unexpected RECORD self-digest")
            continue
        data = files[path]
        encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        if size != str(len(data)) or checksum != "sha256=" + encoded:
            raise ValueError(f"Incorrect RECORD digest or size for {path}")
    if seen != files.keys():
        raise ValueError("Incomplete wheel RECORD")


def require_members(names, expected):
    if len(names) != len(set(names)) or set(names) != expected:
        raise ValueError("Missing, duplicate or unexpected package member")


def check_metadata(metadata, entries):
    message = BytesParser().parsebytes(metadata)
    if any(message.get_all(field) != [PROJECT[key]] for field, key in
           [("Name", "name"), ("Version", "version"), ("Requires-Python", "requires-python"),
            ("Summary", "description")]):
        raise ValueError("Distribution identity differs from pyproject.toml")
    if (message.get_all("License-Expression") != ["MIT"]
            or message.get_all("License-File") != ["LICENSE"]):
        raise ValueError("Expected MIT license metadata and LICENSE")
    extras = PROJECT["optional-dependencies"]
    requirements = PROJECT["dependencies"] + [
        f'{spec}; extra == "{extra}"' for extra, specs in extras.items() for spec in specs
    ]
    if (sorted(message.get_all("Requires-Dist", [])) != sorted(requirements)
            or sorted(message.get_all("Provides-Extra", [])) != sorted(extras)):
        raise ValueError("Dependency metadata differs from pyproject.toml")
    scripts = configparser.ConfigParser(interpolation=None)
    scripts.optionxform = str  # CLI names are case-sensitive on Linux.
    scripts.read_string(entries.decode())
    if (scripts.defaults() or scripts.sections() != ["console_scripts"]
            or dict(scripts["console_scripts"]) != PROJECT["scripts"]):
        raise ValueError("Unexpected console scripts")


def compare(name, blob, reference):
    if blob.replace(b"\r\n", b"\n") != reference.read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError(f"Content differs from checkout for {name}")


def verify_dist(dist):
    """Reject extra distributions, data, caches, links and mismatched source."""
    require_members([path.name for path in dist.iterdir()], {WHEEL, SDIST})
    if any(path.is_symlink() or not path.is_file() for path in dist.iterdir()):
        raise ValueError("Expected regular distribution files")
    src = ROOT / "src"
    modules = {p.relative_to(src).as_posix(): p for p in (src / "biomed").rglob("*.py")}
    with zipfile.ZipFile(dist / WHEEL) as archive:
        require_members(archive.namelist(), set(modules) | {f"{INFO}/{m}" for m in WHEEL_META})
        # Some ZIP writers store permissions without a file type.
        if any(stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)
               for item in archive.infolist()):
            raise ValueError("Unexpected link or special wheel member")
        files = {path: archive.read(path) for path in archive.namelist()}
    check_record(files)
    wheel = BytesParser().parsebytes(files[INFO + "/WHEEL"])
    if (wheel.get_all("Wheel-Version") != ["1.0"] or wheel.get_all("Root-Is-Purelib") != ["true"]
            or wheel.get_all("Tag") != ["py3-none-any"]):
        raise ValueError("Unexpected wheel format or compatibility tag")
    check_metadata(files[INFO + "/METADATA"], files[INFO + "/entry_points.txt"])
    compare("license", files[INFO + "/licenses/LICENSE"], ROOT / "LICENSE")
    for name, ref in modules.items():
        compare(name, files[name], ref)

    refs = {f"src/{name}": ref for name, ref in modules.items()}
    refs.update({name: ROOT / name for name in SOURCE_FILES})
    allowed = set(refs) | {"setup.cfg", "PKG-INFO"} | {"src/biomed.egg-info/" + m for m in SOURCE_META}
    expected = {NAME + "/" + key for key in allowed}
    folders = {d.as_posix() for path in expected for d in Path(path).parents if d.name}
    with tarfile.open(dist / SDIST, "r:gz") as archive:
        regular = []
        for item in archive:
            if item.isdir() and item.name in folders:
                continue
            if not item.isfile():
                raise ValueError("Unexpected link or special source archive member")
            regular.append(item.name)
        require_members(regular, expected)
        contents = {key: archive.extractfile(NAME + "/" + key).read() for key in allowed}
    for name, ref in refs.items():
        compare(name, contents[name], ref)
    # This project has no setup.cfg. Only setuptools' neutral version settings
    # belong in the generated file used by the second build.
    setup = configparser.ConfigParser(interpolation=None)
    setup.read_string(contents["setup.cfg"].decode())
    if (setup.defaults() or setup.sections() != ["egg_info"]
            or dict(setup["egg_info"]) != {"tag_build": "", "tag_date": "0"}):
        raise ValueError("Unexpected source build configuration")
    check_metadata(contents["PKG-INFO"], contents["src/biomed.egg-info/entry_points.txt"])
    payload = {NAME + "/" + key: digest(value) for key, value in contents.items()}
    return dict(modules=len(modules), wheel_sha256=digest((dist / WHEEL).read_bytes()),
                sdist_sha256=digest((dist / SDIST).read_bytes()),
                sdist_payload_sha256=digest(json.dumps(payload, sort_keys=True).encode()))


def check_notebooks():
    """Prevent reintroducing absolute workstation paths in saved notebook cells."""
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        text = path.read_text(encoding="utf-8")
        json.loads(text)
        if re.search(r"(?i)\b[a-z]:[\\/](?!/)|/users/|/home/|file://", text):
            raise ValueError(f"Local path in {path.name}")


def installed_examples():
    """Exercise reviewed demo bytes through the installed wheel outside the source path."""
    from importlib.metadata import version

    import biomed
    import numpy as np
    from biomed import demo

    package = Path(biomed.__file__).resolve().parent
    if (not sys.flags.isolated or sys.prefix == sys.base_prefix
            or Path(sys.prefix).resolve() not in package.parents or version("biomed") != PROJECT["version"]):
        raise ValueError("Use python -I in a clean virtual environment with the installed wheel")
    source = ROOT / "src/biomed"
    expected = {p.relative_to(source) for p in source.rglob("*.py")}
    require_members([p.relative_to(package) for p in package.rglob("*.py")], expected)
    for rel in expected:
        compare(rel, (package / rel).read_bytes(), source / rel)
    rows = {}
    for kind, expected in {"EEG": (12, 2, 3), "ECG": (13, 4, 15)}.items():
        spec = demo.CONTRACTS[kind]
        blob = (ROOT / "models" / (spec.experiment + ".joblib")).read_bytes()
        bundle = demo.reviewed_bundle(kind, blob)
        p, decisions = demo.score_record(bundle, demo.example(kind))
        frames = demo.replay(kind, 12)[2]
        if (*p.shape, len(frames)) != expected or any(f.available_at > end for f, end in frames):
            raise ValueError(f"Unexpected {kind} demo dimensions or timing")
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-8, rtol=0)
        rows[kind] = dict(bundle_sha256=digest(blob), examples=len(decisions), replay_frames=len(frames))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="Directory holding exactly one wheel and its source tarball")
    parser.add_argument("--installed", action="store_true", help="Check the installed package and both demos")
    args = parser.parse_args()
    check_notebooks()
    report = {"version": PROJECT["version"], **verify_dist(args.dist)}
    if args.installed:
        report["synthetic"] = installed_examples()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
