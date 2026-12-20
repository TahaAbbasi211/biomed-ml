"""Release checks use generated package fixtures and no patient recordings."""
import base64
import hashlib
import io
import json
import tarfile
import zipfile

import pytest

from scripts import check_release as rc


def test_repository_notebooks_are_portable():
    rc.check_notebooks()


@pytest.mark.parametrize("path", [r"C:\Example\work", "/home/example/run", "file:///tmp/work"])
def test_saved_notebook_paths_fail(tmp_path, monkeypatch, path):
    monkeypatch.setattr(rc, "ROOT", tmp_path)
    folder = tmp_path / "notebooks"
    folder.mkdir()
    (folder / "test.ipynb").write_text(json.dumps({"cells": [{"outputs": [path]}]}))
    with pytest.raises(ValueError, match="Local path"):
        rc.check_notebooks()


def make_dist(tmp_path, monkeypatch, fault=None):
    monkeypatch.setattr(rc, "ROOT", tmp_path)
    dist = tmp_path / "dist"
    dist.mkdir()
    source = tmp_path / "src/biomed"
    source.mkdir(parents=True)
    (source / "__init__.py").write_bytes(b"# module\r\n")
    for name in rc.SOURCE_FILES:
        (tmp_path / name).write_bytes(b"fixture")
    project = rc.PROJECT
    fields = [f"Name: {project['name']}", f"Version: {project['version']}",
              f"Requires-Python: {project['requires-python']}", f"Summary: {project['description']}"]
    fields.append("License-Expression: " + ("Apache-2.0" if fault == "license" else "MIT"))
    if fault != "license_file":
        fields.append("License-File: LICENSE")
    fields.extend("Requires-Dist: " + req for req in project["dependencies"])
    for extra, specs in project["optional-dependencies"].items():
        fields.append(f"Provides-Extra: {extra}")
        fields.extend(f'Requires-Dist: {spec}; extra == "{extra}"' for spec in specs)
    metadata = "\n".join(fields).encode()
    entries = ("[console_scripts]\n" + "\n".join(f"{k} = {v}" for k, v in project["scripts"].items())).encode()
    wheel = {rc.INFO + "/" + key: b"fixture" for key in rc.WHEEL_META}
    wheel[rc.INFO + "/METADATA"] = metadata
    wheel[rc.INFO + "/WHEEL"] = b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    wheel[rc.INFO + "/entry_points.txt"] = entries
    wheel["biomed/__init__.py"] = b"# module\n"
    if fault == "extra":
        wheel["models/demo.joblib"] = b"unexpected"
    if fault == "script":
        wheel[rc.INFO + "/entry_points.txt"] += b"\nother = biomed.train:main"
    if fault == "case":
        wheel[rc.INFO + "/entry_points.txt"] = entries.replace(b"biomed-run", b"BIOMED-RUN")
    if fault == "tag":
        wheel[rc.INFO + "/WHEEL"] += b"Tag: cp312-none-win_amd64\n"
    if fault == "dependency":
        wheel[rc.INFO + "/METADATA"] += b"\nRequires-Dist: other"
    if fault == "changed":
        wheel["biomed/__init__.py"] = b"# different"
    lines = []
    for name, blob in wheel.items():
        if name != rc.RECORD:
            checksum = base64.urlsafe_b64encode(hashlib.sha256(blob).digest()).rstrip(b"=").decode()
            lines.append(f"{name},sha256={checksum},{len(blob)}")
    if fault == "duplicate":
        lines.append(lines[0])
    if fault == "omitted":
        lines.pop()
    wheel[rc.RECORD] = "\n".join(lines + [rc.RECORD + ",,"]).encode()
    if fault == "corrupt":
        wheel[rc.INFO + "/WHEEL"] += b"changed"
    with zipfile.ZipFile(dist / rc.WHEEL, "w") as archive:
        for key, blob in wheel.items():
            member = zipfile.ZipInfo(key)
            if fault == "wheel_link" and key == "biomed/__init__.py":
                member.external_attr = 0o120777 << 16
            archive.writestr(member, blob)
    files = {name: b"fixture" for name in rc.SOURCE_FILES | {"setup.cfg"}}
    files.update({"src/biomed.egg-info/" + name: b"fixture" for name in rc.SOURCE_META})
    files["src/biomed.egg-info/entry_points.txt"] = entries
    files["PKG-INFO"] = metadata
    files["setup.cfg"] = b"[egg_info]\ntag_build = \ntag_date = 0\n"
    if fault == "config":
        files["setup.cfg"] += b"[build]\nbuild_base = other\n"
    files["src/biomed/__init__.py"] = b"# module\n"
    if fault == "private":
        files["outputs/patients.json"] = b"[]"
    with tarfile.open(dist / rc.SDIST, "w:gz") as archive:
        for name, blob in files.items():
            member = tarfile.TarInfo(rc.NAME + "/" + name)
            member.size = len(blob)
            if name == "README.md" and fault == "link":
                member.type = tarfile.SYMTYPE
                member.linkname = "LICENSE"
                member.size = 0
            archive.addfile(member, io.BytesIO(blob))
    return dist


def test_release_content_and_exclusive_directory(tmp_path, monkeypatch):
    dist = make_dist(tmp_path, monkeypatch)
    report = rc.verify_dist(dist)
    assert report["modules"] == 1
    assert report["wheel_sha256"] == hashlib.sha256((dist / rc.WHEEL).read_bytes()).hexdigest()
    (dist / "local.log").touch()
    with pytest.raises(ValueError, match="unexpected"):
        rc.verify_dist(dist)


@pytest.mark.parametrize("fault,reason", [
    ("extra", "unexpected"), ("script", "console scripts"), ("dependency", "Dependency"),
    ("changed", "differs from checkout"), ("duplicate", "Duplicate"), ("omitted", "Incomplete"),
    ("corrupt", "digest"), ("private", "unexpected"), ("link", "special"),
    ("case", "console scripts"), ("tag", "compatibility tag"),
    ("wheel_link", "special wheel"), ("config", "source build configuration"),
    ("license", "license metadata"), ("license_file", "license metadata"),
])
def test_reject_invalid_artifacts(tmp_path, monkeypatch, fault, reason):
    dist = make_dist(tmp_path, monkeypatch, fault)
    with pytest.raises(ValueError, match=reason):
        rc.verify_dist(dist)
