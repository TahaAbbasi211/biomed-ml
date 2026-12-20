"""Content identities and bounded local cache writes for trusted research inputs."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import tempfile
import warnings

import numpy as np

from .data import SignalBatch


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def code_digest(paths):
    """Treat CRLF and LF checkouts of Python files alike."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        source = path.read_bytes().replace(b"\r\n", b"\n")
        key = path.relative_to(Path(__file__).parent).as_posix()
        digest.update(key.encode() + b"\0" + hashlib.sha256(source).digest())
    return digest.hexdigest()


def arrays_digest(*values):
    """Hash ordered inputs with shapes and dtypes, copying at most one block."""
    digest = hashlib.sha256()
    for value in values:
        if value is None:
            digest.update(b"null")
            continue
        if isinstance(value, SignalBatch):
            value = (value.signals, value.aux, value.signal_names, value.aux_names)
            digest.update(arrays_digest(*value).encode())
            continue
        a = np.asarray(value)
        digest.update(json.dumps([a.shape, a.dtype.str]).encode())
        if a.dtype.hasobject:
            digest.update(json.dumps(a.tolist(), allow_nan=False).encode())
        elif a.size:
            for block in np.nditer(a, flags=["external_loop", "buffered"],
                                   order="C", buffersize=65536):
                digest.update(block.tobytes())
    return digest.hexdigest()


def cache_identity(root, files, loader, settings, dependencies):
    """Bind the ordered file list, decoding code and package versions to the key."""
    metadata = dict(settings, root_sha256=hashlib.sha256(str(root.resolve()).encode()).hexdigest(),
                    files=[(f.relative_to(root).as_posix(), file_digest(f)) for f in files],
                    code=code_digest([Path(loader), Path(__file__)]),
                    versions={name: version(name) for name in dependencies})
    encoded = json.dumps(metadata, sort_keys=True, allow_nan=False)
    return encoded, hashlib.sha256(encoded.encode()).hexdigest()[:32]


def write_cache(path, meta, **arrays):
    """Publish a complete file without replacing a concurrent writer or evicting old caches."""
    size = sum(a.nbytes for a in arrays.values())
    if size > 512 * 1024**2 or shutil.disk_usage(path.parent).free < size + 256 * 1024**2:
        warnings.warn("Skipping cache write due to size or free-space limit", stacklevel=2)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        temporary = Path(temp) / path.name
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays, meta=meta, checksum=arrays_digest(*arrays.values()))
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        except OSError as exc:
            warnings.warn(f"Skipping cache publication: {exc.strerror}", stacklevel=2)


def read_cache(path, meta, *keys):
    with np.load(path, allow_pickle=False) as archive:
        if (len(archive.files) != len(keys) + 2
                or set(archive.files) != {*keys, "meta", "checksum"}
                or str(archive["meta"]) != meta):
            raise ValueError(f"Unexpected cache schema or inputs in {path.name}")
        values = tuple(archive[k] for k in keys)
        if str(archive["checksum"]) != arrays_digest(*values):
            raise ValueError(f"Cache integrity check failed for {path.name}")
        return values
