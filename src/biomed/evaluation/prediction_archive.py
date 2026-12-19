"""Bind ordered prediction archives to a separately retained run manifest."""
import hashlib
import io
import json
import re
from contextlib import contextmanager

import numpy as np


# Recorded by the two original Part 1C DS1 analyses before the review.
# These references establish continuity only from those analyses onward.
LEGACY_DS1 = {
    "hist_gb.npz": "31b18453bb80498817a2516aa022a0ec4e2bcc044778a843fca5560f17e3f367",
    "logreg.npz": "1bd7555dfffccc811657edc54888c22f6eed6ff11f7079c6663307eca4c8c4fb",
    "rf.npz": "cfb48e6766c5846d3402a5fd8e14d682579b1d17c21f06d9a021aa82f038e5f9",
}


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save_predictions(path, arrays):
    """Hash the exact NPZ payload containing identities, folds, labels and outputs."""
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    payload = buffer.getbuffer()
    digest = hashlib.sha256(payload).hexdigest()
    with path.open("xb") as stream:
        stream.write(payload)
    return digest


def write_manifest(run, summary, hashes):
    """Keep manifests outside the prediction directory. Retain the printed pin separately."""
    folder = run.parent / "manifests"
    folder.mkdir(exist_ok=True)
    manifest = dict(version=1, files=hashes, summary_sha256=hashlib.sha256(_encode(summary)).hexdigest())
    payload = _encode(manifest)
    pin = hashlib.sha256(payload).hexdigest()
    with (folder / f"{run.name}.json").open("xb") as stream:
        stream.write(payload)
    print("Prediction manifest SHA256", pin, flush=True)
    return pin


def archive_hashes(run, summary, pin=None):
    """Trust a generation-time pin or the reviewed legacy DS1 file set only."""
    if pin is None:
        if summary.get("subset") != "DS1":
            raise ValueError("A trusted manifest SHA256 is required")
        return LEGACY_DS1.copy()
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Invalid manifest SHA256")
    payload = (run.parent / "manifests" / f"{run.name}.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != pin:
        raise ValueError("Prediction manifest digest mismatch")
    manifest = json.loads(payload)
    if (manifest["version"] != 1
            or manifest["summary_sha256"] != hashlib.sha256(_encode(summary)).hexdigest()):
        raise ValueError("Prediction manifest version or summary mismatch")
    return manifest["files"]


@contextmanager
def verified_predictions(path, hashes):
    """Verify before decompression and parse exactly the bytes that were checked."""
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != hashes.get(path.name):
        raise ValueError(f"Unverified prediction archive {path.name}. Check the generation manifest SHA256")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        yield data
