"""Download only the locked public Part 7 subset, with bounded reads and SHA-256 checks."""
import argparse
import hashlib
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

from biomed.datasets.external import (
    INVENTORIES, PATIENT_FILE, SIENA, digest, holters, inventory, siena_files,
)

ROOT = Path(__file__).resolve().parents[1]
HOST = "https://physionet.org/files/"
PROJECT = {"inc": "incartdb", "siena": "siena-scalp-eeg"}
EDF_BYTES = {"PN00-4": 75344896, "PN05-4": 186721792, "PN06-5": 228171264, "PN12-3": 91664896}


def read_chunk(url, start, end, size):
    """Retry transport failures only. Reject unexpected ranges and oversized responses."""
    headers = {"Range": f"bytes={start}-{end}"} if size else {}
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=100) as response:
                if size and (response.status != 206 or
                             response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
                    raise ValueError("Unexpected server range")
                data = response.read(end - start + 2)
                if (size and len(data) != end - start + 1) or len(data) > end - start + 1:
                    raise ValueError("Invalid response size")
                return data
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def fetch(path, url, expected, size=None):
    """Allow restart of partial fixed-size files. Never overwrite completed inputs."""
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"Existing file failed verification: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if size is None:
        data = read_chunk(url, 0, 65535, None)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected metadata: {path.name}")
        with path.open("xb") as f:
            f.write(data)
        return
    partial = path.with_suffix(path.suffix + ".part")
    with partial.open("ab") as f:
        while f.tell() < size:
            end = min(size, f.tell() + 8 * 1024**2) - 1
            f.write(read_chunk(url, f.tell(), end, size))
    if digest(partial) != expected or path.exists():
        raise ValueError(f"Digest or destination conflict: {path.name}")
    partial.rename(path)


def acquire(root, key):
    """Use only the two pinned manifests. Resolve the first recording per Holter."""
    base = HOST + PROJECT[key] + "/1.0.0/"
    fetch(root / (key + "_SHA256SUMS.txt"), base + "SHA256SUMS.txt", INVENTORIES[key])
    checks = inventory(root, key)
    folder = root / key
    if key == "inc":
        fetch(folder / PATIENT_FILE, base + PATIENT_FILE, checks[PATIENT_FILE])
        for record in holters((folder / PATIENT_FILE).read_text()):
            for ext in (".hea", ".atr", ".dat"):
                name = record + ext
                fetch(folder / name, base + name, checks[name], 11102400 if ext == ".dat" else None)
            print("Verified", record, flush=True)
    else:
        for record in SIENA:
            edf, info = siena_files(record)
            fetch(folder / info, base + info, checks[info])
            fetch(folder / edf, base + edf, checks[edf], EDF_BYTES[record])
            print("Verified", record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=list(PROJECT), required=True)
    args = parser.parse_args()
    if (ROOT / "outputs/part7").resolve() not in args.root.resolve().parents:
        parser.error("Choose a local directory below outputs/part7")
    acquire(args.root, args.dataset)
