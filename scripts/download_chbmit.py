"""Download the 10-patient seizure-bearing CHB-MIT scalp EEG cohort from PhysioNet."""
import argparse
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets.chbmit import DEFAULT_COHORT_FILES, DEFAULT_PATIENTS, DEFAULT_ROOT  # noqa: E402

BASE_URL = "https://physionet.org/files/chbmit/1.0.0"


def _remote_size(url, retries=5, timeout=30):
    req = urllib.request.Request(url, method="HEAD")
    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                cl = resp.headers.get("Content-Length")
                return int(cl) if cl is not None else None
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"HEAD failed for {url}: {last_err}") from last_err


def download_file(url, dest, retries=5, timeout=90):
    """Download `url` atomically via `.part` temp file, skipping matching local files."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    expected = _remote_size(url, retries=retries, timeout=30)
    if dest_path.exists():
        local_sz = dest_path.stat().st_size
        if expected is not None and local_sz == expected:
            return dest_path, local_sz, True
        if expected is None and local_sz > 0:
            return dest_path, local_sz, True

    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp, part_path.open("wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            part_size = part_path.stat().st_size
            if expected is not None and part_size != expected:
                raise IOError(
                    f"Incomplete download for {dest_path.name}: expected {expected} B, got {part_size} B"
                )
            part_path.replace(dest_path)
            return dest_path, part_size, False
        except Exception as exc:
            last_err = exc
            if part_path.exists():
                part_path.unlink()
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed downloading {url}: {last_err}") from last_err


def download_chbmit_cohort(out_dir=DEFAULT_ROOT, patients=DEFAULT_PATIENTS, workers=4):
    """Download summary + EDF files for the requested CHB-MIT patients."""
    out_root = Path(out_dir)
    jobs = []
    for pid in patients:
        if pid not in DEFAULT_COHORT_FILES:
            raise ValueError(
                f"Unknown cohort patient '{pid}'. Available: {list(DEFAULT_COHORT_FILES)}"
            )
        summary_name = f"{pid}-summary.txt"
        jobs.append((f"{BASE_URL}/{pid}/{summary_name}", out_root / pid / summary_name))
        for edf_name in DEFAULT_COHORT_FILES[pid]:
            jobs.append((f"{BASE_URL}/{pid}/{edf_name}", out_root / pid / edf_name))

    total_bytes = 0
    downloaded_bytes = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        fut_map = {ex.submit(download_file, url, dest): dest for url, dest in jobs}
        for fut in as_completed(fut_map):
            dest_path, size_b, skipped = fut.result()
            total_bytes += size_b
            if not skipped:
                downloaded_bytes += size_b
            status = "SKIP" if skipped else "GET "
            print(f"[{status}] {dest_path.relative_to(out_root)} ({size_b / 1e6:.2f} MB)", flush=True)

    return {
        "out_dir": str(out_root),
        "n_files": len(jobs),
        "total_mb": round(total_bytes / 1e6, 2),
        "downloaded_mb": round(downloaded_bytes / 1e6, 2),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download the 10-patient CHB-MIT seizure cohort from PhysioNet."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--patients", nargs="+", default=list(DEFAULT_PATIENTS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    stats = download_chbmit_cohort(
        out_dir=args.out_dir, patients=args.patients, workers=args.workers
    )
    print(
        f"Done: {stats['n_files']} files in {stats['out_dir']} "
        f"(total {stats['total_mb']:.2f} MB, newly downloaded {stats['downloaded_mb']:.2f} MB)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
