"""Build a local CHB-MIT inventory using existing files only."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets.chbmit import DEFAULT_ROOT
from biomed.datasets.chbmit_manifest import build_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--metadata", type=Path, required=True,
                        help="Directory holding the release lists and any missing summaries")
    parser.add_argument("--output", type=Path, required=True, help="New local JSON file")
    args = parser.parse_args()
    target = args.output.resolve()
    if not target.is_relative_to((ROOT / "outputs/part2").resolve()):
        parser.error("Use a new path under outputs/part2/")
    if target.exists():
        parser.error("Refusing to overwrite an existing inventory")
    report = build_manifest(args.root, args.metadata)
    data = json.dumps(report, allow_nan=False, indent=2)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as out:
        out.write(data + "\n")
    print(json.dumps(report["summary"], indent=2))
    if report["summary"]["local_with_issues"]:
        raise SystemExit("Local files require review. See the saved inventory.")


if __name__ == "__main__":
    main()
