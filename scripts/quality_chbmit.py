"""Audit CHB-MIT background-v1 and prepare the chronological window index."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets.chbmit import DEFAULT_ROOT
from biomed.datasets.chbmit_pilot import pilot_plan
from biomed.datasets.chbmit_quality import fetch_sidecars, quality_report

OUTPUTS = ROOT / "outputs/part2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True, help="Completed pilot run directory")
    parser.add_argument("--summary-sha256", required=True, help="Trusted digest of features/summary.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch-annotations", action="store_true",
                        help="Fetch missing pinned WFDB sidecars only")
    args = parser.parse_args()
    sidecars = OUTPUTS / "annotations-v1"
    background = OUTPUTS / "background-v1"
    output = args.output.resolve()
    if (output.exists() or not output.is_relative_to(OUTPUTS.resolve())
            or any(output.is_relative_to(p.resolve()) for p in (sidecars, background, args.pilot))):
        parser.error("Choose a fresh output directory under outputs/part2/ outside the inputs")
    plan = pilot_plan(args.root, args.metadata)
    if args.fetch_annotations:
        fetch_sidecars(plan, args.root, args.metadata, sidecars)
    report = quality_report(plan, args.pilot, args.root, background, args.metadata,
                            sidecars, output, args.summary_sha256)
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
