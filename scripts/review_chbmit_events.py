"""Audit CHB-MIT event errors without fitting models or selecting new settings."""
import argparse
import json
from pathlib import Path

from biomed.evaluation.chbmit_event_review import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--quality-sha256", required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if (root / "outputs/part3").resolve() not in args.output.resolve().parents:
        parser.error("Keep patient review files under outputs/part3/")
    if args.output.exists():
        parser.error("Use a new review directory")
    result, local = review(args.run, args.quality, json.loads(args.plan.read_bytes()),
                           args.quality_sha256, args.archive_sha256)
    args.output.mkdir(parents=True)
    for name, data in (("patients", local), ("review", result)):
        with (args.output / (name + ".json")).open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    for policy in ("fixed", "nested"):
        print(policy, result[policy]["opportunities"], result[policy]["misses"])


if __name__ == "__main__":
    main()
