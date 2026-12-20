"""Plan, acquire or process the frozen CHB-MIT background pilot."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets.chbmit import DEFAULT_ROOT
from biomed.datasets.chbmit_pilot import (
    acquire_background, extract_pilot, frozen_plan_json, pilot_plan,
)

OUTPUTS = ROOT / "outputs/part2"
BACKGROUND = OUTPUTS / "background-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "fetch", "extract"))
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(OUTPUTS.resolve()) or run.is_relative_to(BACKGROUND.resolve()):
        parser.error("Choose a run under outputs/part2/ outside background-v1/")
    plan = pilot_plan(args.root, args.metadata)
    encoded = frozen_plan_json(plan)
    lock = run / "plan.json"
    if args.stage == "plan":
        run.mkdir(parents=True, exist_ok=True)
        with lock.open("x", encoding="utf-8", newline="\n") as out:
            out.write(encoded)
        print(f"Frozen {len(plan['records'])} recordings")
        return
    if lock.read_text(encoding="utf-8") != encoded:
        parser.error("Plan differs from pinned selection. Use a fresh run.")
    if args.stage == "extract":
        extract_pilot(plan, args.root, BACKGROUND, run / "features")
        return
    for row in plan["records"]:
        if row["annotation"] == "zero_declared":
            status = acquire_background(row, BACKGROUND)
            print(row["record"], status, flush=True)


if __name__ == "__main__":
    main()
