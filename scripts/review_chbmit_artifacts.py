"""Review the frozen CHB-MIT pilot locally. Do not publish raw trace plots."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed.datasets.chbmit import DEFAULT_ROOT
from biomed.datasets.chbmit_artifacts import FS, review_artifacts
from biomed.datasets.chbmit_pilot import pilot_plan

OUTPUTS = ROOT / "outputs/part2"


def plot_review(report, illustrations, output):
    """Compare native-scale traces and channel spectra for private inspection."""
    fig, grid = plt.subplots(len(illustrations), 3, figsize=(14, 10), squeeze=False)
    fig.subplots_adjust(left=.07, right=.985, bottom=.08, top=.88, wspace=.25, hspace=.65)
    fig.text(.02, .958, "CHB-MIT   /   Raw EEG and power spectra", weight="bold", fontsize=18)
    fig.text(.02, .922, "Four-second examples in µV    •    Median PSD across each comparison set"
             "    •    Local inspection only", fontsize=11)
    for axes, review, example in zip(grid, report["comparisons"], illustrations, strict=True):
        limit = max(np.abs(e[1]).max() for e in example.values()) * 1.05
        for axis, group, color in zip(axes[:2], ("target", "reference"), ("#ac411c", "#136386")):
            time, trace, freq, power = example[group]
            axis.plot(np.arange(len(trace)) / FS, trace, lw=.6, color=color)
            axis.set_ylim(-max(1, limit), max(1, limit))
            axis.set_xlim(0, 4)
            axis.set_title(f"{group.title()}  ·  {time}–{time+4} s", fontsize=10)
            axes[2].semilogy(freq, np.where(power > 0, power, np.nan), color=color, lw=1.1)
        axes[2].set_title("Median PSD  ·  µV²/Hz", fontsize=10)
        axes[2].set_xlim(1, 100)
        axes[2].axvspan(59, 61, color="#858585", alpha=.15)
        axes[0].set_ylabel(Path(review["record"]).stem + "\n" + review["illustrated_channel"])
        for axis in axes:
            axis.spines[["right", "top"]].set_visible(False)
            axis.tick_params(labelsize=8)
    for axis, title in zip(grid[-1], ("Seconds", "Seconds", "Frequency (Hz)")):
        axis.set_xlabel(title)
    fig.text(.07, .018, "Orange = review interval     Blue = same-record background outside interval"
             "     Shading = 59–61 Hz     Amplitude scales vary between rows.", fontsize=10)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--quality-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    background = OUTPUTS / "background-v1"
    if (output.exists() or not output.is_relative_to(OUTPUTS.resolve())
            or any(output.is_relative_to(p.resolve()) for p in (args.quality, background, args.root))):
        parser.error("Choose a fresh local output directory under outputs/part2/ outside inputs")
    plan = pilot_plan(args.root, args.metadata)
    report, plots = review_artifacts(args.quality, args.quality_sha256, plan, args.root, background)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    output.mkdir(parents=True)
    plot_review(report, plots, output / "private_traces.png")
    with (output / "review.json").open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    print(json.dumps(report["flagged_support"], indent=2))


if __name__ == "__main__":
    main()
