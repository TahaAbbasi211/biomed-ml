"""Plot a local, time-resolved flag review from verified quality archives."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


def review_matrix(directory):
    """Count flagged channels per complete window, keeping each recording separate."""
    directory = Path(directory)
    report = json.loads((directory / "quality.json").read_bytes())
    if report["schema"] != "chbmit-qc-v1":
        raise ValueError("Unexpected quality schema")
    rows = report["records"]
    counts = np.full((len(rows), max(r["windows"] for r in rows)), np.nan)
    for i, row in enumerate(rows):
        path = directory / (Path(row["record"]).name + ".quality.npz")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["quality_sha256"]:
            raise ValueError(f"Quality archive checksum mismatch: {path.name}")
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            flags = data["flags"]
            if (data["record"].item() != row["record"] or data["subject"].item() != row["subject"]
                    or flags.shape != (row["windows"], len(report["channels"]))):
                raise ValueError("Quality archive alignment failure")
            counts[i, :len(flags)] = np.count_nonzero(flags, axis=1)
    return report, counts


def plot_quality(directory, output):
    report, counts = review_matrix(directory)
    rows = report["records"]
    seconds = report["window_samples"] / report["fs"]
    colors = ["#eef3f6", "#9cd7d0", "#359c9d", "#196584", "#142a51"]
    cmap = ListedColormap(colors)
    cmap.set_bad("#d7d9de")
    norm = BoundaryNorm([0, 1, 2, 5, 10, 19], len(colors))
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(13, 11), width_ratios=(6, 1.25), sharey=True)
    fig.subplots_adjust(left=.115, right=.965, top=.874, bottom=.105, wspace=.045)
    fig.text(.028, .956, "CHB-MIT   /   Raw EEG quality review", fontsize=20, weight="bold")
    fig.text(.028, .928, "Flagged channels per 4-second window   •   Each row starts at its own EDF onset"
             "   •   All windows retained", fontsize=11)
    minutes = counts.shape[1] * seconds / 60
    ax.imshow(counts, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
              extent=(0, minutes, len(rows), 0))
    labels = []
    for i, row in enumerate(rows):
        labels.append(Path(row["record"]).stem)
        for start, end in row["events"]:
            ax.plot(np.array([start, end]) / (60 * report["fs"]), [i + .5] * 2,
                    color="#ed5925", lw=4, solid_capstyle="butt")
        if i and rows[i-1]["subject"] != row["subject"]:
            ax.axhline(i, color="white", lw=2)
    ax.set_yticks(np.arange(len(rows)) + .5, labels, fontsize=9)
    ax.set_xlabel("Minutes from recording start", labelpad=9)
    fractions = np.array([100 * r["flagged_windows"] / r["windows"] for r in rows])
    bars.barh(np.arange(len(rows)) + .5, fractions, height=.67, color="#196584")
    for i, value in enumerate(fractions):
        bars.text(value + 2, i + .5, f"{value:.1f}%", va="center", fontsize=8)
    bars.set_xlim(0, 125)
    bars.set_xticks([])
    bars.tick_params(left=False)
    bars.set_title("Any flag", fontsize=10, loc="left")
    for axis in (ax, bars):
        axis.spines[:].set_visible(False)
    handles = [Patch(color=c, label=t) for c, t in zip(colors, ["0", "1", "2–4", "5–9", "10–18"])]
    handles += [Patch(color="#d7d9de", label="Outside file"), Patch(color="#ed5925", label="Seizure")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.105, .914),
               ncol=len(handles), frameon=False, fontsize=9)
    fig.text(.028, .027, "Review prompts only. A flag can coincide with seizure activity."
             " Blank time between recordings is excluded.", fontsize=10)
    try:
        with Path(output).open("xb") as stream:
            fig.savefig(stream, format="png", dpi=180)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1] / "outputs/part2"
    if not args.directory.resolve().is_relative_to(base.resolve()):
        parser.error("Use a local quality run under outputs/part2/")
    plot_quality(args.directory, args.directory / "quality_review.png")
