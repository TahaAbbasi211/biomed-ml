"""Plot held-out patient results locally, without reading EEG or fitting a model."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot(directory):
    """Use one row per held-out patient in the same order across all columns."""
    root = Path(__file__).resolve().parents[1]
    if (root / "outputs/part3").resolve() not in directory.resolve().parents:
        raise ValueError("Keep patient figures under outputs/part3/")
    folds = json.loads((directory / "folds.json").read_bytes())
    summary = json.loads((directory / "summary.json").read_bytes())
    subjects = [f["test"] for f in folds]
    if len(set(subjects)) != len(folds) or len(folds) != summary["outer_folds"]:
        raise ValueError("Incomplete or duplicate patient results")
    panels = [
        ("sensitivity", "Events detected (%)", 100),
        ("false_per_h", "False alarms / hour", 1),
        ("median_latency_s", "Median delay (s)", 1),
        ("time_in_warning", "Time in warning (%)", 100),
    ]
    colors = ["#2563a6", "#bd480b"]
    markers = ["o", "D"]
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 5.8), sharey=True)
    y = np.arange(len(folds))
    for ax, (key, title, scale) in zip(axes, panels):
        ax.set_title(title, fontsize=11, loc="left", weight="bold", pad=12)
        for i, policy in enumerate(("fixed", "nested")):
            values = [f["policies"][policy]["summary"][key] for f in folds]
            x = np.asarray(values, dtype=float) * scale
            ax.scatter(x, y + (i - .5) * .27, s=33, color=colors[i], marker=markers[i])
        if key == "sensitivity":
            ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_axisbelow(True)
        ax.grid(axis="both", color="#e1e7ec", linewidth=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9)
    axes[0].set_yticks(y, subjects)
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.085, right=.985, bottom=.16, top=.78, wspace=.23)
    fig.text(.035, .918, "CHB-MIT   /   Offline event evaluation by held-out patient",
             fontsize=16, weight="bold", color="#162b41")
    handles = [Line2D([], [], marker=m, color=c, linestyle="none", label=label)
               for c, m, label in zip(colors, markers, ("Fixed 0.50", "Inner patient selection"))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.025, .9),
               ncol=2, frameon=False, handletextpad=.3)
    fig.text(.035, .04, "Each row includes all complete windows. Missing delay markers indicate "
             "no detections. Delays use offline window ends.", fontsize=10)
    path = directory / "patients.png"
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
