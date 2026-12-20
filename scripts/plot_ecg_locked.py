"""Plot the six paired primary intervals using only the public holdout summary."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot(report, out):
    results = report["protocols"]["strict_patient_disjoint"]["bootstrap"]
    labels = {
        "hist_gb_joint_minus_raw": "HistGB 25",
        "logreg_joint_minus_raw": "Logistic regression",
        "rf_joint_minus_raw": "Random forest",
        "logreg_minus_hist_gb": "Logistic regression",
        "rf_minus_hist_gb": "Random forest",
        "hist_gb_75_minus_hist_gb": "HistGB 75",
    }
    if set(results["differences"]) != set(labels) or results["primary"] != "macro_f1_nsvf":
        raise ValueError("Expected the locked six four-class contrasts")
    ink, faint = "#172d43", "#526779"
    fig, ax = plt.subplots(figsize=(11, 5.2))
    fig.subplots_adjust(left=.30, right=.74, top=.78, bottom=.22)
    fig.text(.035, .91, "MIT-BIH   /   Paired differences in four-class macro-F1",
             fontsize=17, weight="bold", color=ink)
    fig.text(.035, .845, f"DS2_STRICT    •    {results['n_subjects']} unseen subjects    •    "
             f"{results['n_beats']:,} beats    •    {results['draws']:,} paired subject resamples",
             fontsize=11, color=faint)
    ax.axvline(0, color=faint, linewidth=1.2)
    ax.set_ylim(-.6, 7.3)
    ax.set_yticks([])
    ax.grid(axis="x", color="#dde6ed", linewidth=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", colors=faint, length=0)
    ax.set_xlabel("Difference (percentage points)", color=ink, labelpad=8)
    trans = ax.get_yaxis_transform()
    for i, (name, label) in enumerate(labels.items()):
        v = results["differences"][name]["metrics"]["macro_f1_nsvf"]
        if abs(v["level"] - (1 - .05/6)) > 1e-10:
            raise ValueError("Unexpected interval level")
        x, low, high = (100 * v[k] for k in ("estimate", "ci_low", "ci_high"))
        y = 5.9 - i - (1 if i >= 3 else 0)
        color = "#006c70" if i < 3 else "#3956a0"
        if i % 3 == 0:
            heading = ("Sigmoid + tuned weights minus raw" if i == 0
                       else "Raw model minus raw HistGB 25")
            ax.text(-.60, y+.88, heading, transform=trans, va="center",
                    fontsize=11, weight="bold", color=color)
        ax.text(-.57, y, label, transform=trans, va="center", color=ink, fontsize=11)
        ax.plot([low, high], [y, y], color=color, lw=2.2, marker="|", ms=10)
        ax.scatter(x, y, s=80, color=color, edgecolor="white", zorder=4)
        ax.text(1.04, y, f"{x:+.2f}   [{low:+.2f}, {high:+.2f}]", transform=trans,
                va="center", fontsize=10, color=ink, family="monospace")
    fig.text(.035, .045, "Dots show pooled differences. Lines show 99.17% Bonferroni-adjusted "
             "percentile intervals conditional on fixed predictions.", color=faint, fontsize=10)
    with out.open("xb") as f:
        fig.savefig(f, format="png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--summary", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    plot(json.loads(args.summary.read_text(encoding="utf-8")), args.out)
