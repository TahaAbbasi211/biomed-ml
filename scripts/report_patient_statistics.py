"""Join the fixed-prediction study and refit summaries, and draw effect intervals."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from biomed.evaluation.patient_refits import composition_sensitivity, summarize_refits

ROOT = Path(__file__).resolve().parents[1]
PANELS = [
    ("eeg", "sensitivity", "A   Seizure sensitivity", "percentage points", 100),
    ("eeg", "false_per_h", "B   False alarms per hour", "alarms/h", 1),
    ("ecg", "macro_nsvf", "C   Four-class macro-F1", "F1 units", 1),
    ("ecg", "V_recall", "D   Ventricular recall", "percentage points", 100),
]
LABELS = {
    "tree_adaptive_minus_tree_fixed": "Adaptive tree vs fixed tree",
    "tree_adaptive_minus_logistic_adaptive": "Adaptive tree vs adaptive logistic",
    "lower_minus_original": "Lower gate vs original gate",
    "v_cost_minus_lower": "V weighting vs lower gate alone",
}


def plot(report, path):
    fig = Figure(figsize=(11, 9.5), facecolor="white")
    fig.subplots_adjust(left=.30, right=.965, top=.86, bottom=.105, hspace=1.04)
    fig.text(.035, .958, "How decisions changed on held-out patients", fontsize=20,
             weight="bold", color="#122D42")
    fig.text(.035, .922, "Candidate minus comparator   /   Nominal 95% paired patient bootstrap intervals",
             fontsize=12, color="#425467")
    colors = ("#006C70", "#A74B0C")
    markers = ("o", "D")
    fig.legend([Line2D([0], [0], color=c, marker=m) for c, m in zip(colors, markers)],
               ["Equal patient weight", "Pooled counts"], loc="upper right",
               bbox_to_anchor=(.973, .922), ncol=2, frameon=False, fontsize=11)
    for ax, (mod, metric, title, unit, scale) in zip(fig.subplots(4), PANELS):
        rows = report[mod]["contrasts"]
        ax.axvline(0, color="#526474", lw=1, linestyle="--")
        ax.set_title(title + "  ·  " + unit, loc="left", fontsize=12, weight="bold", color="#122D42")
        ax.set_ylim(-.45, 1.45)
        for i, record in enumerate(rows.values()):
            for j, kind in enumerate(("patient", "pooled")):
                effect = record[metric][kind]["change"]
                y = 1 - i + (.14 if not j else -.14)
                lo, hi = effect["interval"]
                ax.hlines(y, lo*scale, hi*scale, color=colors[j], lw=2)
                ax.scatter(effect["estimate"]*scale, y, color=colors[j], s=40,
                           marker=markers[j], zorder=3)
        ax.set_yticks([1, 0], [LABELS[k] for k in rows], fontsize=11)
        ax.tick_params(length=0, pad=7, colors="#243B50")
        ax.grid(axis="x", color="#DAE2E9", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.035, .033,
             "Lower is better for false alarms. Intervals condition on fitted predictions and are unadjusted.\n"
             "V weighting can only increase or preserve recall on identical probabilities.",
             fontsize=10, color="#425467")
    fig.savefig(path, dpi=170)


def check_simulation(sim):
    """Require the planned sizes and verify reported rates against counts."""
    if (sim["seed"], sim["repetitions"], sim["draws"]) != (6042, 2000, 1999):
        raise ValueError("Unexpected simulation design")
    for n in ("10", "17", "22"):
        for scenario in ("normal", "sparse", "skewed", "dependent"):
            for name in ("reject", "cover_95", "cover_99375", "all_tied"):
                check_rate(sim["scenarios"][n][scenario][name])
    for name in ("unadjusted", "holm"):
        check_rate(sim["family"][name])


def check_rate(row):
    p = row["count"] / 2000
    if (type(row["count"]) is not int or not 0 <= p <= 1 or row["rate"] != p
            or not math.isclose(row["mc_se"], math.sqrt(p * (1 - p) / 2000))):
        raise ValueError("Inconsistent simulation summary")


def check_refits(key, history, paired, entry):
    """Match the refit population and defined outcomes to the paired study."""
    eeg = key == "eeg"
    if sorted(history) != paired["subjects"]:
        raise ValueError("Refit cohort mismatch")
    rebuilt = summarize_refits(history, eeg=eeg)
    if any(entry[k] != value for k, value in rebuilt.items()):
        raise ValueError("Refit summaries disagree with local histories")
    for subject, rows in history.items():
        if eeg:
            support = paired["counts"]["tree_fixed"][subject][0]
            value = rows[0]["fixed"]["sensitivity"]
        else:
            support = sum(paired["counts"]["lower"][subject][2])
            value = rows[0]["lower"]["v_recall"]
        if (value is None) != (support == 0):
            raise ValueError("Refit support disagrees with references")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("paired", "eeg", "ecg", "simulation", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    if (ROOT / "outputs/part6").resolve() not in args.output.resolve().parents:
        parser.error("Use a new local directory under outputs/part6")
    plan = (ROOT / "docs/STATISTICAL_PROTOCOL.md").read_bytes()
    digest = hashlib.sha256(plan.replace(b"\r\n", b"\n")).hexdigest()
    result = json.loads((args.paired / "summary.json").read_bytes())
    if (result["protocol_sha256"] != digest or result["tested_endpoints"] != 7
            or result["reserved_holm_input"] != 1 or result["family_size"] != 8):
        raise ValueError("Wrong paired study")
    local = json.loads((args.paired / "patients.json").read_bytes())
    snapshot = json.loads((ROOT / "docs/generalization_summary.json").read_bytes())["eeg"]["snapshot_sha256"]
    amendment = (ROOT / "docs/STATISTICAL_REVIEW_PROTOCOL.md").read_bytes()
    result["review_protocol_sha256"] = hashlib.sha256(amendment.replace(b"\r\n", b"\n")).hexdigest()
    if result["review_protocol_sha256"] != "77318c4825af9935ebeeb0e33d3ef978507f5bed677e7516e19f8119e85b6067":
        raise ValueError("Review protocol changed")
    result["simulation"] = json.loads(args.simulation.read_bytes())
    check_simulation(result["simulation"])
    result["refits"] = {}
    result["composition_sensitivity"] = {}
    for key in ("eeg", "ecg"):
        entry = json.loads((getattr(args, key) / "summary.json").read_bytes())
        if (entry["modality"] != key or entry["protocol_sha256"] != digest
                or entry["patients"] != result[key]["subjects"]
                or (key == "eeg" and entry["snapshot_sha256"] != snapshot)):
            raise ValueError("Incompatible refit study")
        history = json.loads((getattr(args, key) / "patients.json").read_bytes())
        check_refits(key, history, local[key], entry)
        result["refits"][key] = entry
        result["composition_sensitivity"][key] = composition_sensitivity(history, eeg=key == "eeg")
    args.output.mkdir(parents=True)
    with (args.output / "summary.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    plot(result, args.output / "effects.png")


if __name__ == "__main__":
    main()
