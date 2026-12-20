"""Rebuild the manuscript's tables and EEG plot without patient data.

The source inventory is fixed at d736575. The check mode uses only the
standard library. File hashes identify reports, not the original fits.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAPER = DOCS / "manuscript"
ARTICLE = PAPER / "ARTICLE.md"
PLOT = PAPER / "eeg_scores.png"
INPUTS = (
    "EXTERNAL_PROTOCOL.md", "EXTERNAL_REVIEW_PROTOCOL.md", "generalization_review_summary.json",
    "external_validation_summary.json", "external_review_summary.json", "chbmit_events_summary.json",
    "EXTERNAL_VALIDATION.md", "CHBMIT_INVENTORY.md", "incart_recall.png", "patient_statistics_summary.json",
)
# SHA-256 of sorted JSON {filename: SHA-256}, LF-normalized except for PNG.
LOCK = "f470f0e595af43d8a8124b2261bf614264dda15bf3f6137d79703880145c472a"
BLOCK = re.compile(r"<!-- table:(\w+) -->\n.*?\n<!-- /table -->", re.S)


def load_reports(folder):
    hashes, reports = {}, {}
    for name in INPUTS:
        data = (folder / name).read_bytes()
        if not name.endswith(".png"):
            data = data.replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(data).hexdigest()
        if name.endswith("_summary.json"):
            reports[name.removesuffix("_summary.json")] = json.loads(data)
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != LOCK:
        raise ValueError("Source inventory differs from the manuscript snapshot")
    for result in reports["external_validation"].values():
        if result["protocol_sha256"] != hashes["EXTERNAL_PROTOCOL.md"]:
            raise ValueError("Pilot protocol mismatch")
    if reports["external_review"]["review_plan_sha256"] != hashes["EXTERNAL_REVIEW_PROTOCOL.md"]:
        raise ValueError("Diagnostic plan mismatch")
    return reports


def ecg_scores(matrix):
    """Count all extras as false positives and all misses as false negatives."""
    if (len(matrix) != 5 or any(len(row) != 5 for row in matrix)
            or any(type(x) is not int or x < 0 for row in matrix for x in row)
            or matrix[4][4] != 0):
        raise ValueError("Expected five rows and columns with nonnegative counts and an empty corner")
    f1 = []
    for i in range(4):
        denom = sum(matrix[i]) + sum(row[i] for row in matrix)
        f1.append(2 * matrix[i][i] / denom if denom else 0.0)
    return sum(f1) / 4, matrix[2][2] / sum(matrix[2])


def estimate(point, bounds, valid, draws):
    if valid != draws or draws != 20000 or not all(math.isfinite(x) for x in (point, *bounds)):
        raise ValueError("Primary estimate or bootstrap support changed")
    return f"{point:.4f} [{bounds[0]:.4f}, {bounds[1]:.4f}]"


def tables(reports):
    pilot = reports["external_validation"]
    development = reports["generalization_review"]
    coverage = reports["chbmit_events"]["coverage"]
    eeg, ecg = pilot["eeg"]["results"], pilot["ecg"]["results"]
    chb = development["eeg"]["tree"]["adaptive"]
    ds1 = development["ecg"]["argmax"]
    detector = development["ecg"]["detector"]["lower_gate"]
    seconds = coverage["file_s"] - coverage["unscored_tail_s"]
    if seconds != coverage["windows"] * 4 or seconds != round(chb["pooled"]["hours"] * 3600):
        raise ValueError("Inconsistent EEG exposure")
    cohort = [
        ["Cohort", "People", "Files", "Evaluated observations", "Role"],
        ["CHB-MIT", coverage["subjects"], coverage["records"],
         f"{coverage['windows']:,} frames, {chb['pooled']['events']} events", "Development"],
        ["Siena", eeg["subjects"], eeg["pooled"]["records"],
         f"{round(eeg['pooled']['hours'] * 900):,} frames, {eeg['pooled']['events']} events", "External"],
        ["MIT-BIH DS1", pilot["ecg"]["source"]["subjects"], pilot["ecg"]["source"]["records"],
         f"{detector['references']:,} beat references", "Development"],
        ["INCART", ecg["subjects"], pilot["ecg"]["recordings"],
         f"{ecg['detector']['references']:,} beat references", "External"],
    ]
    primary = [["Endpoint", "Source pool", "Target pool [95%]", "Target mean [95%]"]]
    bootstrap = eeg["patient_bootstrap"]
    for key, name in [("sensitivity", "Event sensitivity"), ("false_per_h", "False alarms/h")]:
        row = [name, f"{chb['pooled'][key]:.4f}"]
        for unit in ("pooled", "patient_mean"):
            interval = bootstrap[unit][key]
            row.append(estimate(eeg[unit][key], interval["percentile_95"],
                                interval["valid"], bootstrap["draws"]))
        primary.append(row)
    if ecg["class_order"] != list("NSVF") or development["ecg"]["class_order"] != list("NSVF"):
        raise ValueError("Unexpected ECG vocabulary")
    source = ecg_scores(ds1["pipeline"]["matrix"])
    target = ecg_scores(ecg["matrix"])
    for i, (key, name) in enumerate([("macro_nsvf", "Four-class F1"), ("V_recall", "V recall")]):
        metric = ecg["metrics"][key]
        if not math.isclose(target[i], metric["pooled"]["estimate"], abs_tol=1e-12):
            raise ValueError("ECG endpoint does not reconcile with counts")
        row = [name, f"{source[i]:.4f}"]
        for unit in ("pooled", "patient"):
            value = metric[unit]
            row.append(estimate(value["estimate"], value["interval"], value["valid"], ecg["draws"]))
        primary.append(row)
    matrix = [["Reference", "N", "S", "V", "F", "Miss", "Total"]]
    for label, counts in zip(["N", "S", "V", "F", "Extra"], ecg["matrix"], strict=True):
        matrix.append([label, *(f"{v:,}" for v in counts), f"{sum(counts):,}"])
    review = reports["external_review"]["eeg"]
    diagnostics = [["Frame rule", "CHB-MIT ≥0.50", "Siena ≥0.50", "Siena median", "Siena max"]]
    for key, label in [("decision", "Decision in event"), ("contained", "Fully inside"),
                       ("expanded", "Expanded by 20 s"), ("nearby", "Nearby background")]:
        left, right = (review[site]["scores"][key] for site in ("chb_oof", "siena"))
        diagnostics.append([label, *(f"{s['above_gate']}/{s['n']:,}" for s in (left, right)),
                            f"{right['median']:.4f}", f"{right['maximum']:.4f}"])
    return {"cohorts": cohort, "primary": primary, "diagnostics": diagnostics, "matrix": matrix}


def synchronize(text, data):
    if ([m[1] for m in BLOCK.finditer(text)] != list(data)
            or text.count("<!-- table:") != len(data) or text.count("<!-- /table -->") != len(data)):
        raise ValueError("Missing or repeated table boundaries")

    def replace(match):
        key = match[1]
        headers, *rows = data[key]
        alignment = ["---"] + ["---:"] * (len(headers) - 1)
        body = "\n".join("| " + " | ".join(map(str, row)) + " |"
                         for row in [headers, alignment, *rows])
        return f"<!-- table:{key} -->\n\n{body}\n\n<!-- /table -->"

    return BLOCK.sub(replace, text)


def draw_eeg(review):
    """Plot observed score quartiles, not confidence intervals."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 3.05), dpi=250, facecolor="white")
    navy = "#142F45"
    fig.text(.028, .887, "EEG scores around annotated seizures", fontsize=15, color=navy, weight="bold")
    fig.text(.028, .795, "Median and middle 50% of scores", fontsize=10, color=navy)
    ax = fig.add_axes([.29, .20, .66, .52])
    ax.set_xlim(-.012, 1.012)
    ax.set_ylim(-.5, 2.5)
    ax.set_yticks([2, 1, 0], ["Decision in event", "Fully inside", "Nearby background"])
    ax.set_xticks([0, .25, .50, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, colors=navy, labelsize=10)
    ax.grid(axis="x", color="#DFE7EC", linewidth=.7)
    ax.axvline(.5, linestyle="--", color=navy, lw=1.1)
    for site, color, marker, offset, title in [
        ("chb_oof", "#006E69", "o", .16, "CHB-MIT"),
        ("siena", "#BA451B", "D", -.16, "Siena"),
    ]:
        for i, field in enumerate(("decision", "contained", "nearby")):
            s = review[site]["scores"][field]
            y = 2 - i + offset
            ax.hlines(y, *s["quartiles"], color=color, linewidth=3.5, zorder=3)
            ax.plot(s["median"], y, marker, ms=7.5, color=color, mec="white", zorder=4,
                    label=title if i == 0 else None)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2, frameon=False,
              fontsize=10, labelcolor=navy, handletextpad=.2)
    fig.text(.028, .035, "Dashed line = raw score gate. A high score alone does not trigger an alarm.",
             fontsize=9, color=navy)
    out = io.BytesIO()
    fig.savefig(out, format="png")
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="Update the four tables and EEG figure")
    mode.add_argument("--csv", type=Path, help="Export the four tables to a new directory")
    mode.add_argument("--check", action="store_true", help="Check without writing (default)")
    args = parser.parse_args()
    reports = load_reports(DOCS)
    data = tables(reports)
    saved = ARTICLE.read_text(encoding="utf-8")
    revised = synchronize(saved, data)
    if args.build:
        png = draw_eeg(reports["external_review"]["eeg"])
        PLOT.write_bytes(png)
        if saved != revised:
            ARTICLE.write_text(revised, encoding="utf-8", newline="\n")
    elif saved != revised:
        raise SystemExit("Stale manuscript tables")
    signature = PLOT.with_suffix(".sha256")
    if args.build:
        signature.write_text(hashlib.sha256(png).hexdigest() + "  " + PLOT.name + "\n",
                             encoding="ascii", newline="\n")
    if (not PLOT.is_file() or not signature.is_file()
            or signature.read_text(encoding="ascii").strip() !=
            hashlib.sha256(PLOT.read_bytes()).hexdigest() + "  " + PLOT.name):
        raise SystemExit("Missing or changed EEG figure")
    if args.csv:
        args.csv.mkdir(parents=True, exist_ok=False)
        for key, rows in data.items():
            with (args.csv / f"{key}.csv").open("x", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows(rows)
    print("Verified manuscript inputs and four tables.")


if __name__ == "__main__":
    main()
