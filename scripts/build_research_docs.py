"""Build the Part 10 tables and figures from tracked aggregate reports only.

Run with --check to verify text, input digests and committed figure bytes
without importing plotting libraries, running models or writing files.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
INDEX = DOCS / "results_index.json"
PAGES = {
    "README.md": ["transport"],
    "docs/RESULTS.md": ["events", "external_ecg", "incart", "calibration", "strict"],
    "docs/model_card_heart.md": ["heart"],
    "docs/model_card_eeg.md": ["bonn"],
    "docs/model_card_chbmit.md": ["sampled"],
    "docs/model_card_ecg.md": ["splits"],
}
# Pin the complete source inventory independently of the generated index.
# SHA-256 over sorted JSON {filename: SHA-256 of UTF-8 bytes with LF endings}.
SNAPSHOT = "1a86c884ea6fa25c82c89fd559160857a0d36c65"
SOURCE_DIGEST = "8c435ac234ff16ff41304123bf0e3ce1fef2397478a498af682ff1cab00a3ff1"
BLOCK = re.compile(r"(<!-- results:([a-z_]+) -->\n).*?(\n<!-- /results -->)", re.S)
PLOTS = ("eeg_event_burden.png", "incart_recall.png")
STRICT = "protocols.strict_patient_disjoint"
EXTERNAL = "external_validation"
TEAL, AMBER, NAVY, GREY = "#00766F", "#B84415", "#132D48", "#425D73"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def provenance(report):
    """Keep only public study identifiers, never local environment metadata."""
    fields = ("run_id", "experiment", "started_utc", "frozen_utc", "seed",
              "base_commit", "parent_commit", "git_commit", "git_head", "commit",
              "dirty", "working_tree_dirty", "lock_sha256", "protocol_sha256")
    keys = {k: report[k] for k in fields if k in report}
    for group in ("lock", "ecg", "eeg"):
        if isinstance(report.get(group), dict):
            part = {k: report[group][k] for k in fields if k in report[group]}
            if part:
                keys[group] = part
    return keys


class Evidence:
    """Track every report and JSON subtree used by each presentation block."""

    def __init__(self):
        self.reports = {}
        self.sources = {}

    def read(self, section, name, key):
        if name not in self.reports:
            path = DOCS / f"{name}_summary.json"
            text = path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
            self.reports[name] = json.loads(text)
            self.sources[name] = {
                "file": path.name, "sha256_lf": digest(text.encode()), "sections": {},
                "provenance": provenance(self.reports[name]),
            }
        self.sources[name]["sections"].setdefault(section, []).append(key)
        result = self.reports[name]
        for field in key.split("."):
            result = result[field]
        return result

    def verify_snapshot(self):
        files = {r["file"]: r["sha256_lf"] for r in self.sources.values()}
        if digest(json.dumps(files, sort_keys=True).encode()) != SOURCE_DIGEST:
            raise SystemExit(f"Source reports differ from {SNAPSHOT}. Review the evidence before rebuilding.")


def table(head, rows):
    def line(values):
        return "| " + " | ".join(values) + " |"

    return "\n".join([line(head), line(["---"] + ["---:"] * (len(head) - 1)),
                      *(line(r) for r in rows)])


def ci(stat):
    low, high = stat["interval"] if "interval" in stat else (stat["ci_low"], stat["ci_high"])
    return f"{stat['estimate']:.4f} [{low:.4f}, {high:.4f}]"


def mean_sd(stat, key):
    return f"{stat[key]:.4f} ± {stat[key + '_std']:.4f}"


def build(read):
    sections = {}
    events = [
        (label, read("events", file, path + ".pooled"))
        for label, file, path in [
            ("Offline LR · fixed", "chbmit_events", "fixed"),
            ("Offline LR · inner search", "chbmit_events", "nested"),
            ("Causal LR · fixed", "causal_replay", "eeg.fixed"),
            ("Causal LR · inner search", "causal_replay", "eeg.nested"),
            ("Causal tree · fixed", "generalization", "eeg.arms.tree.fixed"),
            ("Causal tree · adaptive", "generalization_review", "eeg.tree.adaptive"),
            ("Siena · adaptive tree", EXTERNAL, "eeg.results"),
        ]
    ]
    sections["events"] = table(
        ["Policy", "Hours", "Hits / events", "False", "False/h", "Warning time", "Median delay"],
        [[name, f"{s['hours']:.2f}", f"{s['detected']}/{s['events']}", str(s["false"]),
          f"{s['false_per_h']:.3f}", f"{s['time_in_warning']:.2%}",
          "Undefined" if s["median_latency_s"] is None else f"{s['median_latency_s']:g} s"]
         for name, s in events],
    )
    incart = [
        (k, read("incart", EXTERNAL, "ecg.results.per_class." + k),
         read("incart", EXTERNAL, f"ecg.results.metrics.{k}_recall"))
        for k in "NSVF"
    ]
    sections["incart"] = table(
        ["Class", "Beats", "People", "Precision", "F1", "Pooled recall [95%]", "Patient recall [95%]"],
        [[k, f"{s['support']:,}", str(r["eligible"]), f"{s['precision']:.4f}", f"{s['f1']:.4f}",
          ci(r["pooled"]), ci(r["patient"])] for k, s, r in incart],
    )
    development = read("transport", "generalization_review", "eeg.tree.adaptive.pooled")
    siena = read("transport", EXTERNAL, "eeg.results.pooled")
    source = read("transport", "generalization_review", "ecg.argmax.pipeline.macro_nsvf")
    target_key = "ecg.results.metrics.macro_nsvf"
    target = read("transport", EXTERNAL, target_key)
    sections["transport"] = table(
        ["Endpoint", "Development", "External pilot"],
        [["EEG · detected seizures",
          f"CHB-MIT · **{development['detected']}/{development['events']}**",
          f"Siena · **{siena['detected']}/{siena['events']}**"],
         ["EEG · false alarms/h", f"{development['false_per_h']:.3f}",
          f"{siena['false_per_h']:.3f}"],
         ["ECG · pooled four-class macro-F1", f"MIT-BIH DS1 · **{source:.4f}**",
          f"INCART · **{target['pooled']['estimate']:.4f}**"]],
    )
    target = read("external_ecg", EXTERNAL, target_key)
    sections["external_ecg"] = (
        f"INCART four-class macro-F1 was **{ci(target['pooled'])}** pooled and "
        f"**{ci(target['patient'])}** with equal patient weights (nominal 95% intervals)."
    )

    heart = []
    for key, label in [("logreg_default", "Logistic"), ("logreg_nested", "Logistic · nested"),
                       ("rf_default", "Forest"), ("rf_nested", "Forest · nested")]:
        model = read("heart", "nested_bootstrap", "heart.models." + key)
        fold = model["cv_summary"]
        heart.append([label, mean_sd(fold, "f1"), mean_sd(fold, "roc_auc"),
                      ci(model["bootstrap_ci"]["metrics"]["roc_auc"])])
    sections["heart"] = table(["Model", "Fold F1", "Fold ROC-AUC", "Pooled ROC-AUC [95%]"], heart)
    bonn = []
    for task, label in [("all_5sets", "F, N, O, Z"), ("interictal_vs_ictal", "F, N"),
                        ("focal_vs_ictal", "F")]:
        base = f"tasks.{task}."
        n = read("bonn", "eeg_interictal", base + "n_recordings")
        scores = [read("bonn", "eeg_interictal", base + f"models.{m}.metrics")
                  for m in ("rf_21", "rf_28", "cnn1d")]
        bonn.append([label, str(n), *(mean_sd(s, "f1") for s in scores)])
    sections["bonn"] = table(["Negatives", "Files", "RF · 21", "RF · 28", "1D CNN"], bonn)
    rf = read("sampled", "chbmit", "patient_wise_cv.rf")
    sections["sampled"] = table(
        ["Endpoint", "Fold mean ± SD", "Pooled [95%]"],
        [[name, mean_sd(rf["cv_summary"], key), ci(rf["bootstrap_ci"]["metrics"][key])]
         for name, key in [("Ictal F1", "f1"), ("ROC-AUC", "roc_auc")]],
    )
    splits = []
    for key, label in [("conventional_de_chazal", "DS2"), ("strict_patient_disjoint", "DS2_STRICT")]:
        audit = read("splits", "ecg_strict", "models.hist_gb.protocols." + key + ".split_audit")
        if not splits:
            splits.append(("DS1", audit["train"]))
        splits.append((label, audit["test"]))
    sections["splits"] = table(
        ["Partition", "People within split", "Beats", "N", "S", "V", "F"],
        [[name, str(s["n_subjects"]), f"{s['n_samples']:,}",
          *(f"{s['class_counts'][k]:,}" for k in "NSVF")] for name, s in splits],
    )
    rules = []
    for k, label in [("raw", "Raw"), ("temperature", "Temperature"), ("sigmoid", "Sigmoid"),
                     ("sigmoid_f1", "Sigmoid + weights (F = 1)"),
                     ("sigmoid_f0_historical", "Sigmoid + weights (F = 0)")]:
        score = read("calibration", "ecg_calibration_nested", f"models.hist_gb.methods.{k}.pooled")
        rules.append([label, *(f"{score[m]:.4f}" for m in
                               ("macro_f1_nsv", "macro_f1_nsvf", "brier", "ece"))])
    sections["calibration"] = table(["DS1 · HistGB 25", "NSV", "NSVF", "Brier", "ECE"], rules)
    strict = []
    for key, label in [("hist_gb", "HistGB 25"), ("hist_gb_75", "HistGB 75"),
                       ("logreg", "Logistic"), ("rf", "Forest")]:
        score = read("strict", "ecg_holdout", f"{STRICT}.metrics.{key}/raw")
        strict.append([label, *(f"{score[m]:.4f}" for m in
                                ("accuracy", "macro_f1_nsv", "macro_f1_nsvf")),
                       *(f"{score['per_class'][k]['f1']:.4f}" for k in "SF")])
    sections["strict"] = table(["DS2_STRICT · raw", "Accuracy", "NSV", "NSVF", "S F1", "F F1"], strict)
    return sections, events, incart

def canvas(title, subtitle, note):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 5), facecolor="white", dpi=170)
    fig.text(.035, .90, title, size=18, weight="bold", color=NAVY)
    fig.text(.035, .836, subtitle, size=11.5, color=GREY)
    fig.text(.035, .048, note, size=10, color=GREY)
    return fig


def grid(ax, n, ticks):
    ax.set_ylim(n - .5, -.5)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.tick_params(length=0, pad=6, labelsize=10, colors=GREY)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#DAE3EA", linewidth=.8)
    ax.set_axisbelow(True)


def render(events, incart):
    fig = canvas("EEG   /   Seizures detected and false alarm burden",
                 f"CHB-MIT development ({events[0][1]['hours']:.2f} h) and Siena external pilot "
                 f"({events[-1][1]['hours']:.2f} h). Rates pool scored time.",
                 "LR = logistic regression. The Siena sample contains only seizure-bearing files. "
                 "Hours exclude gaps and partial frames.")
    for x, label in [(.035, "Model and alert rule"), (.335, "Detected / annotated"),
                     (.68, "False alarms per hour")]:
        fig.text(x, .735, label, size=11, weight="bold", color=NAVY)
    for j, left in enumerate([.335, .68]):
        ax = fig.add_axes([left, .18, .275, .52])
        grid(ax, len(events), [0, 5, 10, 15, 20] if j else [0, .5, 1])
        if not j:
            ax.set_xticklabels(["0%", "50%", "100%"])
        ax.set_xlim(-.02, 23 if j else 1.22)
        ax.axhspan(5.5, 6.5, color="#FFF2E9", zorder=-1)
        for i, (name, s) in enumerate(events):
            value = s["false_per_h"] if j else s["sensitivity"]
            label = f"{value:.2f}" if j else f"{s['detected']} / {s['events']}"
            color = AMBER if j else TEAL
            ax.hlines(i, 0, value, color=color, linewidth=4)
            ax.plot(value, i, "o", ms=7, color=color, clip_on=False)
            ax.annotate(label, (value, i), (9, 0), textcoords="offset points", va="center",
                        color=NAVY, fontsize=11, weight="bold")
            if not j:
                ax.text(-1.09, i, name, transform=ax.get_yaxis_transform(), va="center",
                        color=NAVY, size=11, weight="bold" if i == 6 else "normal")
    fig.savefig(DOCS / PLOTS[0])

    fig = canvas("INCART   /   Recall by beat class and patient",
                 "Recall includes missed beats. The patient mean gives equal weight to each person with the class.",
                 "Lines show nominal 95% patient bootstrap intervals from fixed predictions. "
                 "Counts refer to in-scope reference beats.")
    ax = fig.add_axes([.38, .18, .48, .55])
    grid(ax, len(incart), [0, .25, .5, .75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(-.01, 1.01)
    for i, ((key, stats, recalls), name) in enumerate(zip(
            incart, ("Normal group", "Supraventricular", "Ventricular", "Fusion"), strict=True)):
        ax.text(-.72, i - .09, f"{key}    {name}", transform=ax.get_yaxis_transform(),
                color=NAVY, size=12, weight="bold")
        ax.text(-.72, i + .22, f"{stats['support']:,} beats  /  {recalls['eligible']} people",
                transform=ax.get_yaxis_transform(), color=GREY, size=10.5)
        for field, offset, color, marker, label in [
                ("pooled", -.16, TEAL, "o", "Pooled beats"),
                ("patient", .16, AMBER, "D", "Patient mean")]:
            stat = recalls[field]
            y = i + offset
            ax.hlines(y, *stat["interval"], color=color, linewidth=2)
            ax.plot(stat["estimate"], y, marker, color=color, ms=8, mec="white",
                    label=label if i == 0 else None)
            ax.text(1.055, y, f"{stat['estimate']:.1%}", va="center", color=color,
                    size=11, weight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(.50, .975), ncol=2, frameon=False,
              fontsize=11, labelcolor=NAVY)
    fig.savefig(DOCS / PLOTS[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    evidence = Evidence()
    sections, events, incart = build(evidence.read)
    evidence.verify_snapshot()

    def fill(match):
        name = match[2]
        return match[1] + "\n" + sections[name] + "\n" + match[3]

    changes = {}
    for page, expected in PAGES.items():
        path = ROOT / page
        original = path.read_text(encoding="utf-8")
        if ([m[2] for m in BLOCK.finditer(original)] != expected
                or original.count("<!-- results:") != len(expected)
                or original.count("<!-- /results -->") != len(expected)):
            raise SystemExit(f"Unexpected result blocks in {page}. Expected {expected}")
        updated = BLOCK.sub(fill, original)
        if updated != original:
            changes[path] = updated
    if not args.check:
        render(events, incart)
    index = {
        "scope": "Part 10 generated blocks. Paths relative to docs. Keys separated by dots.",
        "identity": "SHA-256 of UTF-8 reports with LF endings. A report digest is not a training run ID.",
        "snapshot_commit": SNAPSHOT,
        "source_digest": SOURCE_DIGEST,
        "builder_sha256_lf": digest(Path(__file__).read_text(encoding="utf-8").encode()),
        "reports": evidence.sources,
        "figures": {name: {"section": block, "sha256": digest((DOCS / name).read_bytes())}
                    for name, block in zip(PLOTS, ("events", "incart"), strict=True)},
    }
    text = json.dumps(index, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if not INDEX.exists() or INDEX.read_text(encoding="utf-8") != text:
        changes[INDEX] = text
    if args.check and changes:
        raise SystemExit("Stale results in " + ", ".join(p.name for p in changes))
    for path, content in changes.items():
        path.write_text(content, encoding="utf-8", newline="\n")
    print(f"Verified {len(evidence.sources)} reports, {len(sections)} blocks, {len(PLOTS)} figures.")


if __name__ == "__main__":
    main()
