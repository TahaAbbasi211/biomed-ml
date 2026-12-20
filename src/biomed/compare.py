"""Compare saved experiment summaries across outputs/*/summary.json."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .runs import verify_run

META_KEYS = (
    "experiment",
    "dataset",
    "task",
    "evaluation",
    "model",
    "preprocess",
    "n_samples",
    "n_features",
    "repeats",
    "model_params",
    "decision_weights",
)
DEFAULT_BINARY_METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
DEFAULT_MULTICLASS_METRICS = [
    "accuracy", "macro_precision", "macro_recall", "macro_f1"
]
DEFAULT_MIXED_METRICS = ["accuracy", "f1", "roc_auc", "macro_f1"]


def load_summaries(output_dir="outputs"):
    """Load valid pipeline experiment summaries under output_dir."""
    root = Path(output_dir)
    if not root.exists():
        return []

    records = []
    folders = {p.parent for p in root.glob("*/summary.json")}
    folders.update(p.parent for p in root.glob("*/manifest.json")
                   if (p.parent / "config.json").is_file())
    for folder in sorted(folders):
        path = folder / "summary.json"
        if path.parent.name.startswith(".pending-"):
            continue
        has_manifest = (path.parent / "manifest.json").exists()
        if has_manifest:
            verify_run(path.parent)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            not isinstance(payload, dict)
            or "experiment" not in payload
            or not isinstance(payload.get("summary"), dict)
        ):
            continue

        if "run_schema" in payload and not has_manifest:
            raise ValueError(f"Missing manifest for {path.parent.name}")
        row = {k: payload.get(k) for k in META_KEYS}
        row.update(payload["summary"])
        records.append(row)
    return records


def _default_metrics(rows, task):
    if task == "binary":
        return list(DEFAULT_BINARY_METRICS)
    if task == "multiclass":
        return list(DEFAULT_MULTICLASS_METRICS)
    return [m for m in DEFAULT_MIXED_METRICS if any(m in r for r in rows)]


def _is_missing(val):
    return val is None or bool(pd.isna(val))


def build_comparison_table(records, task=None, metrics=None, sort_by=None,
                           format_std=True):
    """Build a comparison DataFrame from loaded summary records."""
    rows = [r for r in records if task is None or r.get("task") == task]
    if not rows:
        return pd.DataFrame()

    metric_cols = (
        list(metrics) if metrics is not None else _default_metrics(rows, task)
    )

    def _sort_key(row):
        if sort_by:
            val = row.get(sort_by)
            missing = _is_missing(val)
            num = 0.0 if missing else -float(val)
            return (1 if missing else 0, num, str(row.get("experiment", "")))
        return (str(row.get("task", "")), str(row.get("experiment", "")))

    rows = sorted(rows, key=_sort_key)

    base_cols = ["experiment"]
    if any(r.get("dataset") is not None for r in rows):
        base_cols.append("dataset")
    base_cols += ["task", "evaluation", "model", "n_samples", "n_features"]

    out_rows = []
    std_present = {
        m: any(not _is_missing(r.get(f"{m}_std")) for r in rows)
        for m in metric_cols
    }
    for row in rows:
        item = {col: row.get(col) for col in base_cols}
        for m in metric_cols:
            val = row.get(m)
            std = row.get(f"{m}_std")
            if format_std:
                if _is_missing(val):
                    item[m] = "-"
                elif not _is_missing(std):
                    item[m] = f"{float(val):.4f} ± {float(std):.4f}"
                else:
                    item[m] = f"{float(val):.4f}"
            else:
                item[m] = np.nan if _is_missing(val) else float(val)
                if std_present[m]:
                    item[f"{m}_std"] = (
                        np.nan if _is_missing(std) else float(std)
                    )
        out_rows.append(item)

    df = pd.DataFrame(out_rows)
    for count_col in ("n_samples", "n_features"):
        if count_col in df.columns:
            df[count_col] = pd.array(df[count_col], dtype="Int64")
    return df


def format_markdown(df):
    """Render a comparison DataFrame as a GitHub-Flavored Markdown table."""
    if df.empty:
        return "No experiment summaries found."

    headers = [str(c) for c in df.columns]
    str_rows = []
    for _, row in df.iterrows():
        str_rows.append([
            "-" if _is_missing(val) else str(val).replace("|", "\\|")
            for val in row
        ])

    widths = [
        max([len(h)] + [len(r[i]) for r in str_rows])
        for i, h in enumerate(headers)
    ]

    def _fmt_line(cells):
        return "| " + " | ".join(
            c.ljust(w) for c, w in zip(cells, widths)
        ) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = [_fmt_line(headers), sep] + [_fmt_line(r) for r in str_rows]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m biomed.compare",
        description="Compare saved experiment summaries under outputs/.",
    )
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--task", choices=["binary", "multiclass"], default=None
    )
    parser.add_argument(
        "--metrics", default=None,
        help="Comma-separated list of metric names to display.",
    )
    parser.add_argument("--sort-by", default=None)
    parser.add_argument(
        "--format", choices=["markdown", "csv"], default="markdown"
    )
    parser.add_argument("--save", default=None)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    metrics = None
    if args.metrics:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]

    records = load_summaries(args.output_dir)
    df = build_comparison_table(
        records,
        task=args.task,
        metrics=metrics,
        sort_by=args.sort_by,
        format_std=(args.format == "markdown"),
    )

    if args.format == "csv":
        rendered = df.to_csv(index=False) if not df.empty else ""
    else:
        rendered = format_markdown(df)

    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            rendered if rendered.endswith("\n") else rendered + "\n",
            encoding="utf-8",
        )

    print(rendered, end="" if rendered.endswith("\n") else "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
