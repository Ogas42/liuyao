from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


KEYS = [
    "bce_minus_mean",
    "bce_minus_position",
    "micro_f1_minus_mean",
    "micro_f1_minus_position",
    "macro_f1_minus_mean",
    "macro_f1_minus_position",
    "calibrated_bce_minus_mean",
    "calibrated_bce_minus_position",
    "calibrated_micro_f1_minus_mean",
    "calibrated_micro_f1_minus_position",
    "calibrated_macro_f1_minus_mean",
    "calibrated_macro_f1_minus_position",
    "threshold_micro_f1_minus_mean",
    "threshold_micro_f1_minus_position",
    "threshold_macro_f1_minus_mean",
    "threshold_macro_f1_minus_position",
]


def load_run(path: Path) -> dict[str, Any]:
    metrics_path = path / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    config = metrics["config"]
    test = metrics["test"]
    row: dict[str, Any] = {
        "run": path.name,
        "text_types": config.get("text_types", "all"),
        "encoder": config.get("encoder", "graph_fft"),
        "best_epoch": metrics.get("best_epoch"),
        "test_model_bce": test["model"]["bce"],
        "test_model_micro_f1": test["model"]["micro_f1"],
        "test_model_macro_f1": test["model"]["macro_f1"],
        "test_calibrated_bce": test["calibrated_model"]["bce"],
        "test_calibrated_micro_f1": test["calibrated_model"]["micro_f1"],
        "test_calibrated_macro_f1": test["calibrated_model"]["macro_f1"],
        "test_threshold_micro_f1": test["threshold_model"]["micro_f1"],
        "test_threshold_macro_f1": test["threshold_model"]["macro_f1"],
    }
    row.update({key: test["deltas"].get(key) for key in KEYS})
    return row


def write_markdown(rows: list[dict[str, Any]], output: Path) -> None:
    columns = [
        "run",
        "text_types",
        "encoder",
        "best_epoch",
        "test_calibrated_bce",
        "calibrated_bce_minus_mean",
        "calibrated_bce_minus_position",
        "test_threshold_micro_f1",
        "threshold_micro_f1_minus_mean",
        "threshold_micro_f1_minus_position",
        "test_threshold_macro_f1",
        "threshold_macro_f1_minus_mean",
        "threshold_macro_f1_minus_position",
    ]
    lines = [
        "# Term Probe Run Summary",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column)
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize term-probe experiment metrics.")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output-json", type=Path, default=Path("runs/term_probe_summary.json"))
    parser.add_argument("--output-md", type=Path, default=Path("runs/term_probe_summary.md"))
    args = parser.parse_args()

    rows = [load_run(path) for path in args.runs]
    rows.sort(key=lambda row: (row["text_types"], row["encoder"], row["run"]))
    args.output_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(rows, args.output_md)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
