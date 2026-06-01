from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from summarize_term_runs import KEYS, load_run


PRIMARY_FIELDS = [
    "test_calibrated_bce",
    "test_threshold_micro_f1",
    "test_threshold_macro_f1",
    "calibrated_bce_minus_mean",
    "calibrated_bce_minus_position",
    "threshold_micro_f1_minus_mean",
    "threshold_micro_f1_minus_position",
    "threshold_macro_f1_minus_mean",
    "threshold_macro_f1_minus_position",
]


def find_run_dirs(root: Path) -> list[Path]:
    return sorted(path for path in root.iterdir() if (path / "metrics.json").exists())


def enrich(row: dict[str, Any], path: Path) -> dict[str, Any]:
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    config = metrics.get("config", {})
    splits = metrics.get("splits", {})
    row["path"] = str(path)
    row["seed"] = int(config.get("seed", -1))
    row["train_samples"] = splits.get("train_samples")
    row["val_samples"] = splits.get("val_samples")
    row["test_samples"] = splits.get("test_samples")
    return row


def mean_std(values: list[float]) -> dict[str, float]:
    clean = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    if not clean:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": statistics.fmean(clean),
        "std": statistics.pstdev(clean) if len(clean) > 1 else 0.0,
    }


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("encoder", "unknown"))].append(row)
    result: list[dict[str, Any]] = []
    for encoder, items in sorted(groups.items()):
        summary: dict[str, Any] = {
            "encoder": encoder,
            "n_seeds": len(items),
            "seed_list": sorted(int(item.get("seed", -1)) for item in items),
        }
        for field in PRIMARY_FIELDS:
            stats = mean_std([item.get(field) for item in items])
            summary[f"{field}_mean"] = stats["mean"]
            summary[f"{field}_std"] = stats["std"]
        summary["best_seed_by_calibrated_bce"] = min(items, key=lambda item: item.get("test_calibrated_bce", float("inf"))).get("seed")
        summary["best_seed_by_threshold_macro_f1"] = max(
            items, key=lambda item: item.get("test_threshold_macro_f1", float("-inf"))
        ).get("seed")
        result.append(summary)
    return result


def write_md(rows: list[dict[str, Any]], output: Path) -> None:
    columns = [
        "encoder",
        "n_seeds",
        "seed_list",
        "test_calibrated_bce_mean",
        "test_calibrated_bce_std",
        "test_threshold_micro_f1_mean",
        "test_threshold_micro_f1_std",
        "test_threshold_macro_f1_mean",
        "test_threshold_macro_f1_std",
        "threshold_micro_f1_minus_position_mean",
        "threshold_macro_f1_minus_position_mean",
        "best_seed_by_calibrated_bce",
        "best_seed_by_threshold_macro_f1",
    ]
    lines = [
        "# Term Probe Grid Summary",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        values: list[str] = []
        for column in columns:
            value = row.get(column)
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multi-seed term-probe runs by encoder.")
    parser.add_argument("root", type=Path, help="Directory containing per-run subdirectories with metrics.json")
    parser.add_argument("--output-runs-json", type=Path)
    parser.add_argument("--output-groups-json", type=Path)
    parser.add_argument("--output-groups-md", type=Path)
    args = parser.parse_args()

    run_dirs = find_run_dirs(args.root)
    rows = [enrich(load_run(path), path) for path in run_dirs]
    groups = aggregate(rows)
    runs_json = args.output_runs_json or args.root / "summary_runs.json"
    groups_json = args.output_groups_json or args.root / "summary_by_encoder.json"
    groups_md = args.output_groups_md or args.root / "summary_by_encoder.md"
    runs_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    groups_json.write_text(json.dumps(groups, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_md(groups, groups_md)
    print(json.dumps({"runs": len(rows), "groups": groups}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
