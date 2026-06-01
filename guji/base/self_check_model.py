from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


REQUIRED_FILES = [
    "processed/samples.jsonl",
    "processed/hexagrams_by_order.json",
    "processed/dynamic_edges.jsonl",
    "processed_plus/transition_rules_strict.jsonl",
    "runs/term_probe_grid_all_e200/summary_by_encoder.json",
    "runs/term_probe_grid_dyn_e200/summary_by_encoder.json",
    "runs/term_probe_grid_dyn_sweep_e260/summary_by_encoder.json",
    "runs/term_probe_final_all_e240/summary_by_encoder.json",
    "runs/term_probe_final_dyn_e240/summary_by_encoder.json",
    "runs/term_probe_final_dyn_sweep_e260/summary_by_encoder.json",
    "runs/ensemble_thresholds/cv_best_oof_thresholds.json",
]

CHECKPOINT_GLOBS = {
    "cv_main": "runs/term_probe_grid_all_e200/graph_no_fft_s*/best_term_probe.pt",
    "cv_dynamics": "runs/term_probe_grid_dyn_e200/graph_no_fft_s*/best_term_probe.pt",
    "final_main": "runs/term_probe_final_all_e240/graph_no_fft_s*/best_term_probe.pt",
    "final_dynamics": "runs/term_probe_final_dyn_e240/graph_no_fft_s*/best_term_probe.pt",
    "final_best": "runs/term_probe_final_dyn_sweep_e260/graph_no_fft_s*/best_term_probe.pt",
}

THRESHOLD_PROFILES = ["f1", "balanced", "precision"]


def count_jsonl(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def command_ok(command: list[str]) -> tuple[bool, str]:
    completed = subprocess.run(command, text=True, capture_output=True)
    text = (completed.stdout + "\n" + completed.stderr).strip()
    return completed.returncode == 0, text[-2000:]


def smoke_command(mode: str, device: str, backend: str) -> list[str]:
    return [
        sys.executable,
        "liuyao_model.py",
        "--mode",
        mode,
        "--hexagram-order",
        "1",
        "--moving-position",
        "1",
        "--top-n",
        "3",
        "--device",
        device,
        "--backend",
        backend,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-check local Liuyao model artifacts and smoke-test inference.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto")
    parser.add_argument("--output", type=Path, default=Path("runs/model_self_check.json"))
    args = parser.parse_args()

    files = {path: Path(path).exists() for path in REQUIRED_FILES}
    checkpoints = {name: sorted(glob.glob(pattern)) for name, pattern in CHECKPOINT_GLOBS.items()}
    summaries = {
        "cv_main": load_json(Path("runs/term_probe_grid_all_e200/summary_by_encoder.json")),
        "cv_dynamics": load_json(Path("runs/term_probe_grid_dyn_e200/summary_by_encoder.json")),
        "cv_best": load_json(Path("runs/term_probe_grid_dyn_sweep_e260/summary_by_encoder.json")),
        "final_main": load_json(Path("runs/term_probe_final_all_e240/summary_by_encoder.json")),
        "final_dynamics": load_json(Path("runs/term_probe_final_dyn_e240/summary_by_encoder.json")),
        "final_best": load_json(Path("runs/term_probe_final_dyn_sweep_e260/summary_by_encoder.json")),
    }

    smoke_main_ok, smoke_main_text = command_ok(smoke_command("main", args.device, args.backend))
    smoke_dyn_ok, smoke_dyn_text = command_ok(smoke_command("dynamics", args.device, args.backend))

    strict_count = count_jsonl(Path("processed_plus/transition_rules_strict.jsonl")) if files["processed_plus/transition_rules_strict.jsonl"] else 0
    edge_count = count_jsonl(Path("processed/dynamic_edges.jsonl")) if files["processed/dynamic_edges.jsonl"] else 0
    threshold_summary = (
        load_json(Path("runs/ensemble_thresholds/cv_best_oof_thresholds.json"))
        if files["runs/ensemble_thresholds/cv_best_oof_thresholds.json"]
        else {}
    )

    checks = {
        "required_files_present": all(files.values()),
        "checkpoint_counts_ok": all(len(paths) == 10 for paths in checkpoints.values()),
        "strict_rule_count": strict_count,
        "dynamic_edge_count": edge_count,
        "strict_rule_count_ok": strict_count >= 800,
        "dynamic_edge_count_ok": edge_count == 384,
        "oof_threshold_count": len(threshold_summary.get("thresholds_by_id", {})),
        "oof_threshold_profile_count": len(threshold_summary.get("profiles", {})),
        "oof_thresholds_ok": len(threshold_summary.get("thresholds_by_id", {})) >= 15,
        "oof_threshold_profiles_ok": all(
            len(threshold_summary.get("profiles", {}).get(profile, {}).get("thresholds_by_id", {})) >= 15
            for profile in THRESHOLD_PROFILES
        ),
        "smoke_main_ok": smoke_main_ok,
        "smoke_dynamics_ok": smoke_dyn_ok,
    }
    checks["all_ok"] = all(
        [
            checks["required_files_present"],
            checks["checkpoint_counts_ok"],
            checks["strict_rule_count_ok"],
            checks["dynamic_edge_count_ok"],
            checks["oof_thresholds_ok"],
            checks["oof_threshold_profiles_ok"],
            checks["smoke_main_ok"],
            checks["smoke_dynamics_ok"],
        ]
    )
    result = {
        "checks": checks,
        "files": files,
        "checkpoint_counts": {name: len(paths) for name, paths in checkpoints.items()},
        "summaries": summaries,
        "threshold_summary": threshold_summary.get("metrics", {}),
        "threshold_profiles": {
            profile: threshold_summary.get("profiles", {}).get(profile, {}).get("metrics", {})
            for profile in THRESHOLD_PROFILES
        },
        "smoke_tail": {
            "main": smoke_main_text,
            "dynamics": smoke_dyn_text,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["checks"], ensure_ascii=False, indent=2))
    if not checks["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
