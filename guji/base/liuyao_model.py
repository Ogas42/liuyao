from __future__ import annotations

import argparse
import json
from pathlib import Path

from predict_liuyao_numpy import build_report as build_numpy_report
from predict_liuyao_numpy import load_ensemble as load_numpy_ensemble
from predict_liuyao_numpy import DEFAULT_THRESHOLD_PATH, THRESHOLD_PROFILES, load_records, load_threshold_overrides, resolve_key


MODE_CHECKPOINTS = {
    "main": "runs/term_probe_final_dyn_sweep_e260/graph_no_fft_s*/best_term_probe.pt",
    "dynamics": "runs/term_probe_final_dyn_sweep_e260/graph_no_fft_s*/best_term_probe.pt",
    "cv": "runs/term_probe_grid_all_e200/graph_no_fft_s*/best_term_probe.pt",
    "cv_dynamics": "runs/term_probe_grid_dyn_e200/graph_no_fft_s*/best_term_probe.pt",
    "cv_best": "runs/term_probe_grid_dyn_sweep_e260/graph_no_fft_s*/best_term_probe.pt",
    "legacy_main": "runs/term_probe_final_all_e240/graph_no_fft_s*/best_term_probe.pt",
    "legacy_dynamics": "runs/term_probe_final_dyn_e240/graph_no_fft_s*/best_term_probe.pt",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Liuyao/Zhouyi model interface.")
    parser.add_argument("--mode", choices=sorted(MODE_CHECKPOINTS), default="main")
    parser.add_argument("--checkpoint-glob", action="append", help="Override checkpoint glob. Can be repeated.")
    parser.add_argument("--hexagrams", type=Path, default=Path("processed/hexagrams_by_order.json"))
    parser.add_argument("--hexagram-key")
    parser.add_argument("--hexagram-name")
    parser.add_argument("--hexagram-order", type=int)
    parser.add_argument("--moving-position", type=int)
    parser.add_argument("--top-n", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto")
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLD_PATH)
    parser.add_argument("--threshold-profile", choices=THRESHOLD_PROFILES, default="f1")
    args = parser.parse_args()

    if args.moving_position is not None and not 1 <= args.moving_position <= 6:
        raise ValueError("--moving-position must be in 1..6")
    by_key, key_by_name, key_by_order = load_records(args.hexagrams)
    key = resolve_key(args, key_by_name, key_by_order)
    patterns = args.checkpoint_glob or [MODE_CHECKPOINTS[args.mode]]
    threshold_overrides = load_threshold_overrides(args.thresholds, args.threshold_profile)
    if args.backend in ("auto", "numpy"):
        ensemble, union_terms = load_numpy_ensemble(patterns)
        report = build_numpy_report(
            by_key,
            ensemble,
            union_terms,
            key,
            args.moving_position,
            args.top_n,
            threshold_overrides,
            args.threshold_profile,
        )
    else:
        from predict_liuyao_torch import build_report, load_ensemble
        from train_term_probe import resolve_device

        device = resolve_device(args.device)
        ensemble, union_terms = load_ensemble(patterns, device)
        report = build_report(
            by_key,
            ensemble,
            union_terms,
            key,
            args.moving_position,
            device,
            args.top_n,
            threshold_overrides,
            args.threshold_profile,
        )
    report["model_mode"] = args.mode
    report["checkpoint_globs"] = patterns
    report["evidence_note"] = (
        "main/dynamics modes are full-corpus deployment ensembles selected by held-out cv_best evidence; "
        "use cv/cv_dynamics/cv_best for held-out evidence inspection."
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
