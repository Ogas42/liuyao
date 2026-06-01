from __future__ import annotations

import argparse
import json
from pathlib import Path

from predict_liuyao_numpy import build_report as build_numpy_report
from predict_liuyao_numpy import load_ensemble as load_numpy_ensemble
from predict_liuyao_numpy import DEFAULT_THRESHOLD_PATH, load_records, load_threshold_overrides, resolve_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble prediction for Zhouyi term semantics and moving-line dynamics.")
    parser.add_argument(
        "--checkpoint-glob",
        action="append",
        default=["runs/term_probe_final_dyn_sweep_e260/graph_no_fft_s*/best_term_probe.pt"],
        help="Glob pattern for checkpoints. Can be repeated.",
    )
    parser.add_argument("--hexagrams", type=Path, default=Path("processed/hexagrams_by_order.json"))
    parser.add_argument("--hexagram-key")
    parser.add_argument("--hexagram-name")
    parser.add_argument("--hexagram-order", type=int)
    parser.add_argument("--moving-position", type=int)
    parser.add_argument("--top-n", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto")
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLD_PATH)
    args = parser.parse_args()

    if args.moving_position is not None and not 1 <= args.moving_position <= 6:
        raise ValueError("--moving-position must be in 1..6")
    by_key, key_by_name, key_by_order = load_records(args.hexagrams)
    key = resolve_key(args, key_by_name, key_by_order)
    threshold_overrides = load_threshold_overrides(args.thresholds)

    if args.backend in ("auto", "numpy"):
        ensemble, union_terms = load_numpy_ensemble(args.checkpoint_glob)
        report = build_numpy_report(by_key, ensemble, union_terms, key, args.moving_position, args.top_n, threshold_overrides)
    else:
        from predict_liuyao_torch import build_report, load_ensemble
        from train_term_probe import resolve_device

        device = resolve_device(args.device)
        ensemble, union_terms = load_ensemble(args.checkpoint_glob, device)
        report = build_report(by_key, ensemble, union_terms, key, args.moving_position, device, args.top_n, threshold_overrides)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
