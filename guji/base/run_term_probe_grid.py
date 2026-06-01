from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed Zhouyi term-probe grid.")
    parser.add_argument("--batch", default="term_probe_grid_all_e200")
    parser.add_argument("--encoders", nargs="+", default=["graph_fft", "graph_no_fft", "mlp"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--transition-weight", type=float, default=0.05)
    parser.add_argument("--line-transition-weight", type=float, default=0.0)
    parser.add_argument("--final-train", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = Path("runs") / args.batch
    root.mkdir(parents=True, exist_ok=True)
    for encoder in args.encoders:
        for seed in args.seeds:
            run_dir = root / f"{encoder}_s{seed:03d}"
            metrics_path = run_dir / "metrics.json"
            if metrics_path.exists() and not args.force:
                print(f"SKIP {run_dir} (metrics.json exists)", flush=True)
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            run_command(
                [
                    sys.executable,
                    "train_term_probe.py",
                    "--samples",
                    "processed/samples.jsonl",
                    "--plus-summary",
                    "processed_plus/summary.json",
                    "--output-dir",
                    str(run_dir),
                    "--seed",
                    str(seed),
                    "--text-types",
                    "all",
                    "--encoder",
                    encoder,
                    "--hidden-dim",
                    "64",
                    "--batch-size",
                    "64",
                    "--epochs",
                    str(args.epochs),
                    "--patience",
                    str(args.patience),
                    "--transition-weight",
                    str(args.transition_weight),
                    "--line-transition-weight",
                    str(args.line_transition_weight),
                    "--device",
                    args.device,
                ]
                + (["--final-train"] if args.final_train else [])
            )

    run_command([sys.executable, "summarize_term_grid.py", str(root)])


if __name__ == "__main__":
    main()
