from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from sae_model import SparseAutoencoder
from train_crossmodal_sae import (
    CrossmodalSAEAligner,
    build_targets,
    collate,
    load_sae,
    prepare_inputs,
)
from yijing_dataset import YijingVAEDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze hexagram-to-SAE crossmodal alignment.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--embeddings", default="processed/semantic_embeddings.npz")
    parser.add_argument("--samples", default="processed/samples.jsonl")
    parser.add_argument("--sae-checkpoint", default=None)
    parser.add_argument("--output-dir", default="runs/crossmodal_sae_analysis")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def load_samples(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_crossmodal_model(path: Path, device: torch.device) -> tuple[CrossmodalSAEAligner, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint or "config" not in checkpoint:
        raise ValueError(f"invalid crossmodal checkpoint: {path}")
    config = checkpoint["config"]
    model = CrossmodalSAEAligner(
        feature_dim=int(checkpoint["feature_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        pred_top_k=int(config["pred_top_k"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def top_feature_string(values: torch.Tensor, top_k: int) -> str:
    k = min(top_k, values.numel())
    top_values, top_indices = torch.topk(values, k=k)
    pairs = [
        f"{int(index)}:{float(value):.4f}"
        for index, value in zip(top_indices.detach().cpu(), top_values.detach().cpu())
        if float(value) > 1e-6
    ]
    return " ".join(pairs)


@torch.no_grad()
def collect_predictions(
    model: CrossmodalSAEAligner,
    sae: SparseAutoencoder,
    dataset: YijingVAEDataset,
    target_embeddings: torch.Tensor,
    target_codes: torch.Tensor,
    batch_size: int,
    top_k: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    rows: list[dict[str, Any]] = []
    pred_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []

    for batch in loader:
        batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
        structure_input, position_input, known_mask = prepare_inputs(
            batch["structure_bits"],
            batch["position_class"],
            config=type("EvalConfig", (), {"line_dropout_prob": 0.0, "position_mask_prob": 0.0})(),
            training=False,
        )
        pred = model(structure_input, position_input, known_mask)["features"]
        indices = batch["index"].long()
        target = target_codes[indices]
        recon = sae.decode(pred)
        target_embedding = target_embeddings[indices]

        code_cos = F.cosine_similarity(pred, target, dim=-1)
        recon_cos = F.cosine_similarity(recon, target_embedding, dim=-1)
        pred_active = pred > 1e-6
        target_active = target > 1e-6
        active_recall = (pred_active & target_active).float().sum(dim=-1) / target_active.float().sum(dim=-1).clamp_min(1.0)
        active_precision = (pred_active & target_active).float().sum(dim=-1) / pred_active.float().sum(dim=-1).clamp_min(1.0)

        pred_chunks.append(pred.detach().cpu())
        target_chunks.append(target.detach().cpu())
        for local_idx, sample_index in enumerate(indices.detach().cpu().tolist()):
            item = dataset[sample_index]
            rows.append(
                {
                    "index": int(sample_index),
                    "sample_id": item["sample_id"],
                    "text_type": item["text_type"],
                    "moving_position": int(item["moving_position"]),
                    "yao_value": int(item["yao_value"]),
                    "structure_key": item["hexagram_key"],
                    "code_cosine": float(code_cos[local_idx].detach().cpu()),
                    "recon_cosine": float(recon_cos[local_idx].detach().cpu()),
                    "active_recall": float(active_recall[local_idx].detach().cpu()),
                    "active_precision": float(active_precision[local_idx].detach().cpu()),
                    "pred_top_features": top_feature_string(pred[local_idx], top_k),
                    "target_top_features": top_feature_string(target[local_idx], top_k),
                }
            )
    return rows, torch.cat(pred_chunks).numpy(), torch.cat(target_chunks).numpy()


def summarize(rows: list[dict[str, Any]], pred: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    def mean(key: str, selected: list[dict[str, Any]] | None = None) -> float:
        values = [float(row[key]) for row in (selected if selected is not None else rows)]
        return float(np.mean(values)) if values else float("nan")

    by_position: dict[str, dict[str, float | int]] = {}
    for position in sorted({int(row["moving_position"]) for row in rows}):
        selected = [row for row in rows if int(row["moving_position"]) == position]
        by_position[str(position)] = {
            "count": len(selected),
            "code_cosine": mean("code_cosine", selected),
            "active_recall": mean("active_recall", selected),
            "active_precision": mean("active_precision", selected),
            "recon_cosine": mean("recon_cosine", selected),
        }

    pred_counts = (pred > 1e-6).sum(axis=0)
    target_counts = (target > 1e-6).sum(axis=0)
    feature_rows = []
    for feature in range(pred.shape[1]):
        feature_rows.append(
            {
                "feature": feature,
                "pred_active": int(pred_counts[feature]),
                "target_active": int(target_counts[feature]),
                "activation_gap": int(pred_counts[feature] - target_counts[feature]),
            }
        )
    feature_rows.sort(key=lambda item: abs(int(item["activation_gap"])), reverse=True)

    return {
        "num_samples": len(rows),
        "feature_dim": int(pred.shape[1]),
        "code_cosine": mean("code_cosine"),
        "active_recall": mean("active_recall"),
        "active_precision": mean("active_precision"),
        "recon_cosine": mean("recon_cosine"),
        "pred_active_per_sample": float((pred > 1e-6).sum(axis=1).mean()),
        "target_active_per_sample": float((target > 1e-6).sum(axis=1).mean()),
        "by_position": by_position,
        "largest_feature_count_gaps": feature_rows[:20],
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = YijingVAEDataset(args.embeddings, include_moving_position=False)
    samples = load_samples(Path(args.samples))
    if len(samples) != len(dataset):
        raise ValueError(f"samples/dataset length mismatch: {len(samples)} vs {len(dataset)}")

    model, checkpoint = load_crossmodal_model(Path(args.checkpoint), device)
    sae_path = Path(args.sae_checkpoint or checkpoint.get("sae_checkpoint", ""))
    sae, sae_checkpoint = load_sae(sae_path, device)
    target_embeddings, target_codes = build_targets(dataset, sae, sae_checkpoint, device)

    rows, pred, target = collect_predictions(
        model,
        sae,
        dataset,
        target_embeddings,
        target_codes,
        batch_size=args.batch_size,
        top_k=args.top_k,
        device=device,
    )
    for row in rows:
        row["text"] = samples[int(row["index"])]["text"]

    write_csv(output_dir / "crossmodal_predictions.csv", rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summarize(rows, pred, target), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[analyze_crossmodal_sae] wrote outputs to {output_dir}")


if __name__ == "__main__":
    main()
