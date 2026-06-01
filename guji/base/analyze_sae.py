from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from sae_model import SparseAutoencoder
from yijing_dataset import YijingVAEDataset, bits_to_key


JUDGMENT_TERMS = [
    "吉",
    "凶",
    "悔",
    "吝",
    "无咎",
    "無咎",
    "利",
    "不利",
    "厲",
    "厉",
    "亨",
    "貞",
    "贞",
]

STAGE_TERMS = [
    "初",
    "上",
    "往",
    "來",
    "来",
    "征",
    "進",
    "进",
    "退",
    "涉",
    "見",
    "见",
    "大人",
    "君子",
    "小人",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interpret sparse autoencoder features for Zhouyi semantics.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--embeddings", default="processed/semantic_embeddings.npz")
    parser.add_argument("--samples", default="processed/samples.jsonl")
    parser.add_argument("--output-dir", default="runs/sae_analysis")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def load_samples(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state" not in checkpoint or "config" not in checkpoint:
        raise ValueError(f"invalid SAE checkpoint: {path}")
    return checkpoint


def load_model(checkpoint: dict[str, Any], device: torch.device) -> SparseAutoencoder:
    model = SparseAutoencoder(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model


def encode_features(
    model: SparseAutoencoder,
    dataset: YijingVAEDataset,
    checkpoint: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    embeddings = dataset.embeddings
    if "semantic_mean" in checkpoint and "semantic_std" in checkpoint:
        mean = checkpoint["semantic_mean"].detach().cpu()
        std = checkpoint["semantic_std"].detach().cpu().clamp(min=1e-6)
        embeddings = (embeddings - mean) / std

    with torch.no_grad():
        x = embeddings.to(device)
        outputs = model(x)
        features = outputs["features"].detach().cpu().numpy()
        recon = outputs["reconstruction"].detach().cpu()
        cosine = F.cosine_similarity(recon, embeddings, dim=-1).cpu().numpy()
    return embeddings.cpu().numpy(), features, cosine


def keyword_counts(texts: list[str], terms: list[str]) -> dict[str, int]:
    counts = {term: 0 for term in terms}
    for text in texts:
        for term in terms:
            if term in text:
                counts[term] += 1
    return {term: count for term, count in counts.items() if count}


def feature_report(
    samples: list[dict[str, Any]],
    features: np.ndarray,
    top_k: int,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    feature_dim = int(features.shape[1])
    moving_positions = np.asarray([sample["moving_position"] for sample in samples])
    text_types = np.asarray([sample["text_type"] for sample in samples])

    for feature_idx in range(feature_dim):
        activations = features[:, feature_idx]
        active_mask = activations > 1e-6
        top_indices = np.argsort(-activations)[:top_k]
        active_texts = [samples[i]["text"] for i, active in enumerate(active_mask) if active]

        position_counts: dict[str, int] = {}
        for position in moving_positions[active_mask].tolist():
            key = str(int(position))
            position_counts[key] = position_counts.get(key, 0) + 1

        text_type_counts: dict[str, int] = {}
        for text_type in text_types[active_mask].tolist():
            key = str(text_type)
            text_type_counts[key] = text_type_counts.get(key, 0) + 1

        top_samples = []
        for index in top_indices:
            sample = samples[int(index)]
            top_samples.append(
                {
                    "activation": float(activations[index]),
                    "sample_id": sample["sample_id"],
                    "hexagram_name": sample["hexagram_name"],
                    "text_type": sample["text_type"],
                    "moving_position": int(sample["moving_position"]),
                    "yao_value": int(sample["yao_value"]),
                    "structure_key": "".join(str(bit) for bit in sample["structure"]),
                    "text": sample["text"],
                }
            )

        reports.append(
            {
                "feature": feature_idx,
                "max_activation": float(activations.max()),
                "mean_activation": float(activations.mean()),
                "active_count": int(active_mask.sum()),
                "active_fraction": float(active_mask.mean()),
                "position_counts": position_counts,
                "text_type_counts": text_type_counts,
                "judgment_terms": keyword_counts(active_texts, JUDGMENT_TERMS),
                "stage_terms": keyword_counts(active_texts, STAGE_TERMS),
                "top_samples": top_samples,
            }
        )
    return reports


def write_feature_matrix(
    path: Path,
    samples: list[dict[str, Any]],
    features: np.ndarray,
    cosine: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "sample_id",
        "hexagram_name",
        "text_type",
        "moving_position",
        "yao_value",
        "structure_key",
        "recon_cosine",
    ] + [f"f{i}" for i in range(features.shape[1])]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for index, sample in enumerate(samples):
            writer.writerow(
                [
                    sample["sample_id"],
                    sample["hexagram_name"],
                    sample["text_type"],
                    int(sample["moving_position"]),
                    int(sample["yao_value"]),
                    "".join(str(bit) for bit in sample["structure"]),
                    float(cosine[index]),
                    *[float(value) for value in features[index]],
                ]
            )


def write_markdown(path: Path, reports: list[dict[str, Any]], top_n: int = 24) -> None:
    ranked = sorted(reports, key=lambda item: item["active_count"], reverse=True)
    lines = ["# SAE Feature Report", ""]
    for report in ranked[:top_n]:
        lines.append(
            f"## Feature {report['feature']} | active={report['active_count']} "
            f"| max={report['max_activation']:.4f}"
        )
        lines.append("")
        lines.append(f"- Positions: `{report['position_counts']}`")
        lines.append(f"- Text types: `{report['text_type_counts']}`")
        lines.append(f"- Judgment terms: `{report['judgment_terms']}`")
        lines.append(f"- Stage terms: `{report['stage_terms']}`")
        lines.append("")
        lines.append("| activation | sample | position | text |")
        lines.append("|---:|---|---:|---|")
        for sample in report["top_samples"][:5]:
            text = str(sample["text"]).replace("|", " ")
            lines.append(
                f"| {sample['activation']:.4f} | {sample['sample_id']} | "
                f"{sample['moving_position']} | {text} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint_path = Path(args.checkpoint)
    embeddings_path = Path(args.embeddings)
    samples_path = Path(args.samples)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(samples_path)
    dataset = YijingVAEDataset(embeddings_path, include_moving_position=False)
    if len(samples) != len(dataset):
        raise ValueError(f"samples/dataset length mismatch: {len(samples)} vs {len(dataset)}")

    checkpoint = load_checkpoint(checkpoint_path, device)
    model = load_model(checkpoint, device)
    _, features, cosine = encode_features(model, dataset, checkpoint, device)
    reports = feature_report(samples, features, top_k=args.top_k)

    write_feature_matrix(output_dir / "sae_features.csv", samples, features, cosine)
    (output_dir / "feature_report.json").write_text(
        json.dumps(
            {
                "num_samples": len(samples),
                "feature_dim": int(features.shape[1]),
                "mean_recon_cosine": float(np.mean(cosine)),
                "mean_active_features": float((features > 1e-6).sum(axis=1).mean()),
                "features": reports,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_markdown(output_dir / "feature_report.md", reports)
    print(f"[analyze_sae] wrote outputs to {output_dir}")


if __name__ == "__main__":
    main()
