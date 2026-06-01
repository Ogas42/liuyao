from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from sae_model import SAEConfig, SparseAutoencoder
from train_vae import collate, hexagram_split, mean_or_nan, move_batch
from yijing_dataset import YijingVAEDataset


@dataclass
class TrainSAEConfig:
    embeddings: str
    output_dir: str
    seed: int = 0
    feature_dim: int = 128
    activation: str = "relu"
    top_k: int = 16
    batch_size: int = 64
    epochs: int = 500
    patience: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-5
    l1_weight: float = 1e-3
    train_hexagrams: int = 48
    val_hexagrams: int = 8
    device: str = "auto"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def fit_semantic_standardizer(dataset: YijingVAEDataset, train_idx: Iterable[int]) -> tuple[torch.Tensor, torch.Tensor]:
    train_embeddings = dataset.embeddings[list(train_idx)]
    mean = train_embeddings.mean(dim=0)
    std = train_embeddings.std(dim=0).clamp(min=1e-6)
    return mean, std


def make_loader(dataset: YijingVAEDataset, indices: list[int], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def compute_sae_loss(outputs: dict[str, torch.Tensor], target: torch.Tensor, l1_weight: float) -> tuple[torch.Tensor, dict]:
    recon_mse = F.mse_loss(outputs["reconstruction"], target)
    l1 = outputs["features"].abs().mean()
    loss = recon_mse + l1_weight * l1
    nonzero = (outputs["features"] > 1e-6).float().sum(dim=-1).mean()
    return loss, {
        "loss": float(loss.detach().cpu()),
        "recon_mse": float(recon_mse.detach().cpu()),
        "l1": float(l1.detach().cpu()),
        "active_features_per_sample": float(nonzero.detach().cpu()),
    }


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


@torch.no_grad()
def evaluate(model: SparseAutoencoder, loader: DataLoader, config: TrainSAEConfig, device: torch.device) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    cosines: list[float] = []
    feature_sums = torch.zeros(model.config.feature_dim, device=device)
    feature_counts = torch.zeros(model.config.feature_dim, device=device)
    total_samples = 0

    for batch in loader:
        batch = move_batch(batch, device)
        outputs = model(batch["semantics"])
        _, metrics = compute_sae_loss(outputs, batch["semantics"], config.l1_weight)
        rows.append(metrics)
        cosines.extend(F.cosine_similarity(outputs["reconstruction"], batch["semantics"], dim=-1).detach().cpu().tolist())
        active = outputs["features"] > 1e-6
        feature_sums += outputs["features"].sum(dim=0)
        feature_counts += active.float().sum(dim=0)
        total_samples += int(active.shape[0])

    metrics = average(rows)
    metrics["recon_cosine"] = mean_or_nan(cosines)
    metrics["dead_feature_fraction"] = float((feature_counts == 0).float().mean().detach().cpu())
    metrics["feature_density"] = float((feature_counts.sum() / max(1, total_samples * model.config.feature_dim)).detach().cpu())
    metrics["mean_feature_activation"] = float((feature_sums.sum() / max(1, total_samples * model.config.feature_dim)).detach().cpu())
    return metrics


def train_one(config: TrainSAEConfig) -> dict:
    set_seed(config.seed)
    device = resolve_device(config.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = YijingVAEDataset(config.embeddings, include_moving_position=False)
    train_idx, val_idx, test_idx = hexagram_split(dataset, config)  # type: ignore[arg-type]
    mean, std = fit_semantic_standardizer(dataset, train_idx)
    dataset.embeddings = (dataset.embeddings - mean) / std

    train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=True)
    eval_train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=False)
    val_loader = make_loader(dataset, val_idx, config.batch_size, shuffle=False)
    test_loader = make_loader(dataset, test_idx, config.batch_size, shuffle=False)

    model_config = SAEConfig(
        input_dim=int(dataset.embeddings.shape[1]),
        feature_dim=config.feature_dim,
        activation=config.activation,
        top_k=config.top_k,
    )
    model = SparseAutoencoder(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    best_val = math.inf
    best_epoch = -1
    bad_epochs = 0
    history: list[dict] = []
    best_path = output_dir / "best_sae.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_rows: list[dict[str, float]] = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            outputs = model(batch["semantics"])
            loss, metrics = compute_sae_loss(outputs, batch["semantics"], config.l1_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            model.normalize_decoder()
            train_rows.append(metrics)

        train_metrics = average(train_rows)
        val_metrics = evaluate(model, val_loader, config, device)
        row = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)

        if val_metrics["recon_mse"] < best_val:
            best_val = val_metrics["recon_mse"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": model.config_dict(),
                    "train_config": asdict(config),
                    "semantic_mean": mean,
                    "semantic_std": std,
                    "splits": {"train": train_idx, "val": val_idx, "test": test_idx},
                    "best_epoch": best_epoch,
                },
                best_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    summary = {
        "config": asdict(config),
        "model_config": model.config_dict(),
        "best_epoch": best_epoch,
        "splits": {
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "test_samples": len(test_idx),
        },
        "train": evaluate(model, eval_train_loader, config, device),
        "val": evaluate(model, val_loader, config, device),
        "test": evaluate(model, test_loader, config, device),
    }

    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "history.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in history),
        encoding="utf-8",
    )
    print(json.dumps(summary["test"], ensure_ascii=False, indent=2))
    return summary


def parse_args() -> TrainSAEConfig:
    parser = argparse.ArgumentParser(description="Train a sparse autoencoder over Zhouyi semantic embeddings.")
    parser.add_argument("--embeddings", default="processed/semantic_embeddings.npz")
    parser.add_argument("--output-dir", default="runs/sae_seed0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--activation", choices=["relu", "topk"], default="relu")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--l1-weight", type=float, default=1e-3)
    parser.add_argument("--train-hexagrams", type=int, default=48)
    parser.add_argument("--val-hexagrams", type=int, default=8)
    parser.add_argument("--device", default="auto")
    return TrainSAEConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    train_one(parse_args())
