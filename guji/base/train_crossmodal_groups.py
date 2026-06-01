from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sae_groups import cluster_decoder_features, codes_to_group_codes, group_sizes, load_sae_checkpoint
from train_crossmodal_sae import (
    CrossmodalConfig,
    CrossmodalSAEAligner,
    build_targets,
    collate,
    current_top_k,
    make_loader,
    mean_code_baseline,
    move_batch,
    prepare_inputs,
    set_seed,
    split_by_hexagram,
    resolve_device,
)
from yijing_dataset import YijingVAEDataset


@dataclass
class GroupConfig:
    embeddings: str
    sae_checkpoint: str
    output_dir: str
    seed: int = 0
    num_groups: int = 16
    hidden_dim: int = 64
    batch_size: int = 64
    epochs: int = 300
    patience: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    active_weight: float = 0.8
    active_pos_weight: float = 4.0
    code_weight: float = 1.0
    contrastive_weight: float = 0.05
    target_norm: str = "log_quantile"
    target_quantile: float = 0.95
    target_clip: float = 3.0
    target_residual: str = "positive_train_mean"
    target_residual_floor: float = 0.0
    pred_top_k: int = 4
    warmup_top_k: int = 8
    k_warmup_epochs: int = 30
    soft_topk_epochs: int = 10
    soft_topk_temperature: float = 1.0
    nce_start_epoch: int = 20
    nce_ramp_epochs: int = 30
    nce_temperature: float = 0.2
    position_mask_prob: float = 0.3
    line_dropout_prob: float = 0.15
    train_hexagrams: int = 48
    val_hexagrams: int = 8
    device: str = "auto"


def ramp(final_weight: float, epoch: int, start: int, ramp_epochs: int) -> float:
    if final_weight == 0.0:
        return 0.0
    if epoch < start:
        return 0.0
    if ramp_epochs <= 0:
        return final_weight
    return final_weight * min(1.0, (epoch - start + 1) / ramp_epochs)


def info_nce(pred: torch.Tensor, target: torch.Tensor, temperature: float) -> torch.Tensor:
    pred = F.normalize(pred, dim=-1)
    target = F.normalize(target, dim=-1)
    logits = pred @ target.T / temperature
    labels = torch.arange(pred.shape[0], device=pred.device)
    return F.cross_entropy(logits, labels)


def compute_loss(
    outputs: dict[str, torch.Tensor],
    target: torch.Tensor,
    config: GroupConfig,
    epoch: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    pred = outputs["features"]
    active_target = (target > 1e-6).float()
    pos_weight = pred.new_full((target.shape[1],), config.active_pos_weight)
    active_bce = F.binary_cross_entropy_with_logits(outputs["support_logits"], active_target, pos_weight=pos_weight)
    code_mse = F.mse_loss(pred, target)
    contrastive = info_nce(pred, target, config.nce_temperature) if pred.shape[0] > 1 else pred.new_tensor(0.0)
    nce_scale = config.contrastive_weight if epoch is None else ramp(
        config.contrastive_weight, epoch, config.nce_start_epoch, config.nce_ramp_epochs
    )
    loss = config.active_weight * active_bce + config.code_weight * code_mse + nce_scale * contrastive

    with torch.no_grad():
        pred_active = pred > 1e-6
        target_active = active_target.bool()
        overlap = (pred_active & target_active).float().sum(dim=-1)
        recall = overlap / target_active.float().sum(dim=-1).clamp_min(1.0)
        precision = overlap / pred_active.float().sum(dim=-1).clamp_min(1.0)
        cosine = F.cosine_similarity(pred, target, dim=-1)
    return loss, {
        "loss": float(loss.detach().cpu()),
        "active_bce": float(active_bce.detach().cpu()),
        "code_mse": float(code_mse.detach().cpu()),
        "contrastive": float(contrastive.detach().cpu()),
        "contrastive_scale": float(nce_scale),
        "code_cosine": float(cosine.mean().detach().cpu()),
        "active_recall": float(recall.mean().detach().cpu()),
        "active_precision": float(precision.mean().detach().cpu()),
        "pred_active": float(pred_active.float().sum(dim=-1).mean().detach().cpu()),
    }


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def summarize_targets(codes: torch.Tensor) -> dict[str, float]:
    active = codes > 1e-6
    return {
        "mean": float(codes.mean().detach().cpu()),
        "std": float(codes.std(unbiased=False).detach().cpu()),
        "max": float(codes.max().detach().cpu()),
        "active_rate": float(active.float().mean().detach().cpu()),
        "active_per_sample": float(active.float().sum(dim=-1).mean().detach().cpu()),
    }


def normalize_group_codes(
    group_codes: torch.Tensor,
    train_idx: list[int],
    config: GroupConfig,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Normalize max-pooled SAE groups using only train split statistics."""
    before = summarize_targets(group_codes)
    if config.target_norm == "none":
        return group_codes, {"mode": "none", "before": before, "after": before}
    if config.target_norm != "log_quantile":
        raise ValueError(f"unknown target_norm: {config.target_norm}")

    transformed = torch.log1p(group_codes)
    train_codes = transformed[train_idx]
    scales = transformed.new_ones(transformed.shape[1])
    quantile = min(1.0, max(0.0, config.target_quantile))
    for column in range(train_codes.shape[1]):
        positive = train_codes[:, column][train_codes[:, column] > 1e-6]
        if positive.numel() > 0:
            scales[column] = torch.quantile(positive, quantile).clamp_min(1e-6)

    normalized = transformed / scales.view(1, -1)
    if config.target_clip > 0:
        normalized = normalized.clamp(max=config.target_clip)
    return normalized, {
        "mode": config.target_norm,
        "quantile": config.target_quantile,
        "clip": config.target_clip,
        "scale_min": float(scales.min().detach().cpu()),
        "scale_mean": float(scales.mean().detach().cpu()),
        "scale_max": float(scales.max().detach().cpu()),
        "before": before,
        "after": summarize_targets(normalized),
    }


def residualize_group_codes(
    group_codes: torch.Tensor,
    train_idx: list[int],
    config: GroupConfig,
) -> tuple[torch.Tensor, dict[str, Any]]:
    before = summarize_targets(group_codes)
    if config.target_residual == "none":
        return group_codes, {"mode": "none", "before": before, "after": before}
    if config.target_residual != "positive_train_mean":
        raise ValueError(f"unknown target_residual: {config.target_residual}")

    train_mean = group_codes[train_idx].mean(dim=0)
    residual = (group_codes - train_mean.view(1, -1)).clamp_min(0.0)
    if config.target_residual_floor > 0:
        residual = torch.where(residual >= config.target_residual_floor, residual, torch.zeros_like(residual))
    return residual, {
        "mode": config.target_residual,
        "floor": config.target_residual_floor,
        "train_mean_min": float(train_mean.min().detach().cpu()),
        "train_mean_mean": float(train_mean.mean().detach().cpu()),
        "train_mean_max": float(train_mean.max().detach().cpu()),
        "before": before,
        "after": summarize_targets(residual),
    }


@torch.no_grad()
def evaluate(
    model: CrossmodalSAEAligner,
    loader,
    group_codes: torch.Tensor,
    model_config: CrossmodalConfig,
    config: GroupConfig,
    device: torch.device,
    epoch: int | None = None,
) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    for batch in loader:
        batch = move_batch(batch, device)
        structure_input, position_input, known_mask = prepare_inputs(
            batch["structure_bits"], batch["position_class"], model_config, training=False
        )
        outputs = model(structure_input, position_input, known_mask, top_k=config.pred_top_k)
        _, metrics = compute_loss(outputs, group_codes[batch["index"].long()], config, epoch=epoch)
        rows.append(metrics)
    return average(rows)


def train_one(config: GroupConfig) -> dict[str, Any]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = YijingVAEDataset(config.embeddings, include_moving_position=False)
    sae, sae_checkpoint = load_sae_checkpoint(config.sae_checkpoint, device)
    _, fine_codes = build_targets(dataset, sae, sae_checkpoint, device)
    assignments = cluster_decoder_features(sae, config.num_groups, seed=config.seed)
    train_idx, val_idx, test_idx = split_by_hexagram(dataset, config)  # type: ignore[arg-type]
    raw_group_codes = codes_to_group_codes(fine_codes, assignments, config.num_groups).to(device)
    group_codes, target_norm = normalize_group_codes(raw_group_codes, train_idx, config)
    group_codes, target_residual = residualize_group_codes(group_codes, train_idx, config)

    train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=True)
    eval_train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=False)
    val_loader = make_loader(dataset, val_idx, config.batch_size, shuffle=False)
    test_loader = make_loader(dataset, test_idx, config.batch_size, shuffle=False)

    model_config = CrossmodalConfig(
        embeddings=config.embeddings,
        sae_checkpoint=config.sae_checkpoint,
        output_dir=config.output_dir,
        seed=config.seed,
        hidden_dim=config.hidden_dim,
        batch_size=config.batch_size,
        epochs=config.epochs,
        patience=config.patience,
        lr=config.lr,
        weight_decay=config.weight_decay,
        pred_top_k=config.pred_top_k,
        warmup_top_k=config.warmup_top_k,
        k_warmup_epochs=config.k_warmup_epochs,
        position_mask_prob=config.position_mask_prob,
        line_dropout_prob=config.line_dropout_prob,
        train_hexagrams=config.train_hexagrams,
        val_hexagrams=config.val_hexagrams,
        device=config.device,
    )
    model = CrossmodalSAEAligner(config.num_groups, config.hidden_dim, config.pred_top_k).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    best_val = math.inf
    best_epoch = -1
    bad_epochs = 0
    history: list[dict[str, float | int]] = []
    best_path = output_dir / "best_crossmodal_groups.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        rows: list[dict[str, float]] = []
        top_k = current_top_k(model_config, epoch)
        for batch in train_loader:
            batch = move_batch(batch, device)
            structure_input, position_input, known_mask = prepare_inputs(
                batch["structure_bits"], batch["position_class"], model_config, training=True
            )
            outputs = model(
                structure_input,
                position_input,
                known_mask,
                top_k=top_k,
                soft_top_k=epoch <= config.soft_topk_epochs,
                soft_temperature=config.soft_topk_temperature,
            )
            loss, metrics = compute_loss(outputs, group_codes[batch["index"].long()], config, epoch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            rows.append(metrics)

        train_metrics = average(rows)
        val_metrics = evaluate(model, val_loader, group_codes, model_config, config, device, epoch=epoch)
        history.append(
            {
                "epoch": epoch,
                "top_k": top_k,
                "soft_top_k": epoch <= config.soft_topk_epochs,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"val_{key}": value for key, value in val_metrics.items()},
            }
        )
        if val_metrics["code_mse"] < best_val:
            best_val = val_metrics["code_mse"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(config),
                    "feature_dim": config.num_groups,
                    "assignments": assignments,
                    "group_sizes": group_sizes(assignments, config.num_groups),
                    "target_norm": target_norm,
                    "target_residual": target_residual,
                    "best_epoch": best_epoch,
                    "sae_checkpoint": config.sae_checkpoint,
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
        "best_epoch": best_epoch,
        "group_sizes": group_sizes(assignments, config.num_groups),
        "target_norm": target_norm,
        "target_residual": target_residual,
        "splits": {
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "test_samples": len(test_idx),
        },
        "train": evaluate(model, eval_train_loader, group_codes, model_config, config, device, epoch=best_epoch),
        "val": evaluate(model, val_loader, group_codes, model_config, config, device, epoch=best_epoch),
        "test": evaluate(model, test_loader, group_codes, model_config, config, device, epoch=best_epoch),
    }
    summary["baselines"] = {
        "val": mean_code_baseline(val_loader, group_codes, train_idx, config.pred_top_k, device),
        "test": mean_code_baseline(test_loader, group_codes, train_idx, config.pred_top_k, device),
    }
    summary["deltas"] = {
        "test_code_cosine_minus_mean": summary["test"]["code_cosine"]
        - summary["baselines"]["test"]["mean_code_cosine"],
        "test_code_mse_minus_mean": summary["test"]["code_mse"]
        - summary["baselines"]["test"]["mean_code_mse"],
        "test_active_recall_minus_mean": summary["test"]["active_recall"]
        - summary["baselines"]["test"]["mean_active_recall"],
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "history.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in history),
        encoding="utf-8",
    )
    print(json.dumps(summary["test"], ensure_ascii=False, indent=2))
    return summary


def parse_args() -> GroupConfig:
    parser = argparse.ArgumentParser(description="Train crossmodal model on grouped SAE feature targets.")
    parser.add_argument("--embeddings", default="processed/semantic_embeddings.npz")
    parser.add_argument("--sae-checkpoint", required=True)
    parser.add_argument("--output-dir", default="runs/crossmodal_groups_seed0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-groups", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--active-weight", type=float, default=0.8)
    parser.add_argument("--active-pos-weight", type=float, default=4.0)
    parser.add_argument("--code-weight", type=float, default=1.0)
    parser.add_argument("--contrastive-weight", type=float, default=0.05)
    parser.add_argument("--target-norm", choices=["none", "log_quantile"], default="log_quantile")
    parser.add_argument("--target-quantile", type=float, default=0.95)
    parser.add_argument("--target-clip", type=float, default=3.0)
    parser.add_argument("--target-residual", choices=["none", "positive_train_mean"], default="positive_train_mean")
    parser.add_argument("--target-residual-floor", type=float, default=0.0)
    parser.add_argument("--pred-top-k", type=int, default=4)
    parser.add_argument("--warmup-top-k", type=int, default=8)
    parser.add_argument("--k-warmup-epochs", type=int, default=30)
    parser.add_argument("--soft-topk-epochs", type=int, default=10)
    parser.add_argument("--soft-topk-temperature", type=float, default=1.0)
    parser.add_argument("--nce-start-epoch", type=int, default=20)
    parser.add_argument("--nce-ramp-epochs", type=int, default=30)
    parser.add_argument("--nce-temperature", type=float, default=0.2)
    parser.add_argument("--position-mask-prob", type=float, default=0.3)
    parser.add_argument("--line-dropout-prob", type=float, default=0.15)
    parser.add_argument("--train-hexagrams", type=int, default=48)
    parser.add_argument("--val-hexagrams", type=int, default=8)
    parser.add_argument("--device", default="auto")
    return GroupConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    train_one(parse_args())
