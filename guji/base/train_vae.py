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
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from model_vae import ZhouyiVAE, ZhouyiVAEConfig, kl_divergence, orthogonal_loss
from yijing_dataset import YijingVAEDataset


@dataclass
class TrainConfig:
    embeddings: str
    output_dir: str
    seed: int = 0
    latent_dim: int = 16
    hidden_dim: int = 64
    batch_size: int = 32
    epochs: int = 300
    patience: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    beta_max: float = 1e-3
    beta_warmup_epochs: int = 80
    sem_weight: float = 1.0
    struct_weight: float = 0.2
    pos_weight: float = 0.1
    orth_weight: float = 0.05
    residual_weight: float = 0.2
    structure_pos_confusion_weight: float = 0.05
    position_mask_prob: float = 0.3
    use_graph_structure: bool = True
    train_hexagrams: int = 48
    val_hexagrams: int = 8
    permutation: str = "none"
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


def collate(batch: list[dict]) -> dict:
    tensor_keys = [
        "structure_bits",
        "position_class",
        "moving_position",
        "moving_onehot",
        "yao_value",
        "hexagram_order",
        "semantics",
    ]
    result = {key: torch.stack([item[key] for item in batch]) for key in tensor_keys}
    for key in ["sample_id", "text_type", "hexagram_key"]:
        result[key] = [item[key] for item in batch]
    return result


def hexagram_split(dataset: YijingVAEDataset, config: TrainConfig) -> tuple[list[int], list[int], list[int]]:
    orders = sorted({int(item) for item in dataset.hexagram_order.tolist() if int(item) > 0})
    rng = random.Random(config.seed)
    rng.shuffle(orders)
    train_orders = set(orders[: config.train_hexagrams])
    val_orders = set(orders[config.train_hexagrams : config.train_hexagrams + config.val_hexagrams])
    test_orders = set(orders[config.train_hexagrams + config.val_hexagrams :])

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for index, order in enumerate(dataset.hexagram_order.tolist()):
        order = int(order)
        if order in train_orders:
            train_idx.append(index)
        elif order in val_orders:
            val_idx.append(index)
        elif order in test_orders:
            test_idx.append(index)
    return train_idx, val_idx, test_idx


def fit_semantic_standardizer(dataset: YijingVAEDataset, train_idx: Iterable[int]) -> tuple[torch.Tensor, torch.Tensor]:
    train_embeddings = dataset.embeddings[list(train_idx)]
    mean = train_embeddings.mean(dim=0)
    std = train_embeddings.std(dim=0).clamp(min=1e-6)
    return mean, std


def apply_semantic_standardizer(dataset: YijingVAEDataset, mean: torch.Tensor, std: torch.Tensor) -> None:
    dataset.embeddings = (dataset.embeddings - mean) / std


def apply_permutation(dataset: YijingVAEDataset, indices: list[int], mode: str, seed: int) -> None:
    if mode == "none":
        return
    rng = np.random.default_rng(seed)
    embeddings = dataset.embeddings.clone()
    if mode == "global":
        shuffled = np.asarray(indices)
        rng.shuffle(shuffled)
        dataset.embeddings[indices] = embeddings[shuffled]
        return
    if mode == "within_position":
        positions = dataset.moving_position.numpy()
        for position in sorted(set(int(positions[i]) for i in indices)):
            group = np.asarray([i for i in indices if int(positions[i]) == position])
            shuffled = group.copy()
            rng.shuffle(shuffled)
            dataset.embeddings[group.tolist()] = embeddings[shuffled.tolist()]
        return
    raise ValueError(f"unknown permutation mode: {mode}")


def make_loader(dataset: YijingVAEDataset, indices: list[int], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def beta_for_epoch(epoch: int, config: TrainConfig) -> float:
    if config.beta_warmup_epochs <= 0:
        return config.beta_max
    return config.beta_max * min(1.0, epoch / config.beta_warmup_epochs)


def masked_position_class(position_class: torch.Tensor, mask_prob: float, training: bool) -> torch.Tensor:
    if not training or mask_prob <= 0.0:
        return position_class
    keep_none = position_class == 0
    mask = (torch.rand_like(position_class.float()) < mask_prob) & ~keep_none
    result = position_class.clone()
    result[mask] = 7
    return result


def compute_residual_target(outputs: dict[str, torch.Tensor], semantics: torch.Tensor) -> torch.Tensor:
    return semantics - outputs["position_semantic_recon"].detach()


def uniform_confusion_loss(logits: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    target = torch.full_like(log_probs, 1.0 / log_probs.shape[-1])
    return F.kl_div(log_probs, target, reduction="batchmean")


def compute_loss(outputs: dict[str, torch.Tensor], batch: dict, config: TrainConfig, beta: float) -> tuple[torch.Tensor, dict]:
    semantics = batch["semantics"]
    structure_bits = batch["structure_bits"]
    position_class = batch["position_class"]
    sem_mse = F.mse_loss(outputs["semantic_recon"], semantics)
    residual_mse = F.mse_loss(outputs["structure_semantic_recon"], compute_residual_target(outputs, semantics))
    struct_bce = F.binary_cross_entropy_with_logits(outputs["structure_logits"], structure_bits.float())
    pos_ce = F.cross_entropy(outputs["position_logits"], position_class.long())
    kl = (
        kl_divergence(outputs["structure_mu"], outputs["structure_logvar"])
        + kl_divergence(outputs["position_mu"], outputs["position_logvar"])
        + kl_divergence(outputs["semantic_mu"], outputs["semantic_logvar"])
        + kl_divergence(outputs["joint_mu"], outputs["joint_logvar"])
    )
    orth = orthogonal_loss(outputs["structure_mu"], outputs["position_mu"])
    structure_pos_confusion = uniform_confusion_loss(outputs["structure_position_logits"])
    loss = (
        config.sem_weight * sem_mse
        + config.residual_weight * residual_mse
        + config.struct_weight * struct_bce
        + config.pos_weight * pos_ce
        + config.orth_weight * orth
        + config.structure_pos_confusion_weight * structure_pos_confusion
        + beta * kl
    )
    metrics = {
        "loss": float(loss.detach().cpu()),
        "sem_mse": float(sem_mse.detach().cpu()),
        "residual_mse": float(residual_mse.detach().cpu()),
        "struct_bce": float(struct_bce.detach().cpu()),
        "pos_ce": float(pos_ce.detach().cpu()),
        "kl": float(kl.detach().cpu()),
        "orth": float(orth.detach().cpu()),
        "structure_pos_confusion": float(structure_pos_confusion.detach().cpu()),
    }
    return loss, metrics


def average_metric_dicts(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def cosine_per_sample(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(prediction, target, dim=-1)


@torch.no_grad()
def evaluate(model: ZhouyiVAE, loader: DataLoader, config: TrainConfig, device: torch.device, beta: float) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    sem_cosines: list[float] = []
    sem_cosines_gua: list[float] = []
    sem_cosines_yao: list[float] = []
    position_cosines: dict[int, list[float]] = {i: [] for i in range(6)}
    struct_accs: list[float] = []
    pos_correct = 0
    pos_total = 0
    mu_norms: list[float] = []
    vars_: list[float] = []

    cross_sem_cosines: list[float] = []
    struct_only_struct_accs: list[float] = []
    struct_only_pos_correct = 0
    struct_only_pos_total = 0
    sem_only_struct_accs: list[float] = []
    sem_only_pos_correct = 0
    sem_only_pos_total = 0

    for batch in loader:
        batch = move_batch(batch, device)
        outputs = model.forward_joint(batch["structure_bits"], batch["position_class"], batch["semantics"])
        _, metrics = compute_loss(outputs, batch, config, beta)
        rows.append(metrics)

        cos = cosine_per_sample(outputs["semantic_recon"], batch["semantics"]).detach().cpu()
        sem_cosines.extend(cos.tolist())
        for idx, text_type in enumerate(batch["text_type"]):
            if text_type == "gua_ci":
                sem_cosines_gua.append(float(cos[idx]))
            elif text_type == "yao_ci":
                sem_cosines_yao.append(float(cos[idx]))
                pos = int(batch["moving_position"][idx].detach().cpu())
                if pos in position_cosines:
                    position_cosines[pos].append(float(cos[idx]))

        struct_pred = (torch.sigmoid(outputs["structure_logits"]) >= 0.5).float()
        struct_accs.append(float((struct_pred == batch["structure_bits"]).float().mean().detach().cpu()))
        pos_pred = outputs["position_logits"].argmax(dim=-1)
        pos_correct += int((pos_pred == batch["position_class"]).sum().detach().cpu())
        pos_total += int(pos_pred.numel())
        mu_norms.extend(outputs["mu"].norm(dim=-1).detach().cpu().tolist())
        vars_.extend(outputs["logvar"].exp().mean(dim=-1).detach().cpu().tolist())

        cross = model.forward_structure_only(batch["structure_bits"], batch["position_class"])
        cross_cos = cosine_per_sample(cross["semantic_recon"], batch["semantics"]).detach().cpu()
        cross_sem_cosines.extend(cross_cos.tolist())
        cross_struct_pred = (torch.sigmoid(cross["structure_logits"]) >= 0.5).float()
        struct_only_struct_accs.append(float((cross_struct_pred == batch["structure_bits"]).float().mean().detach().cpu()))
        cross_pos_pred = cross["position_logits"].argmax(dim=-1)
        struct_only_pos_correct += int((cross_pos_pred == batch["position_class"]).sum().detach().cpu())
        struct_only_pos_total += int(cross_pos_pred.numel())

        sem_only = model.forward_semantics_only(batch["semantics"])
        sem_struct_pred = (torch.sigmoid(sem_only["structure_logits"]) >= 0.5).float()
        sem_only_struct_accs.append(float((sem_struct_pred == batch["structure_bits"]).float().mean().detach().cpu()))
        sem_pos_pred = sem_only["position_logits"].argmax(dim=-1)
        sem_only_pos_correct += int((sem_pos_pred == batch["position_class"]).sum().detach().cpu())
        sem_only_pos_total += int(sem_pos_pred.numel())

    metrics = average_metric_dicts(rows)
    metrics.update(
        {
            "sem_cosine_all": mean_or_nan(sem_cosines),
            "sem_cosine_gua_ci": mean_or_nan(sem_cosines_gua),
            "sem_cosine_yao_ci": mean_or_nan(sem_cosines_yao),
            "struct_bit_acc": mean_or_nan(struct_accs),
            "pos_acc": pos_correct / max(1, pos_total),
            "latent_mu_norm": mean_or_nan(mu_norms),
            "posterior_var_mean": mean_or_nan(vars_),
            "cross_struct_to_sem_cosine": mean_or_nan(cross_sem_cosines),
            "structure_only_struct_bit_acc": mean_or_nan(struct_only_struct_accs),
            "structure_only_pos_acc": struct_only_pos_correct / max(1, struct_only_pos_total),
            "cross_sem_to_struct_bit_acc": mean_or_nan(sem_only_struct_accs),
            "cross_sem_to_pos_acc": sem_only_pos_correct / max(1, sem_only_pos_total),
        }
    )
    for position, values in position_cosines.items():
        metrics[f"sem_cosine_pos_{position}"] = mean_or_nan(values)
    return metrics


def mean_or_nan(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(values))


def move_batch(batch: dict, device: torch.device) -> dict:
    result = {}
    for key, value in batch.items():
        result[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return result


@torch.no_grad()
def mean_baseline(loader: DataLoader, train_mean: torch.Tensor, device: torch.device) -> dict[str, float]:
    train_mean = train_mean.to(device)
    cosines: list[float] = []
    mses: list[float] = []
    for batch in loader:
        semantics = batch["semantics"].to(device)
        prediction = train_mean.expand_as(semantics)
        cosines.extend(cosine_per_sample(prediction, semantics).detach().cpu().tolist())
        mses.append(float(F.mse_loss(prediction, semantics).detach().cpu()))
    return {"mean_baseline_cosine": mean_or_nan(cosines), "mean_baseline_mse": mean_or_nan(mses)}


@torch.no_grad()
def position_baseline(train_loader: DataLoader, eval_loader: DataLoader, device: torch.device) -> dict[str, float]:
    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    for batch in train_loader:
        semantics = batch["semantics"].to(device)
        positions = batch["position_class"].tolist()
        for idx, position in enumerate(positions):
            position = int(position)
            sums[position] = sums.get(position, torch.zeros_like(semantics[idx])) + semantics[idx]
            counts[position] = counts.get(position, 0) + 1
    means = {position: value / counts[position] for position, value in sums.items()}
    global_mean = sum(sums.values()) / max(1, sum(counts.values()))

    cosines: list[float] = []
    mses: list[float] = []
    for batch in eval_loader:
        semantics = batch["semantics"].to(device)
        preds = []
        for position in batch["position_class"].tolist():
            preds.append(means.get(int(position), global_mean))
        prediction = torch.stack(preds)
        cosines.extend(cosine_per_sample(prediction, semantics).detach().cpu().tolist())
        mses.append(float(F.mse_loss(prediction, semantics).detach().cpu()))
    return {"position_baseline_cosine": mean_or_nan(cosines), "position_baseline_mse": mean_or_nan(mses)}


def train_one(config: TrainConfig) -> dict:
    set_seed(config.seed)
    device = resolve_device(config.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = YijingVAEDataset(config.embeddings, include_moving_position=False)
    train_idx, val_idx, test_idx = hexagram_split(dataset, config)
    mean, std = fit_semantic_standardizer(dataset, train_idx)
    apply_semantic_standardizer(dataset, mean, std)
    apply_permutation(dataset, train_idx, config.permutation, config.seed)

    train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=True)
    eval_train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=False)
    val_loader = make_loader(dataset, val_idx, config.batch_size, shuffle=False)
    test_loader = make_loader(dataset, test_idx, config.batch_size, shuffle=False)

    model_config = ZhouyiVAEConfig(
        semantic_dim=int(dataset.embeddings.shape[1]),
        latent_dim=config.latent_dim,
        hidden_dim=config.hidden_dim,
        use_graph_structure=config.use_graph_structure,
    )
    model = ZhouyiVAE(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    history: list[dict] = []
    best_val = math.inf
    best_epoch = -1
    bad_epochs = 0
    best_path = output_dir / "best_model.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        beta = beta_for_epoch(epoch, config)
        train_rows: list[dict[str, float]] = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            position_input = masked_position_class(batch["position_class"], config.position_mask_prob, training=True)
            outputs = model.forward_joint(batch["structure_bits"], position_input, batch["semantics"])
            loss, metrics = compute_loss(outputs, batch, config, beta)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_rows.append(metrics)

        train_metrics = average_metric_dicts(train_rows)
        val_metrics = evaluate(model, val_loader, config, device, beta)
        row = {
            "epoch": epoch,
            "beta": beta,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)

        val_score = val_metrics["sem_mse"]
        if val_score < best_val:
            best_val = val_score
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
    final_beta = beta_for_epoch(best_epoch, config)
    train_metrics = evaluate(model, eval_train_loader, config, device, final_beta)
    val_metrics = evaluate(model, val_loader, config, device, final_beta)
    test_metrics = evaluate(model, test_loader, config, device, final_beta)
    train_mean = dataset.embeddings[train_idx].mean(dim=0)
    baselines = {
        "val": {
            **mean_baseline(val_loader, train_mean, device),
            **position_baseline(eval_train_loader, val_loader, device),
        },
        "test": {
            **mean_baseline(test_loader, train_mean, device),
            **position_baseline(eval_train_loader, test_loader, device),
        },
    }

    summary = {
        "config": asdict(config),
        "model_config": model.config_dict(),
        "best_epoch": best_epoch,
        "splits": {
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "test_samples": len(test_idx),
            "train_hexagrams": len(set(int(dataset.hexagram_order[i]) for i in train_idx)),
            "val_hexagrams": len(set(int(dataset.hexagram_order[i]) for i in val_idx)),
            "test_hexagrams": len(set(int(dataset.hexagram_order[i]) for i in test_idx)),
        },
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "baselines": baselines,
        "deltas": {
            "test_cross_minus_mean": test_metrics["cross_struct_to_sem_cosine"]
            - baselines["test"]["mean_baseline_cosine"],
            "test_cross_minus_position": test_metrics["cross_struct_to_sem_cosine"]
            - baselines["test"]["position_baseline_cosine"],
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "history.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in history),
        encoding="utf-8",
    )
    print(json.dumps(summary["test"], ensure_ascii=False, indent=2))
    print(json.dumps(summary["deltas"], ensure_ascii=False, indent=2))
    return summary


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a minimal Zhouyi structure-semantics VAE.")
    parser.add_argument("--embeddings", default="processed/semantic_embeddings.npz")
    parser.add_argument("--output-dir", default="runs/vae_seed0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--beta-max", type=float, default=1e-3)
    parser.add_argument("--beta-warmup-epochs", type=int, default=80)
    parser.add_argument("--sem-weight", type=float, default=1.0)
    parser.add_argument("--struct-weight", type=float, default=0.2)
    parser.add_argument("--pos-weight", type=float, default=0.1)
    parser.add_argument("--orth-weight", type=float, default=0.05)
    parser.add_argument("--residual-weight", type=float, default=0.2)
    parser.add_argument("--position-mask-prob", type=float, default=0.3)
    parser.add_argument("--no-graph-structure", dest="use_graph_structure", action="store_false")
    parser.add_argument("--train-hexagrams", type=int, default=48)
    parser.add_argument("--val-hexagrams", type=int, default=8)
    parser.add_argument("--permutation", choices=["none", "global", "within_position"], default="none")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    train_one(parse_args())
