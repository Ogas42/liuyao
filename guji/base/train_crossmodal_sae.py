from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from gua_graph import bits_to_key, changed_key, key_to_bits, opposite_key
from sae_model import SparseAutoencoder
from yijing_dataset import YijingVAEDataset


@dataclass
class CrossmodalConfig:
    embeddings: str
    sae_checkpoint: str
    output_dir: str
    seed: int = 0
    hidden_dim: int = 64
    batch_size: int = 64
    epochs: int = 300
    patience: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    code_weight: float = 1.0
    inactive_weight: float = 0.1
    active_weight: float = 0.2
    active_pos_weight: float = 8.0
    value_weight: float = 0.5
    recon_weight: float = 0.5
    contrastive_weight: float = 0.0
    opposite_weight: float = 0.02
    transition_weight: float = 0.05
    l1_weight: float = 1e-4
    pred_top_k: int = 8
    warmup_top_k: int = 32
    k_warmup_epochs: int = 50
    soft_topk_epochs: int = 10
    soft_topk_temperature: float = 1.0
    support_warmup_epochs: int = 10
    semantic_ramp_epochs: int = 30
    nce_start_epoch: int = 20
    nce_ramp_epochs: int = 30
    nce_temperature: float = 0.1
    position_mask_prob: float = 0.3
    line_dropout_prob: float = 0.15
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


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    tensor_keys = [
        "index",
        "structure_bits",
        "position_class",
        "moving_position",
        "yao_value",
        "hexagram_order",
        "semantics",
    ]
    result = {key: torch.stack([item[key] for item in batch]) for key in tensor_keys}
    for key in ["sample_id", "text_type", "hexagram_key"]:
        result[key] = [item[key] for item in batch]
    return result


def split_by_hexagram(dataset: YijingVAEDataset, config: CrossmodalConfig) -> tuple[list[int], list[int], list[int]]:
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


def make_loader(dataset: YijingVAEDataset, indices: list[int], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


class HexagramGraphEncoder(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.node_proj = nn.Linear(6, hidden_dim)
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.fft_proj = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.combine = nn.LayerNorm(hidden_dim)
        self.register_buffer("adjacency", self._adjacency(), persistent=False)
        self.register_buffer("position", torch.linspace(0.0, 1.0, 6).view(1, 6, 1), persistent=False)
        self.register_buffer("upper_mask", torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.float32).view(1, 6, 1), persistent=False)
        self.register_buffer("central_mask", torch.tensor([0, 1, 1, 1, 1, 0], dtype=torch.float32).view(1, 6, 1), persistent=False)

    @staticmethod
    def _adjacency() -> torch.Tensor:
        adjacency = torch.eye(6)
        for left, right in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]:
            adjacency[left, right] = 1.0
            adjacency[right, left] = 1.0
        return adjacency / adjacency.sum(dim=1, keepdim=True)

    def forward(self, structure_bits: torch.Tensor, known_mask: torch.Tensor) -> torch.Tensor:
        bits = structure_bits.float().view(-1, 6, 1)
        known = known_mask.float().view(-1, 6, 1)
        batch = bits.shape[0]
        node_features = torch.cat(
            [
                bits,
                1.0 - bits,
                known,
                self.position.expand(batch, -1, -1),
                self.upper_mask.expand(batch, -1, -1),
                self.central_mask.expand(batch, -1, -1),
            ],
            dim=-1,
        )
        hidden = self.node_proj(node_features)
        neighbors = torch.einsum("ij,bjh->bih", self.adjacency, hidden)
        hidden = F.gelu(self.self_proj(hidden) + self.neighbor_proj(neighbors))
        graph_hidden = self.out(hidden.mean(dim=1))

        # Treat the six yao as a length-6 signal. The rFFT coefficients expose
        # repeated, alternating, and top/bottom-opposed structures to the probe.
        signal = (bits.squeeze(-1) * 2.0 - 1.0) * known.squeeze(-1)
        spectrum = torch.fft.rfft(signal, n=6, dim=-1, norm="ortho")
        fft_features = torch.cat([spectrum.real, spectrum.imag], dim=-1)
        return self.combine(graph_hidden + self.fft_proj(fft_features))


class CrossmodalSAEAligner(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, pred_top_k: int) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.pred_top_k = pred_top_k
        self.graph = HexagramGraphEncoder(hidden_dim)
        self.position_embedding = nn.Embedding(8, 8)
        self.position_encoder = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.support_head = nn.Linear(hidden_dim, feature_dim)
        self.value_head = nn.Linear(hidden_dim, feature_dim)

    def forward(
        self,
        structure_bits: torch.Tensor,
        position_class: torch.Tensor,
        known_mask: torch.Tensor,
        top_k: int | None = None,
        soft_top_k: bool = False,
        soft_temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        position_class = position_class.clamp(min=0, max=7)
        hidden = torch.cat(
            [self.graph(structure_bits, known_mask), self.position_encoder(self.position_embedding(position_class))],
            dim=-1,
        )
        hidden = self.trunk(hidden)
        support_logits = self.support_head(hidden)
        values = F.softplus(self.value_head(hidden))
        k = self.pred_top_k if top_k is None else top_k
        if k > 0 and k < values.shape[-1]:
            if soft_top_k:
                temperature = max(soft_temperature, 1e-3)
                support_probs = torch.sigmoid(support_logits / temperature)
                expected_k = support_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                soft_mask = (support_probs * (float(k) / expected_k)).clamp(max=1.0)
                hard_mask = soft_mask
                features = values * soft_mask
            else:
                _, top_indices = torch.topk(support_logits, k=k, dim=-1)
                hard_mask = torch.zeros_like(values).scatter(
                    dim=-1,
                    index=top_indices,
                    src=torch.ones_like(top_indices, dtype=values.dtype),
                )
                features = values * hard_mask
        else:
            hard_mask = torch.ones_like(values)
            features = values
        return {"logits": support_logits, "support_logits": support_logits, "values": values, "hard_mask": hard_mask, "features": features}


def load_sae(path: Path, device: torch.device) -> tuple[SparseAutoencoder, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "model_state" not in checkpoint:
        raise ValueError(f"invalid SAE checkpoint: {path}")
    sae = SparseAutoencoder(checkpoint["config"]).to(device)
    sae.load_state_dict(checkpoint["model_state"])
    sae.eval()
    for parameter in sae.parameters():
        parameter.requires_grad_(False)
    return sae, checkpoint


@torch.no_grad()
def build_targets(
    dataset: YijingVAEDataset,
    sae: SparseAutoencoder,
    sae_checkpoint: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    embeddings = dataset.embeddings
    if "semantic_mean" in sae_checkpoint and "semantic_std" in sae_checkpoint:
        mean = sae_checkpoint["semantic_mean"].detach().cpu()
        std = sae_checkpoint["semantic_std"].detach().cpu().clamp(min=1e-6)
        embeddings = (embeddings - mean) / std
    embeddings = embeddings.to(device)
    return embeddings, sae.encode(embeddings).detach()


def build_index_maps(
    dataset: YijingVAEDataset,
    allowed_indices: set[int] | None = None,
) -> tuple[dict[tuple[str, int], int], dict[str, int]]:
    by_key_pos: dict[tuple[str, int], int] = {}
    gua_by_key: dict[str, int] = {}
    for index in range(len(dataset)):
        if allowed_indices is not None and index not in allowed_indices:
            continue
        key = bits_to_key(dataset.structure_bits[index].int().tolist())
        position_class = int(dataset.moving_position[index].item()) + 1
        if position_class < 0:
            position_class = 0
        by_key_pos[(key, position_class)] = index
        if position_class == 0:
            gua_by_key[key] = index
    return by_key_pos, gua_by_key


def prepare_inputs(
    structure_bits: torch.Tensor,
    position_class: torch.Tensor,
    config: CrossmodalConfig,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    known_mask = torch.ones_like(structure_bits)
    structure_input = structure_bits.float()
    position_input = position_class.clone()
    if training and config.line_dropout_prob > 0:
        line_mask = torch.rand_like(structure_input) < config.line_dropout_prob
        known_mask[line_mask] = 0.0
        structure_input = structure_input.masked_fill(line_mask, 0.5)
    if training and config.position_mask_prob > 0:
        mask = (torch.rand_like(position_input.float()) < config.position_mask_prob) & (position_input != 0)
        position_input[mask] = 7
    return structure_input, position_input, known_mask


def current_top_k(config: CrossmodalConfig, epoch: int | None) -> int:
    if epoch is None or config.k_warmup_epochs <= 0:
        return config.pred_top_k
    progress = min(1.0, max(0.0, epoch / config.k_warmup_epochs))
    value = round(config.warmup_top_k + (config.pred_top_k - config.warmup_top_k) * progress)
    return max(1, int(value))


def ramp_weight(final_weight: float, epoch: int | None, start: int, ramp_epochs: int) -> float:
    if final_weight == 0.0:
        return 0.0
    if epoch is None:
        return final_weight
    if epoch < start:
        return 0.0
    if ramp_epochs <= 0:
        return final_weight
    progress = min(1.0, (epoch - start + 1) / ramp_epochs)
    return final_weight * progress


def info_nce(pred: torch.Tensor, target: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    pred = F.normalize(pred, dim=-1)
    target = F.normalize(target, dim=-1)
    logits = pred @ target.T / temperature
    labels = torch.arange(pred.shape[0], device=pred.device)
    return F.cross_entropy(logits, labels)


def opposite_loss(
    pred_features: torch.Tensor,
    batch_indices: torch.Tensor,
    dataset: YijingVAEDataset,
    target_codes: torch.Tensor,
    by_key_pos: dict[tuple[str, int], int],
    margin: float = 0.05,
) -> torch.Tensor:
    opposite_targets: list[torch.Tensor] = []
    keep: list[int] = []
    for row, sample_index in enumerate(batch_indices.detach().cpu().tolist()):
        key = bits_to_key(dataset.structure_bits[sample_index].int().tolist())
        position_class = int(dataset.moving_position[sample_index].item()) + 1
        target_index = by_key_pos.get((opposite_key(key), position_class))
        if target_index is not None:
            keep.append(row)
            opposite_targets.append(target_codes[target_index])
    if not keep:
        return pred_features.new_tensor(0.0)
    selected = pred_features[torch.tensor(keep, dtype=torch.long, device=pred_features.device)]
    opposite = torch.stack(opposite_targets).to(pred_features.device)
    cosine = F.cosine_similarity(selected, opposite, dim=-1)
    return F.relu(cosine - margin).mean()


def transition_delta_loss(
    model: CrossmodalSAEAligner,
    batch_indices: torch.Tensor,
    dataset: YijingVAEDataset,
    target_codes: torch.Tensor,
    gua_by_key: dict[str, int],
) -> torch.Tensor:
    source_bits: list[list[int]] = []
    target_bits: list[list[int]] = []
    target_deltas: list[torch.Tensor] = []
    device = target_codes.device
    for sample_index in batch_indices.detach().cpu().tolist():
        moving_position = int(dataset.moving_position[sample_index].item())
        if moving_position < 0:
            continue
        key = bits_to_key(dataset.structure_bits[sample_index].int().tolist())
        changed = changed_key(key, moving_position)
        source_index = gua_by_key.get(key)
        changed_index = gua_by_key.get(changed)
        if source_index is None or changed_index is None:
            continue
        source_bits.append(key_to_bits(key))
        target_bits.append(key_to_bits(changed))
        target_deltas.append(target_codes[changed_index] - target_codes[source_index])
    if not source_bits:
        return target_codes.new_tensor(0.0)
    source_tensor = torch.tensor(source_bits, dtype=torch.float32, device=device)
    target_tensor = torch.tensor(target_bits, dtype=torch.float32, device=device)
    pos = torch.zeros(len(source_bits), dtype=torch.long, device=device)
    known = torch.ones_like(source_tensor)
    source_pred = model(source_tensor, pos, known)["features"]
    changed_pred = model(target_tensor, pos, known)["features"]
    target_delta = torch.stack(target_deltas).to(device)
    return F.mse_loss(changed_pred - source_pred, target_delta)


def compute_loss(
    model: CrossmodalSAEAligner,
    sae: SparseAutoencoder,
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    target_embeddings: torch.Tensor,
    target_codes: torch.Tensor,
    dataset: YijingVAEDataset,
    by_key_pos: dict[tuple[str, int], int],
    gua_by_key: dict[str, int],
    support_pos_weight: torch.Tensor,
    config: CrossmodalConfig,
    epoch: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    indices = batch["index"].long()
    target_code = target_codes[indices]
    target_embedding = target_embeddings[indices]
    pred = outputs["features"]
    active_target = (target_code > 1e-6).float()
    pos_weight = support_pos_weight.to(pred.device).clamp(max=config.active_pos_weight)
    active = active_target.bool()
    inactive = ~active
    active_count = active_target.sum(dim=-1).clamp_min(1.0)
    inactive_count = inactive.float().sum(dim=-1).clamp_min(1.0)
    code_mse = F.mse_loss(pred, target_code)
    active_bce = F.binary_cross_entropy_with_logits(outputs["support_logits"], active_target, pos_weight=pos_weight)
    active_value_mse = (((outputs["values"] - target_code).pow(2) * active_target).sum(dim=-1) / active_count).mean()
    inactive_value_mse = ((pred.pow(2) * inactive.float()).sum(dim=-1) / inactive_count).mean()
    sparse_code_loss = active_value_mse + config.inactive_weight * inactive_value_mse
    recon = sae.decode(pred)
    recon_mse = F.mse_loss(recon, target_embedding)
    contrastive = info_nce(pred, target_code, temperature=config.nce_temperature) if pred.shape[0] > 1 else pred.new_tensor(0.0)
    opposite = opposite_loss(pred, indices, dataset, target_codes, by_key_pos)
    transition = transition_delta_loss(model, indices, dataset, target_codes, gua_by_key)
    l1 = pred.mean()
    semantic_scale = ramp_weight(1.0, epoch, start=config.support_warmup_epochs + 1, ramp_epochs=config.semantic_ramp_epochs)
    contrastive_scale = ramp_weight(config.contrastive_weight, epoch, start=config.nce_start_epoch, ramp_epochs=config.nce_ramp_epochs)
    loss = (
        semantic_scale * config.code_weight * sparse_code_loss
        + config.active_weight * active_bce
        + semantic_scale * config.value_weight * code_mse
        + semantic_scale * config.recon_weight * recon_mse
        + contrastive_scale * contrastive
        + semantic_scale * config.opposite_weight * opposite
        + semantic_scale * config.transition_weight * transition
        + config.l1_weight * l1
    )
    with torch.no_grad():
        pred_active = pred > 1e-6
        target_active = target_code > 1e-6
        overlap = (pred_active & target_active).float().sum(dim=-1) / target_active.float().sum(dim=-1).clamp_min(1.0)
        support_pred = torch.topk(outputs["support_logits"], k=int(pred_active.float().sum(dim=-1).max().item()), dim=-1).indices
        support_mask = torch.zeros_like(pred_active, dtype=torch.float32).scatter(
            dim=-1,
            index=support_pred,
            src=torch.ones_like(support_pred, dtype=torch.float32),
        )
        support_precision = (support_mask.bool() & target_active).float().sum(dim=-1) / support_mask.sum(dim=-1).clamp_min(1.0)
        cosine = F.cosine_similarity(pred, target_code, dim=-1)
        recon_cosine = F.cosine_similarity(recon, target_embedding, dim=-1)
    return loss, {
        "loss": float(loss.detach().cpu()),
        "code_mse": float(code_mse.detach().cpu()),
        "sparse_code_loss": float(sparse_code_loss.detach().cpu()),
        "active_bce": float(active_bce.detach().cpu()),
        "active_value_mse": float(active_value_mse.detach().cpu()),
        "inactive_value_mse": float(inactive_value_mse.detach().cpu()),
        "recon_mse": float(recon_mse.detach().cpu()),
        "contrastive": float(contrastive.detach().cpu()),
        "contrastive_scale": float(contrastive_scale),
        "semantic_scale": float(semantic_scale),
        "opposite": float(opposite.detach().cpu()),
        "transition": float(transition.detach().cpu()),
        "l1": float(l1.detach().cpu()),
        "code_cosine": float(cosine.mean().detach().cpu()),
        "recon_cosine": float(recon_cosine.mean().detach().cpu()),
        "active_recall": float(overlap.mean().detach().cpu()),
        "support_precision": float(support_precision.mean().detach().cpu()),
        "pred_active": float(pred_active.float().sum(dim=-1).mean().detach().cpu()),
        "target_l1": float(target_code.sum(dim=-1).mean().detach().cpu()),
        "pred_l1": float(pred.sum(dim=-1).mean().detach().cpu()),
        "target_active_value_mean": float(target_code[active].mean().detach().cpu()) if active.any() else 0.0,
        "pred_active_value_mean": float(outputs["values"][active].mean().detach().cpu()) if active.any() else 0.0,
    }


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


@torch.no_grad()
def mean_code_baseline(
    loader: DataLoader,
    target_codes: torch.Tensor,
    train_indices: list[int],
    top_k: int,
    device: torch.device,
) -> dict[str, float]:
    mean_code = target_codes[train_indices].mean(dim=0).to(device)
    if 0 < top_k < mean_code.numel():
        values, indices = torch.topk(mean_code, k=top_k)
        sparse_mean = torch.zeros_like(mean_code).scatter(dim=-1, index=indices, src=values)
        mean_code = sparse_mean
    rows: list[dict[str, float]] = []
    for batch in loader:
        batch = move_batch(batch, device)
        target = target_codes[batch["index"].long()]
        pred = mean_code.expand_as(target)
        pred_active = pred > 1e-6
        target_active = target > 1e-6
        overlap = (pred_active & target_active).float().sum(dim=-1) / target_active.float().sum(dim=-1).clamp_min(1.0)
        rows.append(
            {
                "mean_code_mse": float(F.mse_loss(pred, target).detach().cpu()),
                "mean_code_cosine": float(F.cosine_similarity(pred, target, dim=-1).mean().detach().cpu()),
                "mean_active_recall": float(overlap.mean().detach().cpu()),
            }
        )
    return average(rows)


@torch.no_grad()
def evaluate(
    model: CrossmodalSAEAligner,
    sae: SparseAutoencoder,
    loader: DataLoader,
    target_embeddings: torch.Tensor,
    target_codes: torch.Tensor,
    dataset: YijingVAEDataset,
    by_key_pos: dict[tuple[str, int], int],
    gua_by_key: dict[str, int],
    support_pos_weight: torch.Tensor,
    config: CrossmodalConfig,
    device: torch.device,
    top_k: int | None = None,
    epoch: int | None = None,
    soft_top_k: bool = False,
) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    for batch in loader:
        batch = move_batch(batch, device)
        structure_input, position_input, known_mask = prepare_inputs(
            batch["structure_bits"], batch["position_class"], config, training=False
        )
        outputs = model(structure_input, position_input, known_mask, top_k=top_k, soft_top_k=soft_top_k)
        _, metrics = compute_loss(
            model,
            sae,
            outputs,
            batch,
            target_embeddings,
            target_codes,
            dataset,
            by_key_pos,
            gua_by_key,
            support_pos_weight,
            config,
            epoch=epoch,
        )
        rows.append(metrics)
    return average(rows)


def support_weights_and_prior(target_codes: torch.Tensor, train_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    active = (target_codes[train_indices] > 1e-6).float()
    positives = active.sum(dim=0)
    negatives = active.shape[0] - positives
    pos_weight = (negatives / positives.clamp_min(1.0)).clamp(min=1.0)
    prior = ((positives + 1.0) / (active.shape[0] + 2.0)).clamp(min=1e-4, max=1 - 1e-4)
    return pos_weight.detach(), prior.detach()


@torch.no_grad()
def initialize_support_bias(model: CrossmodalSAEAligner, prior: torch.Tensor) -> None:
    bias = torch.logit(prior.to(model.support_head.bias.device))
    model.support_head.bias.copy_(bias)


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    result = {}
    for key, value in batch.items():
        result[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return result


def train_one(config: CrossmodalConfig) -> dict[str, Any]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = YijingVAEDataset(config.embeddings, include_moving_position=False)
    sae, sae_checkpoint = load_sae(Path(config.sae_checkpoint), device)
    target_embeddings, target_codes = build_targets(dataset, sae, sae_checkpoint, device)
    train_idx, val_idx, test_idx = split_by_hexagram(dataset, config)
    support_pos_weight, support_prior = support_weights_and_prior(target_codes.detach().cpu(), train_idx)
    train_maps = build_index_maps(dataset, set(train_idx))
    val_maps = build_index_maps(dataset, set(val_idx))
    test_maps = build_index_maps(dataset, set(test_idx))

    train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=True)
    eval_train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=False)
    val_loader = make_loader(dataset, val_idx, config.batch_size, shuffle=False)
    test_loader = make_loader(dataset, test_idx, config.batch_size, shuffle=False)

    model = CrossmodalSAEAligner(
        feature_dim=int(target_codes.shape[1]),
        hidden_dim=config.hidden_dim,
        pred_top_k=config.pred_top_k,
    ).to(device)
    initialize_support_bias(model, support_prior)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    best_val = math.inf
    best_epoch = -1
    bad_epochs = 0
    history: list[dict[str, float | int]] = []
    best_path = output_dir / "best_crossmodal_sae.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_rows: list[dict[str, float]] = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            structure_input, position_input, known_mask = prepare_inputs(
                batch["structure_bits"], batch["position_class"], config, training=True
            )
            top_k = current_top_k(config, epoch)
            soft_top_k = epoch <= config.soft_topk_epochs
            outputs = model(
                structure_input,
                position_input,
                known_mask,
                top_k=top_k,
                soft_top_k=soft_top_k,
                soft_temperature=config.soft_topk_temperature,
            )
            loss, metrics = compute_loss(
                model,
                sae,
                outputs,
                batch,
                target_embeddings,
                target_codes,
                dataset,
                train_maps[0],
                train_maps[1],
                support_pos_weight,
                config,
                epoch=epoch,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_rows.append(metrics)

        train_metrics = average(train_rows)
        val_metrics = evaluate(
            model,
            sae,
            val_loader,
            target_embeddings,
            target_codes,
            dataset,
            val_maps[0],
            val_maps[1],
            support_pos_weight,
            config,
            device,
            top_k=top_k,
            epoch=epoch,
            soft_top_k=epoch <= config.soft_topk_epochs,
        )
        val_final_metrics = evaluate(
            model,
            sae,
            val_loader,
            target_embeddings,
            target_codes,
            dataset,
            val_maps[0],
            val_maps[1],
            support_pos_weight,
            config,
            device,
            top_k=config.pred_top_k,
            epoch=None,
            soft_top_k=False,
        )
        history.append(
            {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"val_{key}": value for key, value in val_metrics.items()},
                **{f"val_final_{key}": value for key, value in val_final_metrics.items()},
                "top_k": top_k,
                "soft_top_k": epoch <= config.soft_topk_epochs,
            }
        )
        if val_final_metrics["sparse_code_loss"] < best_val:
            best_val = val_final_metrics["sparse_code_loss"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(config),
                    "feature_dim": int(target_codes.shape[1]),
                    "best_epoch": best_epoch,
                    "splits": {"train": train_idx, "val": val_idx, "test": test_idx},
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
        "splits": {
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "test_samples": len(test_idx),
        },
        "support_target_stats": {
            "pos_weight_mean": float(support_pos_weight.mean().detach().cpu()),
            "pos_weight_max": float(support_pos_weight.max().detach().cpu()),
            "prior_mean": float(support_prior.mean().detach().cpu()),
            "prior_max": float(support_prior.max().detach().cpu()),
        },
        "train": evaluate(
            model,
            sae,
            eval_train_loader,
            target_embeddings,
            target_codes,
            dataset,
            train_maps[0],
            train_maps[1],
            support_pos_weight,
            config,
            device,
            top_k=config.pred_top_k,
        ),
        "val": evaluate(
            model,
            sae,
            val_loader,
            target_embeddings,
            target_codes,
            dataset,
            val_maps[0],
            val_maps[1],
            support_pos_weight,
            config,
            device,
            top_k=config.pred_top_k,
        ),
        "test": evaluate(
            model,
            sae,
            test_loader,
            target_embeddings,
            target_codes,
            dataset,
            test_maps[0],
            test_maps[1],
            support_pos_weight,
            config,
            device,
            top_k=config.pred_top_k,
        ),
    }
    summary["baselines"] = {
        "val": mean_code_baseline(val_loader, target_codes, train_idx, config.pred_top_k, device),
        "test": mean_code_baseline(test_loader, target_codes, train_idx, config.pred_top_k, device),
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


def parse_args() -> CrossmodalConfig:
    parser = argparse.ArgumentParser(description="Train a hexagram-structure encoder aligned to frozen SAE semantic codes.")
    parser.add_argument("--embeddings", default="processed/semantic_embeddings.npz")
    parser.add_argument("--sae-checkpoint", required=True)
    parser.add_argument("--output-dir", default="runs/crossmodal_sae_seed0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--code-weight", type=float, default=1.0)
    parser.add_argument("--inactive-weight", type=float, default=0.1)
    parser.add_argument("--active-weight", type=float, default=0.2)
    parser.add_argument("--active-pos-weight", type=float, default=8.0)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--recon-weight", type=float, default=0.5)
    parser.add_argument("--contrastive-weight", type=float, default=0.0)
    parser.add_argument("--opposite-weight", type=float, default=0.02)
    parser.add_argument("--transition-weight", type=float, default=0.05)
    parser.add_argument("--l1-weight", type=float, default=1e-4)
    parser.add_argument("--pred-top-k", type=int, default=8)
    parser.add_argument("--warmup-top-k", type=int, default=32)
    parser.add_argument("--k-warmup-epochs", type=int, default=50)
    parser.add_argument("--soft-topk-epochs", type=int, default=10)
    parser.add_argument("--soft-topk-temperature", type=float, default=1.0)
    parser.add_argument("--support-warmup-epochs", type=int, default=10)
    parser.add_argument("--semantic-ramp-epochs", type=int, default=30)
    parser.add_argument("--nce-start-epoch", type=int, default=20)
    parser.add_argument("--nce-ramp-epochs", type=int, default=30)
    parser.add_argument("--nce-temperature", type=float, default=0.1)
    parser.add_argument("--position-mask-prob", type=float, default=0.3)
    parser.add_argument("--line-dropout-prob", type=float, default=0.15)
    parser.add_argument("--train-hexagrams", type=int, default=48)
    parser.add_argument("--val-hexagrams", type=int, default=8)
    parser.add_argument("--device", default="auto")
    return CrossmodalConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    train_one(parse_args())
