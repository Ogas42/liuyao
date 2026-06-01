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
from torch.utils.data import DataLoader, Dataset, Subset

from gua_graph import bits_to_key, changed_key, key_to_bits
from train_crossmodal_sae import HexagramGraphEncoder, resolve_device, set_seed


TERM_GROUPS: list[tuple[str, str, list[str]]] = [
    ("ji", "吉", ["吉"]),
    ("xiong", "凶", ["凶"]),
    ("hui", "悔", ["悔"]),
    ("lin", "吝", ["吝"]),
    ("wu_jiu", "无咎/無咎", ["无咎", "無咎"]),
    ("jiu_any", "咎", ["咎"]),
    ("li", "利", ["利"]),
    ("bu_li", "不利", ["不利"]),
    ("zhen", "貞/贞", ["貞", "贞"]),
    ("li_zhen", "利貞/利贞", ["利貞", "利贞"]),
    ("li_strict", "厲/厉", ["厲", "厉"]),
    ("fu", "孚", ["孚"]),
    ("zheng", "征", ["征"]),
    ("heng", "亨", ["亨"]),
]


@dataclass
class TermProbeConfig:
    samples: str = "processed/samples.jsonl"
    plus_summary: str = "processed_plus/summary.json"
    output_dir: str = "runs/term_probe_seed0"
    seed: int = 0
    text_types: str = "all"
    encoder: str = "graph_fft"
    hidden_dim: int = 64
    batch_size: int = 64
    epochs: int = 200
    patience: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    min_train_positive: int = 5
    position_mask_prob: float = 0.25
    line_dropout_prob: float = 0.10
    transition_weight: float = 0.05
    line_transition_weight: float = 0.0
    final_train: bool = False
    train_hexagrams: int = 48
    val_hexagrams: int = 8
    device: str = "auto"


def sample_order(sample_id: str) -> int:
    prefix = sample_id.split("_", 1)[0]
    return int(prefix) if prefix.isdigit() else -1


def contains_any(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def contains_standalone_jiu(text: str) -> bool:
    return ("咎" in text) and not contains_any(text, ["无咎", "無咎"])


def build_raw_labels(text: str) -> list[float]:
    labels = []
    for key, _, terms in TERM_GROUPS:
        if key == "jiu_any":
            labels.append(1.0 if contains_standalone_jiu(text) else 0.0)
        else:
            labels.append(1.0 if contains_any(text, terms) else 0.0)
    auspicious = contains_any(text, ["吉", "无咎", "無咎", "亨", "孚", "利"])
    adverse_jiu = contains_standalone_jiu(text)
    adverse = contains_any(text, ["凶", "悔", "吝", "厲", "厉", "不利"]) or adverse_jiu
    labels.extend([1.0 if auspicious else 0.0, 1.0 if adverse else 0.0])
    return labels


def raw_term_names() -> list[dict[str, str]]:
    terms = [{"id": key, "label": label} for key, label, _ in TERM_GROUPS]
    terms.extend(
        [
            {"id": "auspicious", "label": "吉利總軸"},
            {"id": "adverse", "label": "凶咎總軸"},
        ]
    )
    return terms


class TermProbeDataset(Dataset):
    def __init__(self, samples_path: str | Path, text_types: str = "all") -> None:
        wanted = None if text_types == "all" else {item.strip() for item in text_types.split(",") if item.strip()}
        rows: list[dict[str, Any]] = []
        with Path(samples_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if wanted is not None and row["text_type"] not in wanted:
                    continue
                rows.append(row)
        if not rows:
            raise ValueError(f"no samples left after text_types={text_types!r}")
        self.rows = rows
        self.labels = torch.tensor([build_raw_labels(row["text"]) for row in rows], dtype=torch.float32)
        self.structure_bits = torch.tensor([row["structure"] for row in rows], dtype=torch.float32)
        self.moving_position = torch.tensor([row["moving_position"] for row in rows], dtype=torch.long)
        self.yao_value = torch.tensor([row["yao_value"] for row in rows], dtype=torch.long)
        self.hexagram_order = torch.tensor([row["hexagram_order"] for row in rows], dtype=torch.long)
        self.sample_id = [str(row["sample_id"]) for row in rows]
        self.text_type = [str(row["text_type"]) for row in rows]
        self.text = [str(row["text"]) for row in rows]
        self.hexagram_key = [str(row["hexagram_key"]) for row in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        moving = self.moving_position[index]
        position_class = moving + 1 if int(moving.item()) >= 0 else torch.tensor(0, dtype=torch.long)
        return {
            "index": torch.tensor(index, dtype=torch.long),
            "structure_bits": self.structure_bits[index],
            "position_class": position_class.long(),
            "moving_position": moving,
            "yao_value": self.yao_value[index],
            "hexagram_order": self.hexagram_order[index],
            "hexagram_key": self.hexagram_key[index],
            "sample_id": self.sample_id[index],
            "text_type": self.text_type[index],
            "text": self.text[index],
            "labels": self.labels[index],
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    tensor_keys = ["index", "structure_bits", "position_class", "moving_position", "yao_value", "hexagram_order", "labels"]
    result = {key: torch.stack([item[key] for item in batch]) for key in tensor_keys}
    for key in ["hexagram_key", "sample_id", "text_type", "text"]:
        result[key] = [item[key] for item in batch]
    return result


def split_by_hexagram(dataset: TermProbeDataset, config: TermProbeConfig) -> tuple[list[int], list[int], list[int]]:
    if config.final_train:
        all_idx = list(range(len(dataset)))
        return all_idx, all_idx, all_idx

    orders = sorted({int(item) for item in dataset.hexagram_order.tolist() if int(item) > 0})
    rng = random.Random(config.seed)
    rng.shuffle(orders)
    train_orders = set(orders[: config.train_hexagrams])
    val_orders = set(orders[config.train_hexagrams : config.train_hexagrams + config.val_hexagrams])
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for index, order in enumerate(dataset.hexagram_order.tolist()):
        order = int(order)
        if order in train_orders:
            train_idx.append(index)
        elif order in val_orders:
            val_idx.append(index)
        else:
            test_idx.append(index)
    return train_idx, val_idx, test_idx


def make_loader(dataset: TermProbeDataset, indices: list[int], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


class TermProbeModel(nn.Module):
    def __init__(self, term_dim: int, hidden_dim: int, encoder: str = "graph_fft") -> None:
        super().__init__()
        if encoder == "graph_fft":
            self.structure_encoder = HexagramGraphEncoder(hidden_dim)
        elif encoder == "graph_no_fft":
            self.structure_encoder = HexagramGraphNoFFTEncoder(hidden_dim)
        elif encoder == "mlp":
            self.structure_encoder = StructureMLPEncoder(hidden_dim)
        else:
            raise ValueError(f"unknown encoder={encoder!r}; expected graph_fft, graph_no_fft, or mlp")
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
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, term_dim)

    def forward(self, structure_bits: torch.Tensor, position_class: torch.Tensor, known_mask: torch.Tensor) -> torch.Tensor:
        position_class = position_class.clamp(min=0, max=7)
        hidden = torch.cat(
            [self.structure_encoder(structure_bits, known_mask), self.position_encoder(self.position_embedding(position_class))],
            dim=-1,
        )
        return self.head(self.trunk(hidden))


class HexagramGraphNoFFTEncoder(nn.Module):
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
        return self.out(hidden.mean(dim=1))


class StructureMLPEncoder(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, structure_bits: torch.Tensor, known_mask: torch.Tensor) -> torch.Tensor:
        bits = structure_bits.float().view(-1, 6)
        known = known_mask.float().view(-1, 6)
        features = torch.cat([bits, 1.0 - bits, known], dim=-1)
        return self.net(features)


def prepare_inputs(
    structure_bits: torch.Tensor,
    position_class: torch.Tensor,
    config: TermProbeConfig,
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


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def filter_terms(
    labels: torch.Tensor,
    train_idx: list[int],
    min_train_positive: int,
) -> tuple[torch.Tensor, list[dict[str, str]], list[int]]:
    train_counts = labels[train_idx].sum(dim=0)
    keep = [index for index, count in enumerate(train_counts.tolist()) if count >= min_train_positive]
    if not keep:
        raise ValueError(f"all term labels filtered by min_train_positive={min_train_positive}")
    terms = raw_term_names()
    return labels[:, keep], [terms[index] for index in keep], keep


def positive_weights(labels: torch.Tensor, train_idx: list[int]) -> torch.Tensor:
    train = labels[train_idx]
    positives = train.sum(dim=0)
    negatives = train.shape[0] - positives
    return (negatives / positives.clamp_min(1.0)).clamp(min=1.0, max=30.0)


def bce_from_probs(probs: torch.Tensor, target: torch.Tensor) -> float:
    probs = probs.clamp(min=1e-6, max=1 - 1e-6)
    bce = -(target * probs.log() + (1.0 - target) * (1.0 - probs).log()).mean()
    return float(bce.detach().cpu())


def prf_from_probs(probs: torch.Tensor, target: torch.Tensor, threshold: float | torch.Tensor = 0.5) -> dict[str, Any]:
    if isinstance(threshold, torch.Tensor):
        cutoff = threshold.to(probs.device, dtype=probs.dtype).view(1, -1)
    else:
        cutoff = torch.tensor(float(threshold), device=probs.device, dtype=probs.dtype)
    pred = probs >= cutoff
    truth = target.bool()
    tp = (pred & truth).sum(dim=0).float()
    fp = (pred & ~truth).sum(dim=0).float()
    fn = (~pred & truth).sum(dim=0).float()
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
    micro_tp = tp.sum()
    micro_fp = fp.sum()
    micro_fn = fn.sum()
    micro_precision = micro_tp / (micro_tp + micro_fp).clamp_min(1.0)
    micro_recall = micro_tp / (micro_tp + micro_fn).clamp_min(1.0)
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall).clamp_min(1e-8)
    return {
        "micro_precision": float(micro_precision.detach().cpu()),
        "micro_recall": float(micro_recall.detach().cpu()),
        "micro_f1": float(micro_f1.detach().cpu()),
        "macro_f1": float(f1.mean().detach().cpu()),
        "per_term_precision": precision.detach().cpu().tolist(),
        "per_term_recall": recall.detach().cpu().tolist(),
        "per_term_f1": f1.detach().cpu().tolist(),
    }


def metrics_from_probs(
    probs: torch.Tensor,
    target: torch.Tensor,
    term_names: list[dict[str, str]],
    threshold: float | torch.Tensor = 0.5,
) -> dict[str, Any]:
    prf = prf_from_probs(probs, target, threshold=threshold)
    support = target.sum(dim=0).detach().cpu().tolist()
    prevalence = target.mean(dim=0).detach().cpu().tolist()
    if isinstance(threshold, torch.Tensor):
        thresholds = threshold.detach().cpu().view(-1).tolist()
    else:
        thresholds = [float(threshold)] * len(term_names)
    per_term = []
    for index, term in enumerate(term_names):
        per_term.append(
            {
                **term,
                "threshold": float(thresholds[index]),
                "support": float(support[index]),
                "prevalence": float(prevalence[index]),
                "precision": prf["per_term_precision"][index],
                "recall": prf["per_term_recall"][index],
                "f1": prf["per_term_f1"][index],
            }
        )
    return {
        "bce": bce_from_probs(probs, target),
        "micro_precision": prf["micro_precision"],
        "micro_recall": prf["micro_recall"],
        "micro_f1": prf["micro_f1"],
        "macro_f1": prf["macro_f1"],
        "pred_positive_rate": float((probs >= 0.5).float().mean().detach().cpu()),
        "target_positive_rate": float(target.mean().detach().cpu()),
        "per_term": per_term,
    }


def calibrated_probs_from_logits(logits: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    # Weighted BCE shifts calibrated logits by log(pos_weight). Subtracting it
    # recovers a better probability scale while preserving the learned ranking.
    correction = pos_weight.detach().cpu().clamp_min(1.0).log().view(1, -1)
    return torch.sigmoid(logits - correction)


def fit_per_term_thresholds(probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    grid = torch.linspace(0.05, 0.95, 19)
    thresholds: list[float] = []
    for term_index in range(probs.shape[1]):
        if float(target[:, term_index].sum()) <= 0:
            thresholds.append(0.5)
            continue
        best_threshold = 0.5
        best_f1 = -1.0
        for cutoff in grid:
            pred = probs[:, term_index] >= cutoff
            truth = target[:, term_index].bool()
            tp = float((pred & truth).sum())
            fp = float((pred & ~truth).sum())
            fn = float((~pred & truth).sum())
            precision = tp / max(1.0, tp + fp)
            recall = tp / max(1.0, tp + fn)
            f1 = 2 * precision * recall / max(1e-8, precision + recall)
            if f1 > best_f1 or (math.isclose(f1, best_f1) and abs(float(cutoff) - 0.5) < abs(best_threshold - 0.5)):
                best_f1 = f1
                best_threshold = float(cutoff)
        thresholds.append(best_threshold)
    return torch.tensor(thresholds, dtype=torch.float32)


@torch.no_grad()
def collect_predictions(
    model: TermProbeModel,
    loader: DataLoader,
    labels: torch.Tensor,
    config: TermProbeConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_rows: list[torch.Tensor] = []
    target_rows: list[torch.Tensor] = []
    for batch in loader:
        batch = move_batch(batch, device)
        structure, position, known = prepare_inputs(batch["structure_bits"], batch["position_class"], config, training=False)
        logits = model(structure, position, known)
        logits_rows.append(logits.detach().cpu())
        target_rows.append(labels[batch["index"].long().detach().cpu()].detach().cpu())
    return torch.cat(logits_rows, dim=0), torch.cat(target_rows, dim=0)


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def mean_baseline_probs(labels: torch.Tensor, train_idx: list[int], eval_idx: list[int]) -> torch.Tensor:
    mean = labels[train_idx].mean(dim=0).clamp(min=1e-4, max=1 - 1e-4)
    return mean.view(1, -1).expand(len(eval_idx), -1).clone()


def position_baseline_probs(dataset: TermProbeDataset, labels: torch.Tensor, train_idx: list[int], eval_idx: list[int]) -> torch.Tensor:
    global_mean = labels[train_idx].mean(dim=0)
    by_position: dict[int, torch.Tensor] = {}
    for position in range(7):
        indices = [index for index in train_idx if int(dataset[index]["position_class"].item()) == position]
        if indices:
            # Laplace smoothing keeps rare labels from becoming impossible.
            by_position[position] = ((labels[indices].sum(dim=0) + 1.0) / (len(indices) + 2.0)).clamp(min=1e-4, max=1 - 1e-4)
        else:
            by_position[position] = global_mean.clamp(min=1e-4, max=1 - 1e-4)
    rows = []
    for index in eval_idx:
        position = int(dataset[index]["position_class"].item())
        rows.append(by_position[position])
    return torch.stack(rows, dim=0)


def build_gua_label_map(
    dataset: TermProbeDataset,
    labels: torch.Tensor,
    allowed_indices: set[int],
) -> dict[str, torch.Tensor]:
    mapping: dict[str, torch.Tensor] = {}
    for index in allowed_indices:
        if dataset.text_type[index] == "gua_ci":
            mapping[dataset.hexagram_key[index]] = labels[index]
    return mapping


def build_line_label_map(
    dataset: TermProbeDataset,
    labels: torch.Tensor,
    allowed_indices: set[int],
) -> dict[tuple[str, int], torch.Tensor]:
    mapping: dict[tuple[str, int], torch.Tensor] = {}
    for index in allowed_indices:
        position = int(dataset.moving_position[index].item())
        if dataset.text_type[index] == "yao_ci" and position >= 0:
            mapping[(dataset.hexagram_key[index], position)] = labels[index]
    return mapping


def transition_delta_loss(
    model: TermProbeModel,
    batch: dict[str, Any],
    dataset: TermProbeDataset,
    gua_labels: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    source_bits: list[list[int]] = []
    changed_bits: list[list[int]] = []
    target_delta: list[torch.Tensor] = []
    for sample_index, moving_position in zip(batch["index"].detach().cpu().tolist(), batch["moving_position"].detach().cpu().tolist()):
        moving_position = int(moving_position)
        if moving_position < 0:
            continue
        key = dataset.hexagram_key[sample_index]
        changed = changed_key(key, moving_position)
        if key not in gua_labels or changed not in gua_labels:
            continue
        source_bits.append(key_to_bits(key))
        changed_bits.append(key_to_bits(changed))
        target_delta.append(gua_labels[changed] - gua_labels[key])
    if not source_bits:
        return batch["labels"].new_tensor(0.0), 0
    source = torch.tensor(source_bits, dtype=torch.float32, device=device)
    changed = torch.tensor(changed_bits, dtype=torch.float32, device=device)
    pos = torch.zeros(len(source_bits), dtype=torch.long, device=device)
    known = torch.ones_like(source)
    source_prob = torch.sigmoid(model(source, pos, known))
    changed_prob = torch.sigmoid(model(changed, pos, known))
    delta = torch.stack(target_delta).to(device)
    return F.mse_loss(changed_prob - source_prob, delta), len(source_bits)


def line_transition_loss(
    model: TermProbeModel,
    batch: dict[str, Any],
    dataset: TermProbeDataset,
    line_labels: dict[tuple[str, int], torch.Tensor],
    pos_weight: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    changed_bits: list[list[int]] = []
    position_classes: list[int] = []
    targets: list[torch.Tensor] = []
    for sample_index, moving_position in zip(batch["index"].detach().cpu().tolist(), batch["moving_position"].detach().cpu().tolist()):
        moving_position = int(moving_position)
        if moving_position < 0:
            continue
        source_key = dataset.hexagram_key[sample_index]
        changed = changed_key(source_key, moving_position)
        target = line_labels.get((changed, moving_position))
        if target is None:
            continue
        changed_bits.append(key_to_bits(changed))
        position_classes.append(moving_position + 1)
        targets.append(target)
    if not changed_bits:
        return batch["labels"].new_tensor(0.0), 0
    changed_tensor = torch.tensor(changed_bits, dtype=torch.float32, device=device)
    position_tensor = torch.tensor(position_classes, dtype=torch.long, device=device)
    known = torch.ones_like(changed_tensor)
    target_tensor = torch.stack(targets).to(device)
    logits = model(changed_tensor, position_tensor, known)
    return F.binary_cross_entropy_with_logits(logits, target_tensor, pos_weight=pos_weight), len(changed_bits)


def train_one(config: TermProbeConfig) -> dict[str, Any]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = TermProbeDataset(config.samples, text_types=config.text_types)
    train_idx, val_idx, test_idx = split_by_hexagram(dataset, config)
    labels, term_names, kept_term_indices = filter_terms(dataset.labels, train_idx, config.min_train_positive)
    dataset.labels = labels
    pos_weight = positive_weights(labels, train_idx).to(device)
    train_gua_labels = build_gua_label_map(dataset, labels, set(train_idx))
    train_line_labels = build_line_label_map(dataset, labels, set(train_idx))

    train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=True)
    eval_train_loader = make_loader(dataset, train_idx, config.batch_size, shuffle=False)
    val_loader = make_loader(dataset, val_idx, config.batch_size, shuffle=False)
    test_loader = make_loader(dataset, test_idx, config.batch_size, shuffle=False)

    model = TermProbeModel(term_dim=labels.shape[1], hidden_dim=config.hidden_dim, encoder=config.encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    best_val = math.inf
    best_epoch = -1
    bad_epochs = 0
    history: list[dict[str, float | int]] = []
    best_path = output_dir / "best_term_probe.pt"

    for epoch in range(1, config.epochs + 1):
        model.train()
        rows: list[dict[str, float]] = []
        for batch in train_loader:
            batch = move_batch(batch, device)
            target = labels[batch["index"].long().detach().cpu()].to(device)
            structure, position, known = prepare_inputs(batch["structure_bits"], batch["position_class"], config, training=True)
            logits = model(structure, position, known)
            bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
            transition, transition_count = transition_delta_loss(model, batch, dataset, train_gua_labels, device)
            line_transition, line_transition_count = line_transition_loss(
                model, batch, dataset, train_line_labels, pos_weight, device
            )
            loss = bce + config.transition_weight * transition + config.line_transition_weight * line_transition
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            rows.append(
                {
                    "loss": float(loss.detach().cpu()),
                    "bce": float(bce.detach().cpu()),
                    "transition": float(transition.detach().cpu()),
                    "transition_count": float(transition_count),
                    "line_transition": float(line_transition.detach().cpu()),
                    "line_transition_count": float(line_transition_count),
                }
            )
        train_metrics = average(rows)
        val_logits, val_target = collect_predictions(model, val_loader, labels, config, device)
        val_metrics = metrics_from_probs(torch.sigmoid(val_logits), val_target, term_names)
        calibrated_val_metrics = metrics_from_probs(calibrated_probs_from_logits(val_logits, pos_weight), val_target, term_names)
        history.append(
            {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                "val_bce": val_metrics["bce"],
                "val_calibrated_bce": calibrated_val_metrics["bce"],
                "val_micro_f1": val_metrics["micro_f1"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_calibrated_micro_f1": calibrated_val_metrics["micro_f1"],
                "val_calibrated_macro_f1": calibrated_val_metrics["macro_f1"],
            }
        )
        if calibrated_val_metrics["bce"] < best_val:
            best_val = calibrated_val_metrics["bce"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(config),
                    "term_names": term_names,
                    "kept_term_indices": kept_term_indices,
                    "best_epoch": best_epoch,
                    "splits": {"train": train_idx, "val": val_idx, "test": test_idx},
                },
                best_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    val_logits_for_thresholds, val_target_for_thresholds = collect_predictions(model, val_loader, labels, config, device)
    calibrated_val_probs = calibrated_probs_from_logits(val_logits_for_thresholds, pos_weight)
    tuned_thresholds = fit_per_term_thresholds(calibrated_val_probs, val_target_for_thresholds)

    def eval_split(name: str, loader: DataLoader, indices: list[int]) -> dict[str, Any]:
        logits, target = collect_predictions(model, loader, labels, config, device)
        raw_probs = torch.sigmoid(logits)
        calibrated_probs = calibrated_probs_from_logits(logits, pos_weight)
        model_metrics = metrics_from_probs(raw_probs, target, term_names)
        calibrated_metrics = metrics_from_probs(calibrated_probs, target, term_names)
        threshold_metrics = metrics_from_probs(calibrated_probs, target, term_names, threshold=tuned_thresholds)
        mean_metrics = metrics_from_probs(mean_baseline_probs(labels, train_idx, indices), target, term_names)
        position_metrics = metrics_from_probs(position_baseline_probs(dataset, labels, train_idx, indices), target, term_names)
        return {
            "model": model_metrics,
            "calibrated_model": calibrated_metrics,
            "threshold_model": threshold_metrics,
            "mean_baseline": mean_metrics,
            "position_baseline": position_metrics,
            "deltas": {
                "bce_minus_mean": model_metrics["bce"] - mean_metrics["bce"],
                "bce_minus_position": model_metrics["bce"] - position_metrics["bce"],
                "micro_f1_minus_mean": model_metrics["micro_f1"] - mean_metrics["micro_f1"],
                "micro_f1_minus_position": model_metrics["micro_f1"] - position_metrics["micro_f1"],
                "macro_f1_minus_mean": model_metrics["macro_f1"] - mean_metrics["macro_f1"],
                "macro_f1_minus_position": model_metrics["macro_f1"] - position_metrics["macro_f1"],
                "calibrated_bce_minus_mean": calibrated_metrics["bce"] - mean_metrics["bce"],
                "calibrated_bce_minus_position": calibrated_metrics["bce"] - position_metrics["bce"],
                "calibrated_micro_f1_minus_mean": calibrated_metrics["micro_f1"] - mean_metrics["micro_f1"],
                "calibrated_micro_f1_minus_position": calibrated_metrics["micro_f1"] - position_metrics["micro_f1"],
                "calibrated_macro_f1_minus_mean": calibrated_metrics["macro_f1"] - mean_metrics["macro_f1"],
                "calibrated_macro_f1_minus_position": calibrated_metrics["macro_f1"] - position_metrics["macro_f1"],
                "threshold_micro_f1_minus_mean": threshold_metrics["micro_f1"] - mean_metrics["micro_f1"],
                "threshold_micro_f1_minus_position": threshold_metrics["micro_f1"] - position_metrics["micro_f1"],
                "threshold_macro_f1_minus_mean": threshold_metrics["macro_f1"] - mean_metrics["macro_f1"],
                "threshold_macro_f1_minus_position": threshold_metrics["macro_f1"] - position_metrics["macro_f1"],
            },
        }

    plus_summary = {}
    plus_path = Path(config.plus_summary)
    if plus_path.exists():
        plus_summary = json.loads(plus_path.read_text(encoding="utf-8"))

    summary = {
        "config": asdict(config),
        "best_epoch": best_epoch,
        "terms": term_names,
        "term_train_counts": labels[train_idx].sum(dim=0).detach().cpu().tolist(),
        "pos_weight": pos_weight.detach().cpu().tolist(),
        "tuned_thresholds": tuned_thresholds.detach().cpu().tolist(),
        "splits": {
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "test_samples": len(test_idx),
        },
        "plus_summary": {
            "segments": plus_summary.get("segments"),
            "judgment_terms": plus_summary.get("judgment_terms", {}),
        }
        if plus_summary
        else {},
        "train": eval_split("train", eval_train_loader, train_idx),
        "val": eval_split("val", val_loader, val_idx),
        "test": eval_split("test", test_loader, test_idx),
    }

    (output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "history.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in history),
        encoding="utf-8",
    )
    print(json.dumps(summary["test"]["deltas"], ensure_ascii=False, indent=2))
    return summary


def parse_args() -> TermProbeConfig:
    parser = argparse.ArgumentParser(description="Train low-dimensional Zhouyi judgment-term probes from hexagram structure.")
    parser.add_argument("--samples", default="processed/samples.jsonl")
    parser.add_argument("--plus-summary", default="processed_plus/summary.json")
    parser.add_argument("--output-dir", default="runs/term_probe_seed0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--text-types", default="all", help="all or comma-separated text types such as yao_ci,gua_ci")
    parser.add_argument("--encoder", choices=["graph_fft", "graph_no_fft", "mlp"], default="graph_fft")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-train-positive", type=int, default=5)
    parser.add_argument("--position-mask-prob", type=float, default=0.25)
    parser.add_argument("--line-dropout-prob", type=float, default=0.10)
    parser.add_argument("--transition-weight", type=float, default=0.05)
    parser.add_argument("--line-transition-weight", type=float, default=0.0)
    parser.add_argument("--train-hexagrams", type=int, default=48)
    parser.add_argument("--val-hexagrams", type=int, default=8)
    parser.add_argument("--final-train", action="store_true", help="Train deployment model on all samples; val/test metrics are in-sample.")
    parser.add_argument("--device", default="auto")
    return TermProbeConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    train_one(parse_args())
