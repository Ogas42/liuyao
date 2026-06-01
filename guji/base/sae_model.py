from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class SAEConfig:
    input_dim: int = 64
    feature_dim: int = 128
    activation: str = "relu"
    top_k: int = 16


class SparseAutoencoder(nn.Module):
    def __init__(self, config: SAEConfig | dict) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = SAEConfig(**config)
        self.config = config
        self.encoder = nn.Linear(config.input_dim, config.feature_dim)
        self.decoder = nn.Linear(config.feature_dim, config.input_dim)
        self.normalize_decoder()

    def config_dict(self) -> dict:
        return asdict(self.config)

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x.float())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.encode_pre(x)
        if self.config.activation == "relu":
            return torch.relu(pre)
        if self.config.activation == "topk":
            values = torch.relu(pre)
            k = max(1, min(self.config.top_k, values.shape[-1]))
            top_values, top_indices = torch.topk(values, k=k, dim=-1)
            features = torch.zeros_like(values)
            return features.scatter(dim=-1, index=top_indices, src=top_values)
        raise ValueError(f"unknown SAE activation: {self.config.activation}")

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        return self.decoder(features)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encode(x)
        return {"reconstruction": self.decode(features), "features": features}

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        weight = self.decoder.weight
        weight.div_(weight.norm(dim=0, keepdim=True).clamp_min(1e-6))
