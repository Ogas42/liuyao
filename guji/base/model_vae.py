from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ZhouyiVAEConfig:
    semantic_dim: int = 64
    latent_dim: int = 16
    hidden_dim: int = 64
    position_classes: int = 8
    position_output_classes: int = 7
    position_embed_dim: int = 8
    use_graph_structure: bool = True


class LatentParams:
    def __init__(self, mu: torch.Tensor, logvar: torch.Tensor) -> None:
        self.mu = mu
        self.logvar = logvar


class ZhouyiVAE(nn.Module):
    def __init__(self, config: ZhouyiVAEConfig | dict) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = ZhouyiVAEConfig(**config)
        self.config = config
        self.position_embedding = nn.Embedding(config.position_classes, config.position_embed_dim)

        if config.use_graph_structure:
            self.structure_encoder = HexagramGraphEncoder(config.hidden_dim)
        else:
            self.structure_encoder = self._mlp(6, config.hidden_dim, config.hidden_dim)

        self.position_encoder = self._mlp(config.position_embed_dim, config.hidden_dim, config.hidden_dim)
        self.semantic_encoder = self._mlp(config.semantic_dim, config.hidden_dim, config.hidden_dim)
        self.joint_encoder = self._mlp(config.hidden_dim * 3, config.hidden_dim, config.hidden_dim)

        self.structure_mu = nn.Linear(config.hidden_dim, config.latent_dim)
        self.structure_logvar = nn.Linear(config.hidden_dim, config.latent_dim)
        self.position_mu = nn.Linear(config.hidden_dim, config.latent_dim)
        self.position_logvar = nn.Linear(config.hidden_dim, config.latent_dim)
        self.semantic_mu = nn.Linear(config.hidden_dim, config.latent_dim)
        self.semantic_logvar = nn.Linear(config.hidden_dim, config.latent_dim)
        self.joint_mu = nn.Linear(config.hidden_dim, config.latent_dim)
        self.joint_logvar = nn.Linear(config.hidden_dim, config.latent_dim)

        self.semantic_decoder = self._mlp(config.latent_dim, config.hidden_dim, config.semantic_dim)
        self.structure_decoder = self._mlp(config.latent_dim, config.hidden_dim, 6)
        self.position_decoder = self._mlp(config.latent_dim, config.hidden_dim, config.position_output_classes)

    @staticmethod
    def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )

    def config_dict(self) -> dict:
        return asdict(self.config)

    def structure_features(self, structure_bits: torch.Tensor) -> torch.Tensor:
        return self.structure_encoder(structure_bits.float())

    def position_features(self, position_class: torch.Tensor) -> torch.Tensor:
        position_class = position_class.clamp(min=0, max=self.config.position_classes - 1)
        return self.position_encoder(self.position_embedding(position_class))

    def encode_structure(self, structure_bits: torch.Tensor, position_class: torch.Tensor | None = None) -> LatentParams:
        hidden = self.structure_features(structure_bits)
        return LatentParams(self.structure_mu(hidden), self.structure_logvar(hidden))

    def encode_position(self, position_class: torch.Tensor) -> LatentParams:
        hidden = self.position_features(position_class)
        return LatentParams(self.position_mu(hidden), self.position_logvar(hidden))

    def encode_semantics(self, semantics: torch.Tensor) -> LatentParams:
        hidden = self.semantic_encoder(semantics.float())
        return LatentParams(self.semantic_mu(hidden), self.semantic_logvar(hidden))

    def encode_joint(
        self,
        structure_bits: torch.Tensor,
        position_class: torch.Tensor,
        semantics: torch.Tensor,
    ) -> LatentParams:
        features = torch.cat(
            [
                self.structure_features(structure_bits),
                self.position_features(position_class),
                self.semantic_encoder(semantics.float()),
            ],
            dim=-1,
        )
        hidden = self.joint_encoder(features)
        return LatentParams(self.joint_mu(hidden), self.joint_logvar(hidden))

    @staticmethod
    def reparameterize(params: LatentParams) -> torch.Tensor:
        if not torch.is_grad_enabled():
            return params.mu
        std = torch.exp(0.5 * params.logvar)
        eps = torch.randn_like(std)
        return params.mu + eps * std

    def decode_semantics(self, z: torch.Tensor) -> torch.Tensor:
        return self.semantic_decoder(z)

    def decode_structure(self, z: torch.Tensor) -> torch.Tensor:
        return self.structure_decoder(z)

    def decode_position(self, z: torch.Tensor) -> torch.Tensor:
        return self.position_decoder(z)

    def decode_all(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "semantic_recon": self.decode_semantics(z),
            "structure_logits": self.decode_structure(z),
            "position_logits": self.decode_position(z),
        }

    def forward_joint(
        self,
        structure_bits: torch.Tensor,
        position_class: torch.Tensor,
        semantics: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        structure_params = self.encode_structure(structure_bits)
        position_params = self.encode_position(position_class)
        semantic_params = self.encode_semantics(semantics)
        joint_params = self.encode_joint(structure_bits, position_class, semantics)

        z_structure = self.reparameterize(structure_params)
        z_position = self.reparameterize(position_params)
        z_semantic = self.reparameterize(semantic_params)
        z_joint = self.reparameterize(joint_params)
        z = z_structure + z_position + z_semantic + z_joint

        combined_mu = structure_params.mu + position_params.mu + semantic_params.mu + joint_params.mu
        combined_var = (
            structure_params.logvar.exp()
            + position_params.logvar.exp()
            + semantic_params.logvar.exp()
            + joint_params.logvar.exp()
        ).clamp_min(1e-6)
        outputs = self.decode_all(z)
        outputs.update(
            {
                "mu": combined_mu,
                "logvar": combined_var.log(),
                "z": z,
                "structure_mu": structure_params.mu,
                "structure_logvar": structure_params.logvar,
                "position_mu": position_params.mu,
                "position_logvar": position_params.logvar,
                "semantic_mu": semantic_params.mu,
                "semantic_logvar": semantic_params.logvar,
                "joint_mu": joint_params.mu,
                "joint_logvar": joint_params.logvar,
                "structure_semantic_recon": self.decode_semantics(z_structure),
                "position_semantic_recon": self.decode_semantics(z_position),
                "structure_position_logits": self.decode_position(structure_params.mu),
            }
        )
        return outputs

    def forward_structure_only(
        self,
        structure_bits: torch.Tensor,
        position_class: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        params = self.encode_structure(structure_bits)
        outputs = self.decode_all(params.mu)
        outputs.update({"mu": params.mu, "logvar": params.logvar})
        return outputs

    def forward_semantics_only(self, semantics: torch.Tensor) -> dict[str, torch.Tensor]:
        params = self.encode_semantics(semantics)
        outputs = self.decode_all(params.mu)
        outputs.update({"mu": params.mu, "logvar": params.logvar})
        return outputs


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
    return kl.sum(dim=-1).mean()


def cosine_mean(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(prediction, target, dim=-1).mean()


def orthogonal_loss(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left - left.mean(dim=-1, keepdim=True)
    right = right - right.mean(dim=-1, keepdim=True)
    return F.cosine_similarity(left, right, dim=-1).pow(2).mean()


class HexagramGraphEncoder(nn.Module):
    """Small fixed graph encoder over six bottom-to-top yao nodes.

    Edges encode adjacent lines and the three cross-position correspondences
    1<->4, 2<->5, 3<->6. This is intentionally small: it injects a dynamics
    prior without letting the model hide behind a large graph network.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.node_proj = nn.Linear(5, hidden_dim)
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.register_buffer("adjacency", self._build_adjacency(), persistent=False)
        self.register_buffer("position", torch.linspace(0.0, 1.0, 6).view(1, 6, 1), persistent=False)
        self.register_buffer(
            "upper_mask",
            torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.float32).view(1, 6, 1),
            persistent=False,
        )
        self.register_buffer(
            "central_mask",
            torch.tensor([0, 1, 1, 1, 1, 0], dtype=torch.float32).view(1, 6, 1),
            persistent=False,
        )

    @staticmethod
    def _build_adjacency() -> torch.Tensor:
        adjacency = torch.eye(6)
        for left, right in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]:
            adjacency[left, right] = 1.0
            adjacency[right, left] = 1.0
        return adjacency / adjacency.sum(dim=1, keepdim=True)

    def forward(self, structure_bits: torch.Tensor) -> torch.Tensor:
        bits = structure_bits.float().view(-1, 6, 1)
        batch = bits.shape[0]
        node_features = torch.cat(
            [
                bits,
                1.0 - bits,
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
