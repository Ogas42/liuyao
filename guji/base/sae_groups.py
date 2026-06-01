from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from sae_model import SparseAutoencoder


def load_sae_checkpoint(path: str | Path, device: torch.device) -> tuple[SparseAutoencoder, dict[str, Any]]:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "model_state" not in checkpoint:
        raise ValueError(f"invalid SAE checkpoint: {path}")
    model = SparseAutoencoder(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def cluster_decoder_features(
    sae: SparseAutoencoder,
    num_groups: int,
    seed: int = 0,
    iterations: int = 50,
) -> torch.Tensor:
    """Cluster SAE features by decoder-vector cosine geometry.

    Returns a length-F tensor assigning each SAE feature to one group. The
    grouping is deterministic for a seed and deliberately tiny; it is a target
    coarsening step, not another trainable semantic model.
    """
    decoder_columns = sae.decoder.weight.detach().T
    vectors = torch.nn.functional.normalize(decoder_columns, dim=-1)
    feature_dim = vectors.shape[0]
    if num_groups <= 0 or num_groups > feature_dim:
        raise ValueError(f"num_groups must be in 1..{feature_dim}, got {num_groups}")

    generator = torch.Generator(device=vectors.device)
    generator.manual_seed(seed)
    initial = torch.randperm(feature_dim, generator=generator, device=vectors.device)[:num_groups]
    centroids = vectors[initial].clone()

    assignments = torch.zeros(feature_dim, dtype=torch.long, device=vectors.device)
    for _ in range(iterations):
        scores = vectors @ centroids.T
        new_assignments = scores.argmax(dim=-1)
        if torch.equal(new_assignments, assignments):
            break
        assignments = new_assignments
        for group in range(num_groups):
            mask = assignments == group
            if mask.any():
                centroids[group] = torch.nn.functional.normalize(vectors[mask].mean(dim=0), dim=0)
    return assignments.detach().cpu()


def codes_to_group_codes(codes: torch.Tensor, assignments: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Aggregate fine SAE codes into group codes via max activation."""
    assignments = assignments.to(codes.device)
    group_codes = codes.new_zeros((codes.shape[0], num_groups))
    for group in range(num_groups):
        mask = assignments == group
        if mask.any():
            group_codes[:, group] = codes[:, mask].max(dim=1).values
    return group_codes


def group_sizes(assignments: torch.Tensor, num_groups: int) -> list[int]:
    return [int((assignments == group).sum().item()) for group in range(num_groups)]
