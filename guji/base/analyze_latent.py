from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from yijing_dataset import YijingVAEDataset
except ImportError:
    from .yijing_dataset import YijingVAEDataset


MU_KEYS = ("mu", "z_mu", "latent_mu", "mean", "latent_mean")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Zhouyi VAE latent space.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint.")
    parser.add_argument(
        "--embeddings",
        default=str(Path(__file__).with_name("processed") / "semantic_embeddings.npz"),
        help="Path to semantic_embeddings.npz.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).with_name("analysis_outputs")),
        help="Directory for CSV/JSON analysis outputs.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:0.")
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def fail_gracefully(output_dir: Path, reason: str) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "analysis_status.json", {"status": "skipped", "reason": reason})
    print(f"[analyze_latent] skipped: {reason}", file=sys.stderr)
    return 0


def load_metadata(embedding_path: Path) -> dict[str, np.ndarray]:
    data = np.load(embedding_path, allow_pickle=True)
    required = ("sample_id", "structure", "moving_position", "yao_value", "text_type")
    missing = [key for key in required if key not in data.files]
    if missing:
        raise ValueError(f"Embedding file is missing required fields: {missing}")
    return {key: data[key] for key in required}


def structure_key(structure: np.ndarray) -> str:
    return "".join(str(int(v)) for v in np.asarray(structure).reshape(-1).tolist())


def import_model_class() -> type[nn.Module]:
    try:
        module = importlib.import_module("model_vae")
    except ImportError:
        module = importlib.import_module(".model_vae", package=__package__ or "guji.base")
    return getattr(module, "ZhouyiVAE")


def instantiate_model(model_cls: type[nn.Module], config: Any) -> nn.Module:
    if config is None:
        return model_cls()
    if not isinstance(config, dict):
        return model_cls(config)

    attempts: list[tuple[Any, ...]] = []
    attempts.append(((), config))
    attempts.append(((config,), {}))

    try:
        signature = inspect.signature(model_cls)
        valid_keys = {
            name
            for name, parameter in signature.parameters.items()
            if name != "self"
            and parameter.kind
            in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        }
        if valid_keys:
            filtered = {key: value for key, value in config.items() if key in valid_keys}
            attempts.insert(0, ((), filtered))
    except (TypeError, ValueError):
        pass

    errors: list[str] = []
    for args, kwargs in attempts:
        try:
            return model_cls(*args, **kwargs)
        except TypeError as exc:
            errors.append(str(exc))
    raise TypeError("Could not instantiate ZhouyiVAE from checkpoint config: " + " | ".join(errors))


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dict with fields 'model_state' and 'config'.")
    if "model_state" not in checkpoint:
        raise ValueError("Checkpoint is missing required field 'model_state'.")
    return checkpoint


def load_model_from_checkpoint(checkpoint: dict[str, Any], device: torch.device) -> nn.Module:
    model_cls = import_model_class()
    model = instantiate_model(model_cls, checkpoint.get("config"))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    """Backward-compatible helper for callers that only need the model."""
    return load_model_from_checkpoint(load_checkpoint(checkpoint_path, device), device)


def find_mu(output: Any, batch_size: int) -> torch.Tensor | None:
    if torch.is_tensor(output):
        return output if output.ndim == 2 and output.shape[0] == batch_size else None

    if isinstance(output, dict):
        for key in MU_KEYS:
            value = output.get(key)
            if torch.is_tensor(value) and value.ndim == 2 and value.shape[0] == batch_size:
                return value
        for value in output.values():
            found = find_mu(value, batch_size)
            if found is not None:
                return found
        return None

    for key in MU_KEYS:
        value = getattr(output, key, None)
        if torch.is_tensor(value) and value.ndim == 2 and value.shape[0] == batch_size:
            return value

    if isinstance(output, (tuple, list)):
        if len(output) >= 3 and torch.is_tensor(output[2]):
            candidate = output[2]
            if candidate.ndim == 2 and candidate.shape[0] == batch_size:
                return candidate
        for value in output:
            found = find_mu(value, batch_size)
            if found is not None:
                return found

    return None


def extract_batch_mu(model: nn.Module, batch: dict[str, Any], device: torch.device) -> torch.Tensor:
    structure_bits = batch["structure_bits"].to(device)
    position_class = batch["position_class"].to(device)
    structure = batch["structure"].to(device)
    semantics = batch["semantics"].to(device)
    batch_size = int(structure_bits.shape[0])

    call_attempts = []
    if hasattr(model, "encode_joint"):
        call_attempts.append(lambda: model.encode_joint(structure_bits, position_class, semantics))
    if hasattr(model, "forward_joint"):
        call_attempts.append(lambda: model.forward_joint(structure_bits, position_class, semantics))
    if hasattr(model, "encode"):
        call_attempts.extend(
            [
                lambda: model.encode(structure, semantics),
                lambda: model.encode(batch["input_a_structure"].to(device), batch["input_b_semantics"].to(device)),
                lambda: model.encode(input_a_structure=structure, input_b_semantics=semantics),
                lambda: model.encode(structure=structure, semantics=semantics),
            ]
        )
    if hasattr(model, "encoder"):
        call_attempts.append(lambda: model.encoder(structure, semantics))
    call_attempts.extend(
        [
            lambda: model(structure, semantics),
            lambda: model(batch["input_a_structure"].to(device), batch["input_b_semantics"].to(device)),
            lambda: model(input_a_structure=structure, input_b_semantics=semantics),
            lambda: model(structure=structure, semantics=semantics),
        ]
    )

    errors: list[str] = []
    with torch.no_grad():
        for call in call_attempts:
            try:
                mu = find_mu(call(), batch_size)
                if mu is not None:
                    return mu.detach().cpu()
            except Exception as exc:  # noqa: BLE001 - keep probing alternate model APIs.
                errors.append(f"{type(exc).__name__}: {exc}")
    raise RuntimeError("Could not extract latent mean 'mu' from model. Attempts: " + " | ".join(errors))


def extract_latents(
    model: nn.Module,
    embedding_path: Path,
    batch_size: int,
    device: torch.device,
    checkpoint: dict[str, Any] | None = None,
) -> np.ndarray:
    dataset = YijingVAEDataset(embedding_path, include_moving_position=True)
    if checkpoint is not None and "semantic_mean" in checkpoint and "semantic_std" in checkpoint:
        mean = checkpoint["semantic_mean"].detach().cpu()
        std = checkpoint["semantic_std"].detach().cpu().clamp(min=1e-6)
        dataset.embeddings = (dataset.embeddings - mean) / std
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    chunks = [extract_batch_mu(model, batch, device) for batch in loader]
    return torch.cat(chunks, dim=0).numpy()


def save_latent_csv(path: Path, metadata: dict[str, np.ndarray], latents: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    z_headers = [f"z{i}" for i in range(latents.shape[1])]
    headers = ["sample_id", "text_type", "moving_position", "yao_value", "structure_key", *z_headers]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i, z in enumerate(latents):
            writer.writerow(
                [
                    str(metadata["sample_id"][i]),
                    str(metadata["text_type"][i]),
                    int(metadata["moving_position"][i]),
                    int(metadata["yao_value"][i]),
                    structure_key(metadata["structure"][i]),
                    *[float(v) for v in z],
                ]
            )


def compute_centroid_metrics(metadata: dict[str, np.ndarray], latents: np.ndarray) -> dict[str, Any]:
    positions = np.asarray(metadata["moving_position"], dtype=np.int64)
    text_type = np.asarray(metadata["text_type"]).astype(str)
    mask = (text_type == "yao_ci") & (positions >= 0) & (positions <= 5)

    centroids: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    for pos in range(6):
        pos_latents = latents[mask & (positions == pos)]
        counts[str(pos)] = int(pos_latents.shape[0])
        centroids[str(pos)] = pos_latents.mean(axis=0).astype(float).tolist() if len(pos_latents) else []

    distance_matrix: list[list[float | None]] = []
    for i in range(6):
        row: list[float | None] = []
        for j in range(6):
            if centroids[str(i)] and centroids[str(j)]:
                row.append(float(np.linalg.norm(np.asarray(centroids[str(i)]) - np.asarray(centroids[str(j)]))))
            else:
                row.append(None)
        distance_matrix.append(row)

    return {
        "positions": list(range(6)),
        "counts": counts,
        "centroids": centroids,
        "pairwise_distance": distance_matrix,
    }


def train_position_probe(
    metadata: dict[str, np.ndarray],
    latents: np.ndarray,
    device: torch.device,
    steps: int = 200,
) -> dict[str, Any]:
    positions = np.asarray(metadata["moving_position"], dtype=np.int64)
    text_type = np.asarray(metadata["text_type"]).astype(str)
    mask = (text_type == "yao_ci") & (positions >= 0) & (positions <= 5)
    x_np = latents[mask].astype("float32")
    y_np = positions[mask].astype("int64")
    if len(y_np) == 0:
        return {"accuracy": None, "steps": 0, "num_samples": 0, "reason": "no yao_ci samples"}

    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    y = torch.tensor(y_np, dtype=torch.long, device=device)
    x = (x - x.mean(dim=0, keepdim=True)) / x.std(dim=0, keepdim=True).clamp_min(1e-6)

    generator = torch.Generator(device=device.type)
    generator.manual_seed(20260531)
    probe = nn.Linear(x.shape[1], 6).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=0.05, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(steps):
        indices = torch.randperm(x.shape[0], generator=generator, device=device)
        logits = probe(x[indices])
        loss = loss_fn(logits, y[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        logits = probe(x)
        pred = logits.argmax(dim=1)
        accuracy = (pred == y).float().mean().item()
        final_loss = loss_fn(logits, y).item()

    return {
        "accuracy": float(accuracy),
        "final_loss": float(final_loss),
        "steps": int(steps),
        "num_samples": int(len(y_np)),
        "classes": list(range(6)),
        "note": "Training-set linear probe over yao_ci latent means.",
    }


def compute_trajectory_metrics(metadata: dict[str, np.ndarray], latents: np.ndarray) -> dict[str, Any]:
    sample_ids = np.asarray(metadata["sample_id"]).astype(str)
    positions = np.asarray(metadata["moving_position"], dtype=np.int64)
    text_type = np.asarray(metadata["text_type"]).astype(str)
    result: dict[str, Any] = {}

    for prefix, name in (("01_乾_", "qian"), ("02_坤_", "kun")):
        mask = np.char.startswith(sample_ids, prefix) & (text_type == "yao_ci") & (positions >= 0) & (positions <= 5)
        order = np.argsort(positions[mask])
        selected_latents = latents[mask][order]
        selected_positions = positions[mask][order].astype(int).tolist()
        selected_ids = sample_ids[mask][order].tolist()

        if selected_latents.shape[0] < 2:
            result[name] = {
                "found": False,
                "prefix": prefix,
                "num_points": int(selected_latents.shape[0]),
                "sample_ids": selected_ids,
            }
            continue

        adjacent = np.linalg.norm(np.diff(selected_latents, axis=0), axis=1)
        result[name] = {
            "found": True,
            "prefix": prefix,
            "num_points": int(selected_latents.shape[0]),
            "positions": selected_positions,
            "sample_ids": selected_ids,
            "adjacent_distances": adjacent.astype(float).tolist(),
            "trajectory_length": float(adjacent.sum()),
            "endpoint_distance": float(np.linalg.norm(selected_latents[-1] - selected_latents[0])),
        }

    return result


def main() -> int:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    embedding_path = Path(args.embeddings)
    output_dir = Path(args.output_dir)

    if not embedding_path.exists():
        return fail_gracefully(output_dir, f"embedding file does not exist: {embedding_path}")
    if not checkpoint_path.exists():
        return fail_gracefully(output_dir, f"checkpoint does not exist: {checkpoint_path}")
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        return fail_gracefully(output_dir, f"requested CUDA device is unavailable: {args.device}")

    device = torch.device(args.device)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        metadata = load_metadata(embedding_path)
        checkpoint = load_checkpoint(checkpoint_path, device)
        model = load_model_from_checkpoint(checkpoint, device)
        latents = extract_latents(model, embedding_path, args.batch_size, device, checkpoint)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        return fail_gracefully(output_dir, str(exc))

    if latents.shape[0] != len(metadata["sample_id"]):
        return fail_gracefully(
            output_dir,
            f"latent/sample count mismatch: {latents.shape[0]} vs {len(metadata['sample_id'])}",
        )

    save_latent_csv(output_dir / "latent_samples.csv", metadata, latents)
    write_json(output_dir / "line_position_centroids.json", compute_centroid_metrics(metadata, latents))
    write_json(output_dir / "probe_metrics.json", train_position_probe(metadata, latents, device))
    write_json(output_dir / "trajectory_metrics.json", compute_trajectory_metrics(metadata, latents))
    write_json(
        output_dir / "analysis_status.json",
        {
            "status": "ok",
            "num_samples": int(latents.shape[0]),
            "latent_dim": int(latents.shape[1]),
            "checkpoint": str(checkpoint_path),
            "embeddings": str(embedding_path),
        },
    )
    print(f"[analyze_latent] wrote analysis outputs to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
