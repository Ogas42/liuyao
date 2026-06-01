from __future__ import annotations

import argparse
import glob
import io
import json
import math
import pickle
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gua_graph import changed_key, key_to_bits, load_hexagrams


TensorMap = dict[str, np.ndarray]


@dataclass
class StorageRef:
    storage_type: str
    key: str
    location: str
    size: int


@dataclass
class TensorRef:
    storage: StorageRef
    offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]
    requires_grad: bool = False
    hooks: Any = None


@dataclass
class NumpyTermProbe:
    weights: TensorMap
    config: dict[str, Any]
    term_names: list[dict[str, str]]
    pos_weight: np.ndarray
    thresholds: np.ndarray
    checkpoint_path: str

    @property
    def encoder(self) -> str:
        return str(self.config.get("encoder", "graph_no_fft"))


EnsembleItem = tuple[NumpyTermProbe, dict[str, int], str]
DEFAULT_THRESHOLD_PATH = Path("runs/ensemble_thresholds/cv_best_oof_thresholds.json")
THRESHOLD_PROFILES = ("f1", "balanced", "precision", "checkpoint")


def _rebuild_tensor_v2(
    storage: StorageRef,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    backward_hooks: Any,
) -> TensorRef:
    return TensorRef(storage, int(storage_offset), tuple(size), tuple(stride), bool(requires_grad), backward_hooks)


def _rebuild_tensor(
    storage: StorageRef,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
) -> TensorRef:
    return TensorRef(storage, int(storage_offset), tuple(size), tuple(stride))


def _rebuild_parameter(data: Any, requires_grad: bool, backward_hooks: Any) -> Any:
    return data


class _TorchCheckpointUnpickler(pickle.Unpickler):
    def persistent_load(self, pid: Any) -> StorageRef:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError(f"unsupported persistent id: {pid!r}")
        return StorageRef(str(pid[1]), str(pid[2]), str(pid[3]), int(pid[4]))

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_tensor":
            return _rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "torch" and name.endswith("Storage"):
            return name
        raise pickle.UnpicklingError(f"unsupported pickle global: {module}.{name}")


def _checkpoint_root(names: list[str]) -> str:
    for name in names:
        if name.endswith("/data.pkl"):
            return name.rsplit("/", 1)[0]
    raise ValueError("checkpoint archive is missing data.pkl")


def _storage_dtype(storage_type: str) -> np.dtype:
    clean = storage_type.split(".")[-1]
    mapping = {
        "FloatStorage": np.dtype("<f4"),
        "DoubleStorage": np.dtype("<f8"),
        "HalfStorage": np.dtype("<f2"),
        "LongStorage": np.dtype("<i8"),
        "IntStorage": np.dtype("<i4"),
        "ShortStorage": np.dtype("<i2"),
        "ByteStorage": np.dtype("u1"),
        "BoolStorage": np.dtype("?"),
    }
    if clean not in mapping:
        raise ValueError(f"unsupported tensor storage type: {storage_type}")
    return mapping[clean]


def _tensor_from_ref(zip_file: zipfile.ZipFile, root: str, ref: TensorRef) -> np.ndarray:
    dtype = _storage_dtype(ref.storage.storage_type)
    raw = zip_file.read(f"{root}/data/{ref.storage.key}")
    storage = np.frombuffer(raw, dtype=dtype, count=ref.storage.size)
    if not ref.size:
        return np.array(storage[ref.offset], dtype=dtype)
    byte_strides = tuple(stride * dtype.itemsize for stride in ref.stride)
    view = np.lib.stride_tricks.as_strided(storage[ref.offset :], shape=ref.size, strides=byte_strides)
    return np.array(view, copy=True)


def _materialize_tensors(obj: Any, zip_file: zipfile.ZipFile, root: str) -> Any:
    if isinstance(obj, TensorRef):
        return _tensor_from_ref(zip_file, root, obj)
    if isinstance(obj, OrderedDict):
        return OrderedDict((key, _materialize_tensors(value, zip_file, root)) for key, value in obj.items())
    if isinstance(obj, dict):
        return {key: _materialize_tensors(value, zip_file, root) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_materialize_tensors(value, zip_file, root) for value in obj]
    if isinstance(obj, tuple):
        return tuple(_materialize_tensors(value, zip_file, root) for value in obj)
    return obj


def load_torch_checkpoint_without_torch(path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(path)
    with zipfile.ZipFile(checkpoint_path) as zip_file:
        root = _checkpoint_root(zip_file.namelist())
        data = zip_file.read(f"{root}/data.pkl")
        obj = _TorchCheckpointUnpickler(io.BytesIO(data)).load()
        return _materialize_tensors(obj, zip_file, root)


def _load_metrics(checkpoint_path: Path, term_count: int) -> tuple[np.ndarray, np.ndarray]:
    metrics_path = checkpoint_path.parent / "metrics.json"
    if not metrics_path.exists():
        return np.ones(term_count, dtype=np.float32), np.full(term_count, 0.5, dtype=np.float32)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    pos_weight = np.asarray(metrics.get("pos_weight", [1.0] * term_count), dtype=np.float32)
    thresholds = np.asarray(metrics.get("tuned_thresholds", [0.5] * term_count), dtype=np.float32)
    if pos_weight.shape != (term_count,):
        pos_weight = np.ones(term_count, dtype=np.float32)
    if thresholds.shape != (term_count,):
        thresholds = np.full(term_count, 0.5, dtype=np.float32)
    return pos_weight, thresholds


def load_numpy_model(checkpoint_path: str | Path) -> NumpyTermProbe:
    path = Path(checkpoint_path)
    checkpoint = load_torch_checkpoint_without_torch(path)
    term_names = list(checkpoint["term_names"])
    pos_weight, thresholds = _load_metrics(path, len(term_names))
    weights = {str(key): np.asarray(value, dtype=np.float32) for key, value in checkpoint["model_state"].items()}
    return NumpyTermProbe(
        weights=weights,
        config=dict(checkpoint["config"]),
        term_names=term_names,
        pos_weight=pos_weight,
        thresholds=thresholds,
        checkpoint_path=str(path),
    )


def load_records(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[int, str]]:
    records = load_hexagrams(path)
    by_key: dict[str, dict[str, Any]] = {}
    key_by_name: dict[str, str] = {}
    key_by_order: dict[int, str] = {}
    for record in records:
        key = str(record["binary_key"])
        by_key[key] = record
        key_by_name[str(record["hexagram_name"])] = key
        key_by_order[int(record["order"])] = key
    return by_key, key_by_name, key_by_order


def resolve_key(args: argparse.Namespace, key_by_name: dict[str, str], key_by_order: dict[int, str]) -> str:
    if getattr(args, "hexagram_key", None):
        key_to_bits(args.hexagram_key)
        return args.hexagram_key
    if getattr(args, "hexagram_name", None):
        if args.hexagram_name not in key_by_name:
            raise KeyError(f"unknown hexagram name: {args.hexagram_name}")
        return key_by_name[args.hexagram_name]
    if getattr(args, "hexagram_order", None) is not None:
        if args.hexagram_order not in key_by_order:
            raise KeyError(f"unknown hexagram order: {args.hexagram_order}")
        return key_by_order[args.hexagram_order]
    raise ValueError("provide --hexagram-key, --hexagram-name, or --hexagram-order")


def line_text(record: dict[str, Any], position: int) -> dict[str, Any]:
    for item in record.get("yao_ci", []):
        if int(item.get("position", -1)) == position:
            return item
    return {}


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.matmul(x, weight.T) + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    erf = np.vectorize(math.erf, otypes=[np.float64])
    return (0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))).astype(np.float32)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps) * weight + bias).astype(np.float32)


def _linear_gelu_layernorm(x: np.ndarray, weights: TensorMap, prefix: str) -> np.ndarray:
    x = _linear(x, weights[f"{prefix}.0.weight"], weights[f"{prefix}.0.bias"])
    x = _gelu(x)
    return _layer_norm(x, weights[f"{prefix}.2.weight"], weights[f"{prefix}.2.bias"])


def _adjacency() -> np.ndarray:
    adjacency = np.eye(6, dtype=np.float32)
    for left, right in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]:
        adjacency[left, right] = 1.0
        adjacency[right, left] = 1.0
    return adjacency / adjacency.sum(axis=1, keepdims=True)


def _graph_features(structure_bits: np.ndarray, known_mask: np.ndarray) -> np.ndarray:
    bits = structure_bits.astype(np.float32).reshape(-1, 6, 1)
    known = known_mask.astype(np.float32).reshape(-1, 6, 1)
    batch = bits.shape[0]
    position = np.linspace(0.0, 1.0, 6, dtype=np.float32).reshape(1, 6, 1)
    upper_mask = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.float32).reshape(1, 6, 1)
    central_mask = np.asarray([0, 1, 1, 1, 1, 0], dtype=np.float32).reshape(1, 6, 1)
    return np.concatenate(
        [
            bits,
            1.0 - bits,
            known,
            np.broadcast_to(position, (batch, 6, 1)),
            np.broadcast_to(upper_mask, (batch, 6, 1)),
            np.broadcast_to(central_mask, (batch, 6, 1)),
        ],
        axis=-1,
    )


def _graph_no_fft_encoder(model: NumpyTermProbe, structure_bits: np.ndarray, known_mask: np.ndarray) -> np.ndarray:
    weights = model.weights
    node_features = _graph_features(structure_bits, known_mask)
    hidden = _linear(node_features, weights["structure_encoder.node_proj.weight"], weights["structure_encoder.node_proj.bias"])
    neighbors = np.einsum("ij,bjh->bih", _adjacency(), hidden).astype(np.float32)
    hidden = _gelu(
        _linear(hidden, weights["structure_encoder.self_proj.weight"], weights["structure_encoder.self_proj.bias"])
        + _linear(neighbors, weights["structure_encoder.neighbor_proj.weight"], weights["structure_encoder.neighbor_proj.bias"])
    )
    pooled = hidden.mean(axis=1)
    pooled = _layer_norm(pooled, weights["structure_encoder.out.0.weight"], weights["structure_encoder.out.0.bias"])
    pooled = _linear(pooled, weights["structure_encoder.out.1.weight"], weights["structure_encoder.out.1.bias"])
    pooled = _gelu(pooled)
    return _layer_norm(pooled, weights["structure_encoder.out.3.weight"], weights["structure_encoder.out.3.bias"])


def _graph_fft_encoder(model: NumpyTermProbe, structure_bits: np.ndarray, known_mask: np.ndarray) -> np.ndarray:
    weights = model.weights
    graph_hidden = _graph_no_fft_encoder(model, structure_bits, known_mask)
    bits = structure_bits.astype(np.float32).reshape(-1, 6)
    known = known_mask.astype(np.float32).reshape(-1, 6)
    signal = (bits * 2.0 - 1.0) * known
    spectrum = np.fft.rfft(signal, n=6, axis=-1, norm="ortho")
    fft_features = np.concatenate([spectrum.real, spectrum.imag], axis=-1).astype(np.float32)
    fft_hidden = _linear_gelu_layernorm(fft_features, weights, "structure_encoder.fft_proj")
    return _layer_norm(graph_hidden + fft_hidden, weights["structure_encoder.combine.weight"], weights["structure_encoder.combine.bias"])


def _mlp_encoder(model: NumpyTermProbe, structure_bits: np.ndarray, known_mask: np.ndarray) -> np.ndarray:
    weights = model.weights
    bits = structure_bits.astype(np.float32).reshape(-1, 6)
    known = known_mask.astype(np.float32).reshape(-1, 6)
    hidden = np.concatenate([bits, 1.0 - bits, known], axis=-1)
    hidden = _linear(hidden, weights["structure_encoder.net.0.weight"], weights["structure_encoder.net.0.bias"])
    hidden = _gelu(hidden)
    hidden = _layer_norm(hidden, weights["structure_encoder.net.2.weight"], weights["structure_encoder.net.2.bias"])
    hidden = _linear(hidden, weights["structure_encoder.net.3.weight"], weights["structure_encoder.net.3.bias"])
    hidden = _gelu(hidden)
    return _layer_norm(hidden, weights["structure_encoder.net.5.weight"], weights["structure_encoder.net.5.bias"])


def _structure_encoder(model: NumpyTermProbe, structure_bits: np.ndarray, known_mask: np.ndarray) -> np.ndarray:
    if model.encoder == "graph_no_fft":
        return _graph_no_fft_encoder(model, structure_bits, known_mask)
    if model.encoder == "graph_fft":
        return _graph_fft_encoder(model, structure_bits, known_mask)
    if model.encoder == "mlp":
        return _mlp_encoder(model, structure_bits, known_mask)
    raise ValueError(f"unsupported encoder in numpy backend: {model.encoder}")


def logits(model: NumpyTermProbe, structure_bits: np.ndarray, position_class: np.ndarray, known_mask: np.ndarray) -> np.ndarray:
    weights = model.weights
    positions = np.clip(position_class.astype(np.int64), 0, 7)
    structure_hidden = _structure_encoder(model, structure_bits, known_mask)
    position_embedding = weights["position_embedding.weight"][positions]
    position_hidden = _linear_gelu_layernorm(position_embedding, weights, "position_encoder")
    hidden = np.concatenate([structure_hidden, position_hidden], axis=-1)
    hidden = _linear(hidden, weights["trunk.0.weight"], weights["trunk.0.bias"])
    hidden = _gelu(hidden)
    hidden = _layer_norm(hidden, weights["trunk.2.weight"], weights["trunk.2.bias"])
    hidden = _linear(hidden, weights["trunk.3.weight"], weights["trunk.3.bias"])
    hidden = _gelu(hidden)
    hidden = _layer_norm(hidden, weights["trunk.5.weight"], weights["trunk.5.bias"])
    return _linear(hidden, weights["head.weight"], weights["head.bias"])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def predict_terms(model: NumpyTermProbe, key: str, position_class: int) -> dict[str, np.ndarray]:
    bits = np.asarray([key_to_bits(key)], dtype=np.float32)
    known = np.ones_like(bits, dtype=np.float32)
    position = np.asarray([position_class], dtype=np.int64)
    raw_logits = logits(model, bits, position, known).reshape(-1)
    raw = _sigmoid(raw_logits)
    calibrated = _sigmoid(raw_logits - np.log(np.maximum(model.pos_weight, 1.0)))
    active = calibrated >= model.thresholds
    return {"raw": raw, "calibrated": calibrated, "active": active, "thresholds": model.thresholds}


def load_ensemble(patterns: list[str]) -> tuple[list[EnsembleItem], list[dict[str, str]]]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(path) for path in glob.glob(pattern))
    paths = sorted(set(paths))
    if not paths:
        raise FileNotFoundError(f"no checkpoints matched: {patterns}")

    ensemble: list[EnsembleItem] = []
    term_labels: dict[str, str] = {}
    for path in paths:
        model = load_numpy_model(path)
        term_map = {term["id"]: index for index, term in enumerate(model.term_names)}
        for term in model.term_names:
            term_labels.setdefault(term["id"], term["label"])
        ensemble.append((model, term_map, str(path)))

    preferred = [
        "ji",
        "xiong",
        "hui",
        "lin",
        "wu_jiu",
        "jiu_any",
        "li",
        "bu_li",
        "zhen",
        "li_zhen",
        "li_strict",
        "fu",
        "zheng",
        "heng",
        "auspicious",
        "adverse",
    ]
    ordered_ids = [term_id for term_id in preferred if term_id in term_labels]
    ordered_ids.extend(sorted(term_id for term_id in term_labels if term_id not in set(ordered_ids)))
    union_terms = [{"id": term_id, "label": term_labels[term_id]} for term_id in ordered_ids]
    return ensemble, union_terms


def load_threshold_overrides(path: str | Path | None, profile: str = "f1") -> dict[str, float]:
    if profile == "checkpoint" or path is None:
        return {}
    if profile not in THRESHOLD_PROFILES:
        raise ValueError(f"unknown threshold profile: {profile}")
    threshold_path = Path(path)
    if not threshold_path.exists():
        return {}
    data = json.loads(threshold_path.read_text(encoding="utf-8"))
    if profile == "f1":
        raw = data.get("profiles", {}).get("f1", {}).get("thresholds_by_id", data.get("thresholds_by_id", {}))
    else:
        raw = data.get("profiles", {}).get(profile, {}).get("thresholds_by_id", {})
    return {str(term_id): float(value) for term_id, value in raw.items()}


def ensemble_predict(
    ensemble: list[EnsembleItem],
    union_terms: list[dict[str, str]],
    key: str,
    position_class: int,
    threshold_overrides: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    term_ids = [term["id"] for term in union_terms]
    probs_by_term: dict[str, list[float]] = {term_id: [] for term_id in term_ids}
    thresholds_by_term: dict[str, list[float]] = {term_id: [] for term_id in term_ids}
    votes_by_term: dict[str, list[float]] = {term_id: [] for term_id in term_ids}
    for model, term_map, _ in ensemble:
        pred = predict_terms(model, key, position_class)
        for term_id in term_ids:
            index = term_map.get(term_id)
            if index is None:
                continue
            value = float(pred["calibrated"][index])
            cutoff = float(pred["thresholds"][index])
            probs_by_term[term_id].append(value)
            thresholds_by_term[term_id].append(cutoff)
            votes_by_term[term_id].append(1.0 if value >= cutoff else 0.0)

    means: list[float] = []
    stds: list[float] = []
    threshold_means: list[float] = []
    vote_rates: list[float] = []
    counts: list[float] = []
    for term_id in term_ids:
        values = np.asarray(probs_by_term[term_id], dtype=np.float32)
        override = None if threshold_overrides is None else threshold_overrides.get(term_id)
        if override is None:
            cutoffs = np.asarray(thresholds_by_term[term_id], dtype=np.float32)
            votes = np.asarray(votes_by_term[term_id], dtype=np.float32)
        else:
            cutoffs = np.full(len(probs_by_term[term_id]), float(override), dtype=np.float32)
            votes = (values >= float(override)).astype(np.float32)
        means.append(float(values.mean()) if values.size else 0.0)
        stds.append(float(values.std()) if values.size else 0.0)
        threshold_means.append(float(cutoffs.mean()) if cutoffs.size else 0.5)
        vote_rates.append(float(votes.mean()) if votes.size else 0.0)
        counts.append(float(values.size))
    return {
        "prob": np.asarray(means, dtype=np.float32),
        "prob_std": np.asarray(stds, dtype=np.float32),
        "threshold": np.asarray(threshold_means, dtype=np.float32),
        "vote_rate": np.asarray(vote_rates, dtype=np.float32),
        "model_count": np.asarray(counts, dtype=np.float32),
    }


def rows(pred: dict[str, np.ndarray], term_names: list[dict[str, str]], top_n: int) -> list[dict[str, Any]]:
    order = np.argsort(-pred["prob"]).tolist()
    result: list[dict[str, Any]] = []
    for index in order[:top_n]:
        result.append(
            {
                "id": term_names[index]["id"],
                "label": term_names[index]["label"],
                "prob": round(float(pred["prob"][index]), 4),
                "std": round(float(pred["prob_std"][index]), 4),
                "threshold": round(float(pred["threshold"][index]), 4),
                "vote_rate": round(float(pred["vote_rate"][index]), 3),
                "model_count": int(pred["model_count"][index]),
                "active": bool(pred["vote_rate"][index] >= 0.5),
            }
        )
    return result


def build_report(
    by_key: dict[str, dict[str, Any]],
    ensemble: list[EnsembleItem],
    union_terms: list[dict[str, str]],
    key: str,
    moving_position: int | None,
    top_n: int,
    threshold_overrides: dict[str, float] | None = None,
    threshold_profile: str = "f1",
) -> dict[str, Any]:
    source = by_key[key]
    source_pred = ensemble_predict(ensemble, union_terms, key, 0, threshold_overrides)
    report: dict[str, Any] = {
        "backend": "numpy",
        "threshold_source": "override" if threshold_overrides else "checkpoint",
        "threshold_profile": threshold_profile,
        "ensemble": {
            "size": len(ensemble),
            "checkpoints": [item[2] for item in ensemble],
        },
        "source": {
            "key": key,
            "order": source.get("order"),
            "name": source.get("hexagram_name"),
            "structure": source.get("structure"),
            "gua_ci": source.get("gua_ci", ""),
            "top_terms": rows(source_pred, union_terms, top_n),
        },
        "lines": [],
    }
    for position in range(1, 7):
        yao = line_text(source, position - 1)
        pred = ensemble_predict(ensemble, union_terms, key, position, threshold_overrides)
        report["lines"].append(
            {
                "position": position,
                "label": yao.get("label"),
                "value": yao.get("value"),
                "text": yao.get("text", ""),
                "top_terms": rows(pred, union_terms, top_n),
            }
        )

    if moving_position is not None:
        zero_based = moving_position - 1
        target_key = changed_key(key, zero_based)
        target = by_key[target_key]
        source_line = ensemble_predict(ensemble, union_terms, key, moving_position, threshold_overrides)
        target_line = ensemble_predict(ensemble, union_terms, target_key, moving_position, threshold_overrides)
        target_gua = ensemble_predict(ensemble, union_terms, target_key, 0, threshold_overrides)
        delta = target_line["prob"] - source_line["prob"]
        order = np.argsort(-np.abs(delta)).tolist()
        report["transition"] = {
            "moving_position": moving_position,
            "source_line_label": line_text(source, zero_based).get("label"),
            "target_key": target_key,
            "target_order": target.get("order"),
            "target_name": target.get("hexagram_name"),
            "target_structure": target.get("structure"),
            "target_gua_ci": target.get("gua_ci", ""),
            "target_gua_top_terms": rows(target_gua, union_terms, top_n),
            "target_same_position_text": line_text(target, zero_based).get("text", ""),
            "target_same_position_top_terms": rows(target_line, union_terms, top_n),
            "largest_term_deltas": [
                {
                    "id": union_terms[index]["id"],
                    "label": union_terms[index]["label"],
                    "delta": round(float(delta[index]), 4),
                    "source_prob": round(float(source_line["prob"][index]), 4),
                    "target_prob": round(float(target_line["prob"][index]), 4),
                }
                for index in order[:top_n]
            ],
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Torch-free NumPy inference for Zhouyi term semantics.")
    parser.add_argument(
        "--checkpoint-glob",
        action="append",
        default=["runs/term_probe_final_dyn_sweep_e260/graph_no_fft_s*/best_term_probe.pt"],
        help="Glob pattern for checkpoints. Can be repeated.",
    )
    parser.add_argument("--hexagrams", type=Path, default=Path("processed/hexagrams_by_order.json"))
    parser.add_argument("--hexagram-key")
    parser.add_argument("--hexagram-name")
    parser.add_argument("--hexagram-order", type=int)
    parser.add_argument("--moving-position", type=int)
    parser.add_argument("--top-n", type=int, default=6)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLD_PATH)
    parser.add_argument("--threshold-profile", choices=THRESHOLD_PROFILES, default="f1")
    args = parser.parse_args()

    if args.moving_position is not None and not 1 <= args.moving_position <= 6:
        raise ValueError("--moving-position must be in 1..6")
    by_key, key_by_name, key_by_order = load_records(args.hexagrams)
    key = resolve_key(args, key_by_name, key_by_order)
    ensemble, union_terms = load_ensemble(args.checkpoint_glob)
    threshold_overrides = load_threshold_overrides(args.thresholds, args.threshold_profile)
    report = build_report(
        by_key,
        ensemble,
        union_terms,
        key,
        args.moving_position,
        args.top_n,
        threshold_overrides,
        args.threshold_profile,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
