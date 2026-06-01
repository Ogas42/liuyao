from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import torch

from gua_graph import changed_key, key_to_bits
from predict_liuyao_numpy import line_text
from train_term_probe import TermProbeModel


EnsembleItem = tuple[torch.nn.Module, list[dict[str, str]], dict[str, int], torch.Tensor, torch.Tensor, str]


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[TermProbeModel, dict[str, Any], list[dict[str, str]], torch.Tensor, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    term_names = checkpoint["term_names"]
    model = TermProbeModel(
        term_dim=len(term_names),
        hidden_dim=int(config.get("hidden_dim", 64)),
        encoder=str(config.get("encoder", "graph_no_fft")),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    metrics_path = checkpoint_path.parent / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        pos_weight = torch.tensor(metrics.get("pos_weight", [1.0] * len(term_names)), dtype=torch.float32)
        thresholds = torch.tensor(metrics.get("tuned_thresholds", [0.5] * len(term_names)), dtype=torch.float32)
    else:
        pos_weight = torch.ones(len(term_names), dtype=torch.float32)
        thresholds = torch.full((len(term_names),), 0.5, dtype=torch.float32)
    return model, config, term_names, pos_weight.to(device), thresholds.to(device)


def load_ensemble(patterns: list[str], device: torch.device) -> tuple[list[EnsembleItem], list[dict[str, str]]]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(path) for path in glob.glob(pattern))
    paths = sorted(set(paths))
    if not paths:
        raise FileNotFoundError(f"no checkpoints matched: {patterns}")

    ensemble: list[EnsembleItem] = []
    term_labels: dict[str, str] = {}
    for path in paths:
        model, _, term_names, pos_weight, thresholds = load_model(path, device)
        term_map = {term["id"]: index for index, term in enumerate(term_names)}
        for term in term_names:
            term_labels.setdefault(term["id"], term["label"])
        ensemble.append((model, term_names, term_map, pos_weight, thresholds, str(path)))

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


@torch.no_grad()
def ensemble_predict(
    ensemble: list[EnsembleItem],
    union_terms: list[dict[str, str]],
    key: str,
    position_class: int,
    device: torch.device,
    threshold_overrides: dict[str, float] | None = None,
) -> dict[str, torch.Tensor]:
    bits = torch.tensor([key_to_bits(key)], dtype=torch.float32, device=device)
    known = torch.ones_like(bits)
    position = torch.tensor([position_class], dtype=torch.long, device=device)
    term_ids = [term["id"] for term in union_terms]
    probs_by_term: dict[str, list[float]] = {term_id: [] for term_id in term_ids}
    thresholds_by_term: dict[str, list[float]] = {term_id: [] for term_id in term_ids}
    votes_by_term: dict[str, list[float]] = {term_id: [] for term_id in term_ids}
    for model, _, term_map, pos_weight, threshold, _ in ensemble:
        logits = model(bits, position, known).squeeze(0)
        prob = torch.sigmoid(logits - pos_weight.clamp_min(1.0).log())
        for term_id in term_ids:
            index = term_map.get(term_id)
            if index is None:
                continue
            value = float(prob[index].detach().cpu())
            cutoff = float(threshold[index].detach().cpu())
            probs_by_term[term_id].append(value)
            thresholds_by_term[term_id].append(cutoff)
            votes_by_term[term_id].append(1.0 if value >= cutoff else 0.0)

    means: list[float] = []
    stds: list[float] = []
    threshold_means: list[float] = []
    vote_rates: list[float] = []
    counts: list[float] = []
    for term_id in term_ids:
        values = torch.tensor(probs_by_term[term_id], dtype=torch.float32)
        override = None if threshold_overrides is None else threshold_overrides.get(term_id)
        if override is None:
            cutoffs = torch.tensor(thresholds_by_term[term_id], dtype=torch.float32)
            votes = torch.tensor(votes_by_term[term_id], dtype=torch.float32)
        else:
            cutoffs = torch.full((len(probs_by_term[term_id]),), float(override), dtype=torch.float32)
            votes = (values >= float(override)).float()
        means.append(float(values.mean()) if values.numel() else 0.0)
        stds.append(float(values.std(unbiased=False)) if values.numel() else 0.0)
        threshold_means.append(float(cutoffs.mean()) if cutoffs.numel() else 0.5)
        vote_rates.append(float(votes.mean()) if votes.numel() else 0.0)
        counts.append(float(values.numel()))
    return {
        "prob": torch.tensor(means),
        "prob_std": torch.tensor(stds),
        "threshold": torch.tensor(threshold_means),
        "vote_rate": torch.tensor(vote_rates),
        "model_count": torch.tensor(counts),
    }


def rows(pred: dict[str, torch.Tensor], term_names: list[dict[str, str]], top_n: int) -> list[dict[str, Any]]:
    order = torch.argsort(pred["prob"], descending=True).tolist()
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
    device: torch.device,
    top_n: int,
    threshold_overrides: dict[str, float] | None = None,
    threshold_profile: str = "f1",
) -> dict[str, Any]:
    source = by_key[key]
    source_pred = ensemble_predict(ensemble, union_terms, key, 0, device, threshold_overrides)
    report: dict[str, Any] = {
        "backend": "torch",
        "threshold_source": "override" if threshold_overrides else "checkpoint",
        "threshold_profile": threshold_profile,
        "ensemble": {
            "size": len(ensemble),
            "checkpoints": [item[5] for item in ensemble],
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
        pred = ensemble_predict(ensemble, union_terms, key, position, device, threshold_overrides)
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
        source_line = ensemble_predict(ensemble, union_terms, key, moving_position, device, threshold_overrides)
        target_line = ensemble_predict(ensemble, union_terms, target_key, moving_position, device, threshold_overrides)
        target_gua = ensemble_predict(ensemble, union_terms, target_key, 0, device, threshold_overrides)
        delta = target_line["prob"] - source_line["prob"]
        order = torch.argsort(delta.abs(), descending=True).tolist()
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
