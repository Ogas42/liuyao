from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from gua_graph import lower_trigram_key, mutual_hexagram_key, upper_trigram_key
from predict_liuyao_numpy import load_records
from predict_liuyao_torch import load_model
from train_term_probe import resolve_device


PRIMARY_TERMS = ["auspicious", "adverse", "ji", "xiong", "wu_jiu", "hui", "lin", "li", "zhen", "heng"]


@torch.no_grad()
def predict_vec(
    model: torch.nn.Module,
    key: str,
    position_class: int,
    pos_weight: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    bits = torch.tensor([[int(char) for char in key]], dtype=torch.float32, device=device)
    known = torch.ones_like(bits)
    position = torch.tensor([position_class], dtype=torch.long, device=device)
    logits = model(bits, position, known).squeeze(0)
    return torch.sigmoid(logits - pos_weight.clamp_min(1.0).log()).detach().cpu()


def term_index(term_names: list[dict[str, str]]) -> dict[str, int]:
    return {term["id"]: index for index, term in enumerate(term_names)}


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.view(1, -1), b.view(1, -1)).item())


def centered_cosine(a: torch.Tensor, b: torch.Tensor, center: torch.Tensor) -> float:
    return cosine(a - center, b - center)


def mean_vec(vectors: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(vectors).mean(dim=0)


def summarize_vectors(vectors: list[torch.Tensor], ids: dict[str, int]) -> dict[str, float]:
    avg = mean_vec(vectors)
    return {term: round(float(avg[ids[term]]), 4) for term in PRIMARY_TERMS if term in ids}


def line_position_summary(line_predictions: dict[tuple[str, int], torch.Tensor], ids: dict[str, int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for position in range(1, 7):
        vectors = [value for (key, pos), value in line_predictions.items() if pos == position]
        row: dict[str, Any] = {"position": position, "samples": len(vectors)}
        row.update(summarize_vectors(vectors, ids))
        rows.append(row)
    return rows


def transition_summary(
    edges: list[dict[str, Any]],
    line_predictions: dict[tuple[str, int], torch.Tensor],
    gua_predictions: dict[str, torch.Tensor],
    ids: dict[str, int],
    thresholds: torch.Tensor,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    term_tp = term_fp = term_fn = 0.0

    for edge in edges:
        source_key = str(edge["source_key"])
        target_key = str(edge["target_key"])
        pos = int(edge["moving_position"]) + 1
        source_line = line_predictions[(source_key, pos)]
        target_line = line_predictions[(target_key, pos)]
        source_gua = gua_predictions[source_key]
        target_gua = gua_predictions[target_key]
        delta_line = target_line - source_line
        delta_gua = target_gua - source_gua
        pred_active = target_line >= thresholds.cpu()
        labels = edge.get("target_same_position_terms", {})
        for term_id, index in ids.items():
            if term_id not in labels:
                continue
            truth = bool(labels[term_id])
            pred = bool(pred_active[index])
            if pred and truth:
                term_tp += 1
            elif pred and not truth:
                term_fp += 1
            elif (not pred) and truth:
                term_fn += 1

        row: dict[str, Any] = {
            "edge_id": edge["edge_id"],
            "source_key": source_key,
            "source_name": edge["source_name"],
            "target_key": target_key,
            "target_name": edge["target_name"],
            "moving_position": pos,
            "line_stage": edge["line_stage"],
            "direction": edge["direction"],
            "line_delta_l1": round(float(delta_line.abs().sum()), 4),
            "line_delta_l2": round(float(torch.linalg.vector_norm(delta_line)), 4),
            "gua_delta_l1": round(float(delta_gua.abs().sum()), 4),
        }
        for term in PRIMARY_TERMS:
            if term in ids:
                row[f"delta_{term}"] = round(float(delta_line[ids[term]]), 4)
                row[f"target_{term}"] = round(float(target_line[ids[term]]), 4)
        rows.append(row)
        grouped[(str(edge["line_stage"]), str(edge["direction"]))].append(row)

    group_rows = []
    for (stage, direction), items in sorted(grouped.items()):
        group: dict[str, Any] = {
            "line_stage": stage,
            "direction": direction,
            "edges": len(items),
            "line_delta_l1_mean": round(sum(item["line_delta_l1"] for item in items) / len(items), 4),
            "line_delta_l2_mean": round(sum(item["line_delta_l2"] for item in items) / len(items), 4),
        }
        for term in PRIMARY_TERMS:
            key = f"delta_{term}"
            if key in items[0]:
                group[f"{key}_mean"] = round(sum(float(item[key]) for item in items) / len(items), 4)
        group_rows.append(group)

    precision = term_tp / max(1.0, term_tp + term_fp)
    recall = term_tp / max(1.0, term_tp + term_fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    summary = {
        "edges": len(edges),
        "groups": group_rows,
        "target_line_text_label_micro": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
    }
    return rows, summary


def hierarchy_summary(
    keys: list[str],
    gua_predictions: dict[str, torch.Tensor],
    name_by_key: dict[str, str],
) -> dict[str, Any]:
    center = mean_vec([gua_predictions[key] for key in keys])
    rng = random.Random(0)
    shuffled = list(keys)
    rng.shuffle(shuffled)
    random_by_key = dict(zip(keys, shuffled))

    full_vs_parts: list[float] = []
    full_vs_mutual: list[float] = []
    full_vs_random: list[float] = []
    examples: list[dict[str, Any]] = []
    for key in keys:
        lower_key = lower_trigram_key(key) * 2
        upper_key = upper_trigram_key(key) * 2
        mutual_key = mutual_hexagram_key(key)
        parts = (gua_predictions[lower_key] + gua_predictions[upper_key]) / 2.0
        mutual = gua_predictions[mutual_key]
        random_vec = gua_predictions[random_by_key[key]]
        c_parts = centered_cosine(gua_predictions[key], parts, center)
        c_mutual = centered_cosine(gua_predictions[key], mutual, center)
        c_random = centered_cosine(gua_predictions[key], random_vec, center)
        full_vs_parts.append(c_parts)
        full_vs_mutual.append(c_mutual)
        full_vs_random.append(c_random)
        examples.append(
            {
                "key": key,
                "name": name_by_key[key],
                "lower_key": lower_key,
                "lower_name": name_by_key.get(lower_key),
                "upper_key": upper_key,
                "upper_name": name_by_key.get(upper_key),
                "mutual_key": mutual_key,
                "mutual_name": name_by_key.get(mutual_key),
                "centered_cosine_parts": round(c_parts, 4),
                "centered_cosine_mutual": round(c_mutual, 4),
                "centered_cosine_random": round(c_random, 4),
            }
        )

    return {
        "full_vs_lower_upper_mean_centered_cosine": round(sum(full_vs_parts) / len(full_vs_parts), 4),
        "full_vs_mutual_centered_cosine": round(sum(full_vs_mutual) / len(full_vs_mutual), 4),
        "full_vs_random_centered_cosine": round(sum(full_vs_random) / len(full_vs_random), 4),
        "examples_top_parts": sorted(examples, key=lambda item: item["centered_cosine_parts"], reverse=True)[:10],
        "examples_low_parts": sorted(examples, key=lambda item: item["centered_cosine_parts"])[:10],
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze learned Zhouyi line-stage and transition dynamics from term probe.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/term_probe_grid_all_e200/graph_no_fft_s008/best_term_probe.pt"))
    parser.add_argument("--hexagrams", type=Path, default=Path("processed/hexagrams_by_order.json"))
    parser.add_argument("--dynamic-edges", type=Path, default=Path("processed/dynamic_edges.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/term_probe_grid_all_e200/graph_no_fft_s008_dynamics"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    by_key, _, _ = load_records(args.hexagrams)
    keys = sorted(by_key.keys(), key=lambda key: int(by_key[key]["order"]))
    name_by_key = {key: str(record["hexagram_name"]) for key, record in by_key.items()}
    model, _, term_names, pos_weight, thresholds = load_model(args.checkpoint, device)
    ids = term_index(term_names)

    gua_predictions = {key: predict_vec(model, key, 0, pos_weight, device) for key in keys}
    line_predictions = {
        (key, position): predict_vec(model, key, position, pos_weight, device)
        for key in keys
        for position in range(1, 7)
    }

    edges = [json.loads(line) for line in args.dynamic_edges.read_text(encoding="utf-8").splitlines() if line.strip()]
    line_rows = line_position_summary(line_predictions, ids)
    transition_rows, transition = transition_summary(edges, line_predictions, gua_predictions, ids, thresholds)
    hierarchy = hierarchy_summary(keys, gua_predictions, name_by_key)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(line_rows, args.output_dir / "line_position_semantics.csv")
    write_csv(transition_rows, args.output_dir / "transition_deltas.csv")
    (args.output_dir / "transition_deltas.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in transition_rows),
        encoding="utf-8",
    )
    summary = {
        "checkpoint": str(args.checkpoint),
        "terms": term_names,
        "line_position_semantics": line_rows,
        "transition_dynamics": transition,
        "hierarchy": hierarchy,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
