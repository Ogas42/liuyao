from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from gua_graph import (
    changed_key,
    key_to_bits,
    load_hexagrams,
    lower_trigram_key,
    mutual_hexagram_key,
    upper_trigram_key,
)
from train_term_probe import build_raw_labels, raw_term_names


def make_name_maps(records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    by_key: dict[str, dict[str, Any]] = {}
    name_by_key: dict[str, str] = {}
    for record in records:
        key = str(record["binary_key"])
        by_key[key] = record
        name_by_key[key] = str(record.get("hexagram_name", key))
    return by_key, name_by_key


def judgment_terms(text: str) -> dict[str, float]:
    labels = build_raw_labels(text)
    terms = raw_term_names()
    return {terms[index]["id"]: float(value) for index, value in enumerate(labels)}


def yao_text(record: dict[str, Any], position: int) -> dict[str, Any]:
    for yao in record.get("yao_ci", []):
        if int(yao.get("position", -1)) == position:
            return yao
    return {}


def stage(position: int) -> str:
    if position <= 1:
        return "lower_emergence"
    if position <= 3:
        return "middle_process"
    return "upper_completion"


def trigram_name_for_key(key: str, name_by_key: dict[str, str]) -> str | None:
    doubled = key + key
    return name_by_key.get(doubled)


def substructures(key: str, name_by_key: dict[str, str]) -> dict[str, Any]:
    lower = lower_trigram_key(key)
    upper = upper_trigram_key(key)
    mutual = mutual_hexagram_key(key)
    return {
        "lower_trigram_key": lower,
        "lower_trigram_name": trigram_name_for_key(lower, name_by_key),
        "upper_trigram_key": upper,
        "upper_trigram_name": trigram_name_for_key(upper, name_by_key),
        "mutual_hexagram_key": mutual,
        "mutual_hexagram_name": name_by_key.get(mutual),
    }


def build_edges(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key, name_by_key = make_name_maps(records)
    edges: list[dict[str, Any]] = []
    for source in records:
        source_key = str(source["binary_key"])
        source_bits = key_to_bits(source_key)
        for position in range(6):
            target_key = changed_key(source_key, position)
            target = by_key[target_key]
            target_bits = key_to_bits(target_key)
            source_yao = yao_text(source, position)
            target_yao = yao_text(target, position)
            source_bit = source_bits[position]
            direction = "yang_to_yin" if source_bit == 1 else "yin_to_yang"
            source_line_text = str(source_yao.get("text", ""))
            target_line_text = str(target_yao.get("text", ""))
            edge_text = "。".join(
                part
                for part in [
                    str(source.get("gua_ci", "")),
                    source_line_text,
                    str(target.get("gua_ci", "")),
                    target_line_text,
                ]
                if part
            )
            edges.append(
                {
                    "edge_id": f"{source_key}_p{position + 1}_{target_key}",
                    "relation": "single_line_change",
                    "source_key": source_key,
                    "source_name": source.get("hexagram_name"),
                    "source_order": source.get("order"),
                    "source_structure": source_bits,
                    "target_key": target_key,
                    "target_name": target.get("hexagram_name"),
                    "target_order": target.get("order"),
                    "target_structure": target_bits,
                    "moving_position": position,
                    "moving_position_1based": position + 1,
                    "line_stage": stage(position),
                    "corresponding_position": position + 3 if position < 3 else position - 3,
                    "source_line_value": source_bit,
                    "target_line_value": target_bits[position],
                    "direction": direction,
                    "transition_kind": "old_yang_changes_to_yin" if source_bit == 1 else "old_yin_changes_to_yang",
                    "source_line_label": source_yao.get("label"),
                    "target_line_label": target_yao.get("label"),
                    "source_gua_ci": source.get("gua_ci", ""),
                    "source_yao_ci": source_line_text,
                    "target_gua_ci": target.get("gua_ci", ""),
                    "target_same_position_yao_ci": target_line_text,
                    "source_substructures": substructures(source_key, name_by_key),
                    "target_substructures": substructures(target_key, name_by_key),
                    "source_line_terms": judgment_terms(source_line_text),
                    "target_gua_terms": judgment_terms(str(target.get("gua_ci", ""))),
                    "target_same_position_terms": judgment_terms(target_line_text),
                    "transition_text_terms": judgment_terms(edge_text),
                }
            )
    return edges


def summarize(edges: list[dict[str, Any]]) -> dict[str, Any]:
    by_direction = Counter(str(edge["direction"]) for edge in edges)
    by_stage = Counter(str(edge["line_stage"]) for edge in edges)
    return {
        "edges": len(edges),
        "relation": "single_line_change",
        "by_direction": dict(by_direction),
        "by_stage": dict(by_stage),
        "schema": {
            "source_key/target_key": "six-bit bottom-to-top hexagram keys",
            "moving_position": "0-based yao position; moving_position_1based is human readable",
            "direction": "yang_to_yin or yin_to_yang",
            "source_substructures/target_substructures": "lower, upper, and mutual hexagram views",
            "source_line_terms/target_*_terms": "weak judgment-term labels for dynamics probes",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build explicit single-line transition edges for all 64 Zhouyi hexagrams.")
    parser.add_argument("--hexagrams", type=Path, default=Path("processed/hexagrams_by_order.json"))
    parser.add_argument("--output", type=Path, default=Path("processed/dynamic_edges.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("processed/dynamic_edges_summary.json"))
    args = parser.parse_args()

    records = load_hexagrams(args.hexagrams)
    edges = build_edges(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(edge, ensure_ascii=False) + "\n" for edge in edges), encoding="utf-8")
    args.summary.write_text(json.dumps(summarize(edges), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"edges": len(edges), "output": str(args.output), "summary": str(args.summary)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
