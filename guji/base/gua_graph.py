from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


Bit = int
Bits = list[Bit]
Edge = dict[str, Any]


def _validate_bits(bits: Iterable[int]) -> Bits:
    values = list(bits)
    if len(values) != 6:
        raise ValueError(f"expected 6 bits, got {len(values)}")
    if any(bit not in (0, 1) for bit in values):
        raise ValueError(f"bits must contain only 0 or 1: {values}")
    return values


def bits_to_key(bits: Iterable[int]) -> str:
    """Convert six bottom-to-top line bits to a compact binary key."""
    return "".join(str(bit) for bit in _validate_bits(bits))


def key_to_bits(key: str) -> Bits:
    """Convert a six-character bottom-to-top binary key to line bits."""
    if len(key) != 6 or any(char not in "01" for char in key):
        raise ValueError(f"expected a 6-bit binary key, got {key!r}")
    return [int(char) for char in key]


def flip_line(key: str, position: int) -> str:
    """Flip one line in a bottom-to-top key.

    Position is 0-based: 0 is the first/bottom line, 5 is the top line.
    """
    if position < 0 or position >= 6:
        raise ValueError(f"line position must be in [0, 5], got {position}")
    bits = key_to_bits(key)
    bits[position] = 1 - bits[position]
    return bits_to_key(bits)


def changed_key(key: str, position: int) -> str:
    """Return the key after changing one moving line."""
    return flip_line(key, position)


def opposite_key(key: str) -> str:
    """Return the opposite hexagram key by flipping all six lines."""
    return bits_to_key(1 - bit for bit in key_to_bits(key))


def reversed_key(key: str) -> str:
    """Return the reversed hexagram key by inverting vertical line order."""
    return bits_to_key(reversed(key_to_bits(key)))


def lower_trigram_key(key: str) -> str:
    """Return the lower trigram as a bottom-to-top 3-bit key."""
    key_to_bits(key)
    return key[:3]


def upper_trigram_key(key: str) -> str:
    """Return the upper trigram as a bottom-to-top 3-bit key."""
    key_to_bits(key)
    return key[3:]


def mutual_hexagram_key(key: str) -> str:
    """Return the mutual hexagram key.

    The lower mutual trigram uses lines 2, 3, 4; the upper mutual trigram
    uses lines 3, 4, 5. Keys are bottom-to-top, so these are zero-based
    slices [1:4] and [2:5].
    """
    key_to_bits(key)
    return key[1:4] + key[2:5]


def load_hexagrams(path: str | Path) -> list[dict[str, Any]]:
    """Load hexagram records from either ordered-list or keyed-dict JSON."""
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))

    if isinstance(data, list):
        records = data
    elif isinstance(data, dict):
        records = list(data.values())
    else:
        raise ValueError(f"expected list or dict JSON in {source}, got {type(data).__name__}")

    if not all(isinstance(record, dict) for record in records):
        raise ValueError(f"all hexagram records must be objects in {source}")

    normalized: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        key = record.get("binary_key")
        if key is None and "structure" in record:
            key = bits_to_key(record["structure"])
        if not isinstance(key, str):
            raise ValueError(f"record {index} is missing a string binary_key")
        key_to_bits(key)

        structure = record.get("structure")
        if structure is not None and bits_to_key(structure) != key:
            raise ValueError(f"record {index} structure does not match binary_key {key!r}")

        normalized.append(record)

    return normalized


def build_graph_edges(records: list[dict[str, Any]]) -> list[Edge]:
    """Build structural graph edges among the 64 hexagrams."""
    keys = [_record_key(record, index) for index, record in enumerate(records)]
    key_set = set(keys)
    if len(keys) != len(key_set):
        raise ValueError("duplicate hexagram binary_key values found")

    edges: list[Edge] = []
    for key in keys:
        for position in range(6):
            target_key = changed_key(key, position)
            _require_known_target(key_set, key, target_key, "line_change")
            source_bit = key_to_bits(key)[position]
            edges.append(
                {
                    "source_key": key,
                    "target_key": target_key,
                    "relation": "line_change",
                    "position": position,
                    "direction": "yang_to_yin" if source_bit == 1 else "yin_to_yang",
                }
            )

        for relation, target_key in (
            ("opposite", opposite_key(key)),
            ("reversed", reversed_key(key)),
            ("mutual", mutual_hexagram_key(key)),
        ):
            _require_known_target(key_set, key, target_key, relation)
            edges.append(
                {
                    "source_key": key,
                    "target_key": target_key,
                    "relation": relation,
                }
            )

    return edges


def _record_key(record: dict[str, Any], index: int) -> str:
    key = record.get("binary_key")
    if key is None and "structure" in record:
        key = bits_to_key(record["structure"])
    if not isinstance(key, str):
        raise ValueError(f"record {index} is missing a string binary_key")
    key_to_bits(key)
    return key


def _require_known_target(key_set: set[str], source_key: str, target_key: str, relation: str) -> None:
    if target_key not in key_set:
        raise ValueError(f"{relation} edge {source_key}->{target_key} targets an unknown hexagram")


def _consistency_checks(records: list[dict[str, Any]], edges: list[Edge]) -> dict[str, Any]:
    relation_counts: dict[str, int] = {}
    for edge in edges:
        relation = str(edge["relation"])
        relation_counts[relation] = relation_counts.get(relation, 0) + 1

    keys = [_record_key(record, index) for index, record in enumerate(records)]
    edge_pairs = {(edge["source_key"], edge["target_key"], edge["relation"]) for edge in edges}
    checks = {
        "records": len(records),
        "unique_keys": len(set(keys)),
        "edge_count": len(edges),
        "relation_counts": relation_counts,
        "all_targets_known": all(edge["target_key"] in set(keys) for edge in edges),
        "opposite_involutive": all(opposite_key(opposite_key(key)) == key for key in keys),
        "reversed_involutive": all(reversed_key(reversed_key(key)) == key for key in keys),
        "line_change_symmetric": all(
            (edge["target_key"], edge["source_key"], edge["relation"]) in edge_pairs
            for edge in edges
            if edge["relation"] == "line_change"
        ),
    }
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Zhouyi hexagram structural graph edges.")
    parser.add_argument("--hexagrams", type=Path, default=Path("processed/hexagrams_by_order.json"))
    parser.add_argument("--output", type=Path, default=Path("processed/gua_graph_edges.json"))
    args = parser.parse_args()

    records = load_hexagrams(args.hexagrams)
    edges = build_graph_edges(records)
    checks = _consistency_checks(records, edges)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(edges, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"edges={len(edges)}")
    print(
        "checks="
        + json.dumps(
            checks,
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
