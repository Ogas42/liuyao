from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


TRIGRAM_BITS = {
    "乾": [1, 1, 1],
    "坤": [0, 0, 0],
    "震": [1, 0, 0],
    "巽": [0, 1, 1],
    "坎": [0, 1, 0],
    "離": [1, 0, 1],
    "艮": [0, 0, 1],
    "兌": [1, 1, 0],
}

POSITION_INDEX = {
    "初": 0,
    "二": 1,
    "三": 2,
    "四": 3,
    "五": 4,
    "上": 5,
}

MODERN_PUNCT = set(
    "「」『』《》〈〉（）()[]【】{}“”‘’\"'?!？！、；;：:—-…·"
    "．.／/\\|+=_*#@$%^&~`，,。"
)

STRUCTURE_RE = re.compile(r"(?P<lower>[乾坤震巽坎離艮兌])下(?P<upper>[乾坤震巽坎離艮兌])上")
HEX_HEADER_RE = re.compile(r"^周易\s+第.+卦$")
SECTION_RE = re.compile(r"^'?(易經|彖曰|象曰|文言曰)：?'?$")
YAO_RE = re.compile(r"^(?P<label>(初[九六]|[九六][二三四五]|上[九六]|用[九六]))[：:,，](?P<text>.*)$")
GUA_RE = re.compile(r"^'?(?P<name>[^'：:]+)'?[：:](?P<text>.*)$")


@dataclass
class YaoLine:
    label: str
    position: int | None
    value: int
    text_parts: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(self.text_parts)


@dataclass
class HexagramDraft:
    order: int
    name: str = ""
    lower: str = ""
    upper: str = ""
    gua_parts: list[str] = field(default_factory=list)
    yao_lines: list[YaoLine] = field(default_factory=list)

    @property
    def structure(self) -> list[int]:
        if not self.lower or not self.upper:
            return []
        return TRIGRAM_BITS[self.lower] + TRIGRAM_BITS[self.upper]

    @property
    def binary_key(self) -> str:
        return "".join(str(bit) for bit in self.structure)

    @property
    def gua_ci(self) -> str:
        return "".join(self.gua_parts)


class TextNormalizer:
    def __init__(self, mode: str, convert_traditional: bool) -> None:
        self.mode = mode
        self.converter = None
        if convert_traditional:
            try:
                from opencc import OpenCC  # type: ignore

                try:
                    self.converter = OpenCC("s2t.json")
                except Exception:
                    self.converter = OpenCC("s2t")
            except Exception:
                self.converter = None

    def normalize(self, text: str) -> str:
        text = text.strip()
        if self.converter is not None:
            text = self.converter.convert(text)
        text = re.sub(r"〈[^〉]*〉", "", text)

        if self.mode == "han_only":
            return re.sub(r"[^\u4e00-\u9fff]", "", text)

        text = text.replace("；", "。").replace(";", "。")
        text = text.replace("：", "").replace(":", "")
        text = text.replace("、", "，")
        text = text.replace(",", "，").replace(".", "。")
        text = text.replace("？", "").replace("?", "")
        text = text.replace("！", "").replace("!", "")

        kept: list[str] = []
        for char in text:
            if "\u4e00" <= char <= "\u9fff":
                kept.append(char)
            elif char in {"，", "。"}:
                kept.append(char)
        normalized = "".join(kept)
        normalized = re.sub(r"[，。]{2,}", lambda m: m.group(0)[0], normalized)
        return normalized.strip("，。")


def parse_yijing(source_path: Path, normalizer: TextNormalizer) -> tuple[list[HexagramDraft], list[str]]:
    lines = source_path.read_text(encoding="utf-8-sig").splitlines()
    drafts: list[HexagramDraft] = []
    warnings: list[str] = []
    current: HexagramDraft | None = None
    section: str | None = None
    in_core = False
    current_field: str | None = None
    current_yao: YaoLine | None = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if HEX_HEADER_RE.match(line):
            if current is not None:
                drafts.append(current)
            current = HexagramDraft(order=len(drafts) + 1)
            section = None
            in_core = False
            current_field = None
            current_yao = None
            continue

        if current is None:
            continue

        section_match = SECTION_RE.match(line)
        if section_match:
            section = section_match.group(1)
            in_core = section == "易經"
            current_field = None
            current_yao = None
            continue

        structure_match = STRUCTURE_RE.search(line)
        if structure_match:
            current.lower = structure_match.group("lower")
            current.upper = structure_match.group("upper")
            continue

        if not current.name and not line.startswith("|") and not line.startswith("}") and "卦" not in line:
            current.name = line.strip("'")
            continue

        if not in_core:
            continue

        yao_match = YAO_RE.match(line)
        if yao_match:
            label = yao_match.group("label")
            text = normalizer.normalize(yao_match.group("text"))
            value = 1 if label.endswith("九") or label.startswith("九") else 0
            position = None if label.startswith("用") else POSITION_INDEX[label[0] if label.startswith(("初", "上")) else label[1]]
            current_yao = YaoLine(label=label, position=position, value=value, text_parts=[text])
            current.yao_lines.append(current_yao)
            current_field = "yao"
            continue

        gua_match = GUA_RE.match(line)
        if gua_match and not current.yao_lines:
            current.gua_parts.append(normalizer.normalize(gua_match.group("text")))
            current_field = "gua"
            current_yao = None
            continue

        if not current.yao_lines:
            current.gua_parts.append(normalizer.normalize(strip_leading_title(line)))
            current_field = "gua"
            current_yao = None
            continue

        text = normalizer.normalize(line)
        if not text:
            continue
        if current_field == "gua":
            current.gua_parts.append(text)
        elif current_field == "yao" and current_yao is not None:
            current_yao.text_parts.append(text)
        else:
            warnings.append(f"{current.order:02d}{current.name}: skipped core line: {line}")

    if current is not None:
        drafts.append(current)

    warnings.extend(validate_drafts(drafts))
    return drafts, warnings


def validate_drafts(drafts: list[HexagramDraft]) -> list[str]:
    warnings: list[str] = []
    if len(drafts) != 64:
        warnings.append(f"expected 64 hexagrams, parsed {len(drafts)}")

    seen_keys: set[str] = set()
    for draft in drafts:
        if not draft.name:
            warnings.append(f"{draft.order:02d}: missing hexagram name")
        if not draft.structure:
            warnings.append(f"{draft.order:02d}{draft.name}: missing structure")
            continue
        if draft.binary_key in seen_keys:
            warnings.append(f"{draft.order:02d}{draft.name}: duplicate binary key {draft.binary_key}")
        seen_keys.add(draft.binary_key)
        regular = [line for line in draft.yao_lines if line.position is not None]
        if len(regular) != 6:
            warnings.append(f"{draft.order:02d}{draft.name}: expected 6 regular yao lines, parsed {len(regular)}")
        for line in regular:
            assert line.position is not None
            expected = draft.structure[line.position]
            if expected != line.value:
                warnings.append(
                    f"{draft.order:02d}{draft.name} {line.label}: label value {line.value} "
                    f"does not match structure[{line.position}]={expected}"
                )

    return warnings


def strip_leading_title(line: str) -> str:
    return re.sub(r"^'[^']+'[：:]?", "", line, count=1)


def draft_to_record(draft: HexagramDraft) -> dict[str, Any]:
    regular = [line for line in draft.yao_lines if line.position is not None]
    special = [line for line in draft.yao_lines if line.position is None]
    return {
        "order": draft.order,
        "hexagram_name": draft.name,
        "binary_key": draft.binary_key,
        "structure": draft.structure,
        "lower_trigram": draft.lower,
        "upper_trigram": draft.upper,
        "gua_ci": draft.gua_ci,
        "yao_ci": [
            {
                "label": line.label,
                "position": line.position,
                "value": line.value,
                "text": line.text,
            }
            for line in sorted(regular, key=lambda item: item.position if item.position is not None else 99)
        ],
        "special_yao_ci": [
            {
                "label": line.label,
                "position": None,
                "value": line.value,
                "text": line.text,
            }
            for line in special
        ],
    }


def build_samples(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for record in records:
        base = {
            "hexagram_key": record["binary_key"],
            "hexagram_order": record["order"],
            "hexagram_name": record["hexagram_name"],
            "structure": record["structure"],
        }
        samples.append(
            {
                **base,
                "sample_id": f"{record['order']:02d}_{record['hexagram_name']}_gua",
                "text_type": "gua_ci",
                "moving_position": -1,
                "moving_onehot": [0, 0, 0, 0, 0, 0],
                "yao_value": -1,
                "text": record["gua_ci"],
            }
        )
        for line in record["yao_ci"]:
            onehot = [0, 0, 0, 0, 0, 0]
            onehot[line["position"]] = 1
            samples.append(
                {
                    **base,
                    "sample_id": f"{record['order']:02d}_{record['hexagram_name']}_{line['label']}",
                    "text_type": "yao_ci",
                    "moving_position": line["position"],
                    "moving_onehot": onehot,
                    "yao_value": line["value"],
                    "text": line["text"],
                }
            )
    return samples


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize and structurally align the Zhouyi corpus.")
    parser.add_argument("--input", type=Path, default=Path("周易.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed"))
    parser.add_argument("--punctuation", choices=["pause", "han_only"], default="pause")
    parser.add_argument("--no-opencc", action="store_true", help="Skip simplified-to-traditional conversion.")
    args = parser.parse_args()

    normalizer = TextNormalizer(mode=args.punctuation, convert_traditional=not args.no_opencc)
    drafts, warnings = parse_yijing(args.input, normalizer)
    records = [draft_to_record(draft) for draft in drafts]
    keyed = {record["binary_key"]: record for record in records}
    samples = build_samples(records)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "hexagrams.json").write_text(
        json.dumps(keyed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "hexagrams_by_order.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_jsonl(args.output_dir / "samples.jsonl", samples)
    (args.output_dir / "warnings.txt").write_text("\n".join(warnings) + ("\n" if warnings else ""), encoding="utf-8")

    print(f"parsed_hexagrams={len(records)}")
    print(f"samples={len(samples)}")
    print(f"warnings={len(warnings)}")
    print(f"output_dir={args.output_dir.resolve()}")
    if normalizer.converter is None and not args.no_opencc:
        print("opencc=unavailable; source text was normalized without simplified-to-traditional conversion")


if __name__ == "__main__":
    main()
