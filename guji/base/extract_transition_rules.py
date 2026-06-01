from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


DYNAMIC_PATTERNS: list[tuple[str, str]] = [
    ("moving_line", r"發動|发动|發|动爻|動爻|動|动|交重"),
    ("change", r"變出|变出|變入|变入|變卦|变卦|變爻|变爻|變|变|化"),
    ("return_head", r"回頭|回头"),
    ("advance_retreat", r"進神|进神|退神|進退|进退"),
    ("void", r"空亡|旬空|空"),
    ("tomb_extinction", r"入墓|墓庫|墓库|墓|絕|绝|死"),
    ("combine_clash", r"沖|冲|合|刑|害|破"),
    ("growth_restraint", r"生扶|扶助|生|克|剋|旺|休囚|囚"),
    ("phase_flow", r"升降|消息|陰長|阴长|陽消|阳消|降入|進退|进退"),
]

BENEFICIAL_PATTERNS: list[tuple[str, str]] = [
    ("ji", r"吉"),
    ("li", r"(?<!不)利"),
    ("fu", r"福|孚"),
    ("wu_jiu", r"无咎|無咎"),
    ("cheng", r"成事|皆成|所作皆成|有用|得財|得财|喜|慶|庆"),
    ("support", r"生扶|扶助|長生|长生|帝旺|旺|合住|有助|有扶"),
]

ADVERSE_PATTERNS: list[tuple[str, str]] = [
    ("xiong", r"凶"),
    ("disaster", r"災|灾|禍|祸|殃"),
    ("bu_li", r"不利"),
    ("jiu", r"(?<!无)(?<!無)咎"),
    ("hui_lin_li", r"悔|吝|厲|厉"),
    ("death_loss", r"死|亡|喪|丧|敗|败|散|無功|无功|不遂"),
    ("injury", r"傷|伤|害|受制|被傷|被伤|克|剋|刑|沖|冲|破"),
    ("bad_phase", r"空亡|旬空|入墓|墓|絕|绝|休囚"),
]

RELATION_PATTERNS: list[tuple[str, str]] = [
    ("sheng", r"生"),
    ("ke", r"克|剋"),
    ("chong", r"沖|冲"),
    ("he", r"合"),
    ("xing", r"刑"),
    ("hai", r"害"),
    ("po", r"破"),
    ("kong", r"空"),
    ("mu", r"墓|庫|库"),
    ("jue", r"絕|绝"),
    ("jin", r"進|进"),
    ("tui", r"退"),
]

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；;])\s*|\n+")
EXCLUDED_SUPPORT_TYPES = {"hexagram_table", "symbolic_diagram", "wiki_table_markup"}
PREFERRED_RULE_TYPES = {"divination_rule", "qa_rule", "verse_formula", "case_example"}

CONDITION_PATTERNS: list[tuple[str, str]] = [
    ("wang_xiang", r"旺相|帝旺|長生|长生|有氣|有气"),
    ("xiu_qiu", r"休囚|囚|衰弱"),
    ("xun_kong", r"旬空|空亡|逢空|自空|化空|出空"),
    ("yue_jian", r"月建|月破|月"),
    ("ri_chen", r"日辰|日建|日"),
    ("mu_ku", r"墓庫|墓库|入墓|墓"),
    ("chong_he", r"沖|冲|合|刑|害|破"),
]

TIMING_PATTERNS: list[tuple[str, str]] = [
    ("chong_kong", r"沖空|冲空|填實|塡實|填实|出空"),
    ("chong_mu", r"沖墓|冲墓|墓中.*沖|墓中.*冲"),
    ("feng_zhi", r"逢值|值日|值月"),
    ("feng_he", r"逢合|合日|合月"),
    ("ying_now", r"應驗當下|应验当下|當下|当下"),
]


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]
    if not parts and text.strip():
        return [text.strip()]
    return parts


def matches(patterns: list[tuple[str, str]], text: str) -> list[str]:
    return [name for name, pattern in patterns if re.search(pattern, text)]


def matched_keywords(patterns: list[tuple[str, str]], text: str) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for name, pattern in patterns:
        found = sorted(set(re.findall(pattern, text)))
        if found:
            result[name] = found
    return result


def polarity(beneficial: list[str], adverse: list[str]) -> str:
    if beneficial and adverse:
        return "mixed"
    if beneficial:
        return "beneficial"
    if adverse:
        return "adverse"
    return "neutral"


def rule_family(dynamic: list[str], relation: list[str], text: str) -> str:
    if "回頭" in text or "回头" in text:
        return "hui_tou_sheng_ke"
    if re.search(r"化進|化进|進神|进神|化退|退神|進退|进退", text):
        return "hua_jin_tui"
    if re.search(r"旬空|空亡|自空|化空|沖空|冲空|出空", text):
        return "kong_wang"
    if re.search(r"入墓|墓庫|墓库|化墓|墓絕|墓绝|化絕|化绝|死墓|死絕|死绝", text):
        return "mu_jue"
    if set(relation) & {"sheng", "ke", "chong", "he", "xing", "hai"}:
        return "sheng_ke_chong_he"
    if re.search(r"逢值|逢合|應驗|应验|月日|月建|日辰", text):
        return "timing_yingqi"
    if set(dynamic) & {"moving_line", "change"}:
        return "dong_bian"
    return "case_evidence"


def confidence(dynamic: list[str], relation: list[str], beneficial: list[str], adverse: list[str], source_bucket: str) -> float:
    score = 0.30
    if dynamic:
        score += 0.25
    if relation:
        score += 0.15
    if beneficial or adverse:
        score += 0.15
    if "return_head" in dynamic or "advance_retreat" in dynamic:
        score += 0.10
    if source_bucket == "model_ready":
        score += 0.05
    return round(min(score, 0.95), 3)


def should_skip_source(row: dict[str, Any], source_bucket: str, sentence: str) -> bool:
    segment_type = str(row.get("segment_type", ""))
    if source_bucket == "support" and segment_type in EXCLUDED_SUPPORT_TYPES:
        return True
    if source_bucket == "audit":
        quality = float(row.get("quality_score") or 0.0)
        if quality < 0.7:
            return True
    if segment_type in EXCLUDED_SUPPORT_TYPES and not re.search(r"回頭|回头|化進|化进|化退|進神|进神|退神|旬空|空亡|入墓|化絕|化绝", sentence):
        return True
    return False


def source_bucket_for(path: Path) -> str:
    stem = path.stem
    if stem == "segments":
        return "model_ready"
    if stem == "support_segments":
        return "support"
    if stem == "audit":
        return "audit"
    return stem


def extract_record(row: dict[str, Any], source_bucket: str, sentence_index: int, sentence: str, rule_number: int) -> dict[str, Any] | None:
    if should_skip_source(row, source_bucket, sentence):
        return None
    dynamic_tags = matches(DYNAMIC_PATTERNS, sentence)
    if not dynamic_tags:
        return None
    beneficial = matches(BENEFICIAL_PATTERNS, sentence)
    adverse = matches(ADVERSE_PATTERNS, sentence)
    relation = matches(RELATION_PATTERNS, sentence)
    conditions = matches(CONDITION_PATTERNS, sentence)
    timing = matches(TIMING_PATTERNS, sentence)
    tags = row.get("tags", {}) if isinstance(row.get("tags"), dict) else {}
    family = rule_family(dynamic_tags, relation, sentence)
    source_weight = 1.0 if row.get("source_stem") in {"增删卜易", "增刪卜易", "黄金策", "黃金策", "火珠林"} else 0.5
    type_weight = 1.0 if row.get("segment_type") in PREFERRED_RULE_TYPES else 0.5
    return {
        "rule_id": f"transition_rule_{rule_number:05d}",
        "rule_family": family,
        "source_bucket": source_bucket,
        "segment_id": row.get("segment_id"),
        "parent_id": row.get("parent_id"),
        "source_stem": row.get("source_stem"),
        "source_file": row.get("source_file"),
        "section_path": row.get("section_path", []),
        "section_title": row.get("section_title", ""),
        "paragraph_index": row.get("paragraph_index"),
        "subsegment_index": row.get("subsegment_index"),
        "sentence_index": sentence_index,
        "line_start": row.get("line_start"),
        "line_end": row.get("line_end"),
        "segment_type": row.get("segment_type"),
        "clean_level": row.get("clean_level"),
        "model_ready": bool(row.get("model_ready", False)),
        "quality_score": row.get("quality_score"),
        "text": sentence,
        "normalized_text": sentence.translate(str.maketrans({"動": "动", "變": "变", "頭": "头", "沖": "冲", "剋": "克", "絕": "绝"})),
        "dynamic_tags": dynamic_tags,
        "relation_tags": relation,
        "polarity": polarity(beneficial, adverse),
        "beneficial_tags": beneficial,
        "adverse_tags": adverse,
        "conditions": conditions,
        "timing_hints": timing,
        "matched_keywords": {
            "dynamic": matched_keywords(DYNAMIC_PATTERNS, sentence),
            "relation": matched_keywords(RELATION_PATTERNS, sentence),
            "beneficial": matched_keywords(BENEFICIAL_PATTERNS, sentence),
            "adverse": matched_keywords(ADVERSE_PATTERNS, sentence),
            "conditions": matched_keywords(CONDITION_PATTERNS, sentence),
            "timing": matched_keywords(TIMING_PATTERNS, sentence),
        },
        "entities": {
            "hexagrams": tags.get("hexagrams", []),
            "trigrams": tags.get("trigrams", []),
            "yao_positions": tags.get("yao_positions", []),
            "liuqin_terms": tags.get("liuqin_terms", []),
            "wuxing_terms": tags.get("wuxing_terms", []),
            "divination_terms": tags.get("divination_terms", []),
            "domain": tags.get("domain", []),
        },
        "source_weight": source_weight,
        "type_weight": type_weight,
        "confidence": confidence(dynamic_tags, relation, beneficial, adverse, source_bucket),
        "record_type": "rule",
    }


def extract_rules(inputs: list[Path]) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    rule_number = 1
    for path in inputs:
        source_bucket = source_bucket_for(path)
        for row in iter_jsonl(path):
            text = str(row.get("clean_text") or row.get("text") or row.get("raw_text") or "").strip()
            for sentence_index, sentence in enumerate(split_sentences(text)):
                rule = extract_record(row, source_bucket, sentence_index, sentence, rule_number)
                if rule is None:
                    continue
                rules.append(rule)
                rule_number += 1
    return rules


def is_strict_rule(rule: dict[str, Any]) -> bool:
    family = str(rule.get("rule_family", ""))
    if family in {"case_evidence", "dong_bian"}:
        return False

    dynamic = set(rule.get("dynamic_tags", []))
    relation = set(rule.get("relation_tags", []))
    specific_dynamic = dynamic & {"moving_line", "change", "return_head", "advance_retreat", "void", "tomb_extinction", "combine_clash"}
    if not specific_dynamic:
        return False

    source_weight = float(rule.get("source_weight") or 0.0)
    type_weight = float(rule.get("type_weight") or 0.0)
    confidence_value = float(rule.get("confidence") or 0.0)
    high_trust_source = source_weight >= 1.0 and type_weight >= 1.0
    if not high_trust_source and confidence_value < 0.90:
        return False

    if family == "sheng_ke_chong_he":
        relation_core = relation & {"sheng", "ke", "chong", "he", "xing", "hai", "po"}
        has_change_context = bool(dynamic & {"moving_line", "change", "combine_clash"})
        if len(relation_core) < 2 and not (high_trust_source and has_change_context):
            return False

    return True


def summarize(rules: list[dict[str, Any]], inputs: list[Path]) -> dict[str, Any]:
    by_source = Counter(str(rule.get("source_stem")) for rule in rules)
    by_bucket = Counter(str(rule.get("source_bucket")) for rule in rules)
    by_type = Counter(str(rule.get("segment_type")) for rule in rules)
    by_polarity = Counter(str(rule.get("polarity")) for rule in rules)
    by_family = Counter(str(rule.get("rule_family")) for rule in rules)
    dynamic_tags = Counter(tag for rule in rules for tag in rule.get("dynamic_tags", []))
    relation_tags = Counter(tag for rule in rules for tag in rule.get("relation_tags", []))
    return {
        "rules": len(rules),
        "inputs": [str(path) for path in inputs],
        "by_source": dict(by_source),
        "by_bucket": dict(by_bucket),
        "by_segment_type": dict(by_type),
        "by_polarity": dict(by_polarity),
        "by_rule_family": dict(by_family),
        "dynamic_tags": dict(dynamic_tags),
        "relation_tags": dict(relation_tags),
        "confidence": {
            "mean": round(sum(float(rule["confidence"]) for rule in rules) / max(1, len(rules)), 4),
            "min": min((float(rule["confidence"]) for rule in rules), default=0.0),
            "max": max((float(rule["confidence"]) for rule in rules), default=0.0),
        },
        "schema": {
            "rule_id": "stable extracted rule id",
            "rule_family": "dong_bian/hui_tou_sheng_ke/hua_jin_tui/kong_wang/mu_jue/sheng_ke_chong_he/timing_yingqi/case_evidence",
            "source_bucket": "model_ready/support/audit",
            "text": "sentence-level dynamic rule text",
            "normalized_text": "simplified dynamic keywords for retrieval/model features",
            "dynamic_tags": "moving/change/return_head/etc.",
            "relation_tags": "sheng/ke/chong/he/etc.",
            "conditions": "wang_xiang/xiu_qiu/xun_kong/yue_jian/ri_chen/etc.",
            "timing_hints": "chong_kong/chong_mu/feng_zhi/feng_he/etc.",
            "polarity": "beneficial/adverse/mixed/neutral weak label",
            "entities": "plus parser tags copied from source segment",
            "confidence": "heuristic extraction confidence, not model probability",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Liuyao transition/dynamics rules from cleaned plus corpus.")
    parser.add_argument(
        "--inputs",
        nargs="*",
        type=Path,
        default=[
            Path("processed_plus/segments.jsonl"),
            Path("processed_plus/support_segments.jsonl"),
            Path("processed_plus/audit.jsonl"),
        ],
    )
    parser.add_argument("--output", type=Path, default=Path("processed_plus/transition_rules.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("processed_plus/transition_rules_summary.json"))
    parser.add_argument("--strict-output", type=Path, default=Path("processed_plus/transition_rules_strict.jsonl"))
    parser.add_argument("--strict-summary", type=Path, default=Path("processed_plus/transition_rules_strict_summary.json"))
    args = parser.parse_args()

    inputs = [path for path in args.inputs if path.exists()]
    if not inputs:
        raise FileNotFoundError("no input JSONL files found")
    rules = extract_rules(inputs)
    strict_rules = [rule for rule in rules if is_strict_rule(rule)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(rule, ensure_ascii=False) + "\n" for rule in rules), encoding="utf-8")
    args.summary.write_text(json.dumps(summarize(rules, inputs), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.strict_output.write_text("".join(json.dumps(rule, ensure_ascii=False) + "\n" for rule in strict_rules), encoding="utf-8")
    args.strict_summary.write_text(json.dumps(summarize(strict_rules, inputs), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "rules": len(rules),
                "strict_rules": len(strict_rules),
                "output": str(args.output),
                "strict_output": str(args.strict_output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
