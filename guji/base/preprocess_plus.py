from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any


HEXAGRAM_NAMES = [
    "乾",
    "坤",
    "屯",
    "蒙",
    "需",
    "訟",
    "讼",
    "師",
    "师",
    "比",
    "小畜",
    "履",
    "泰",
    "否",
    "同人",
    "大有",
    "謙",
    "谦",
    "豫",
    "隨",
    "随",
    "蠱",
    "蛊",
    "臨",
    "临",
    "觀",
    "观",
    "噬嗑",
    "賁",
    "贲",
    "剝",
    "剥",
    "復",
    "复",
    "無妄",
    "无妄",
    "大畜",
    "頤",
    "颐",
    "大過",
    "大过",
    "坎",
    "離",
    "离",
    "咸",
    "恒",
    "恆",
    "遯",
    "遁",
    "大壯",
    "大壮",
    "晉",
    "晋",
    "明夷",
    "家人",
    "睽",
    "蹇",
    "解",
    "損",
    "损",
    "益",
    "夬",
    "姤",
    "萃",
    "升",
    "困",
    "井",
    "革",
    "鼎",
    "震",
    "艮",
    "漸",
    "渐",
    "歸妹",
    "归妹",
    "豐",
    "丰",
    "旅",
    "巽",
    "兌",
    "兑",
    "渙",
    "涣",
    "節",
    "节",
    "中孚",
    "小過",
    "小过",
    "既濟",
    "既济",
    "旣濟",
    "旣济",
    "未濟",
    "未济",
]

TRIGRAM_NAMES = ["乾", "坤", "震", "巽", "坎", "離", "离", "艮", "兌", "兑"]
JUDGMENT_TERMS = [
    "吉",
    "凶",
    "悔",
    "吝",
    "无咎",
    "無咎",
    "咎",
    "利",
    "不利",
    "貞",
    "贞",
    "厲",
    "厉",
    "亨",
    "孚",
    "征",
    "有慶",
    "有庆",
    "災",
    "灾",
    "禍",
    "祸",
    "福",
]
YAO_TERMS = [
    "初九",
    "九二",
    "九三",
    "九四",
    "九五",
    "上九",
    "用九",
    "初六",
    "六二",
    "六三",
    "六四",
    "六五",
    "上六",
    "用六",
]
LIUQIN_TERMS = ["父母", "兄弟", "子孫", "子孙", "妻財", "妻财", "官鬼", "卦身", "世", "應", "应", "伏神", "飛神", "飞神"]
WUXING_TERMS = ["金", "木", "水", "火", "土", "旺", "相", "休", "囚", "死", "生", "剋", "克", "沖", "冲", "合", "刑", "害", "墓", "空"]
DIVINATION_TERMS = ["動", "动", "變", "变", "占", "卜", "筮", "用神", "日辰", "月建", "六爻", "六亲", "六親"]

TITLE_RE = re.compile(r"^(?P<marks>=+)\s*(?P<title>.*?)\s*(?P=marks)$")
CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百千〇零0-9]+[章节章卷回].{0,20}$")
SHORT_SECTION_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9、，：:（）()《》「」『』\s]{1,18}$")
HAN_RE = re.compile(r"[\u4e00-\u9fff]")
EDITOR_NOTE_RE = re.compile(
    r"〈[^〉]*(?:虎易注|校|疑為|疑为|存疑)[^〉]*〉"
    r"|（[^）]*(?:虎易注|校|疑為|疑为|存疑)[^）]*）"
    r"|\([^)]*(?:虎易注|校|疑為|疑为|存疑)[^)]*\)"
)
LINE_SYMBOL_RE = re.compile(r"[⚊⚋○ㄨ☰☷☳☶☲☵☱☴䷀-䷿]")
WIKI_TABLE_RE = re.compile(r'^\s*(?:\{\||\|\}|\|-|[!|]\s)|class\s*=\s*"wikitable"|rowspan=|colspan=', re.I)
HTML_RE = re.compile(r"<[^>]+>|&(?:nbsp|amp|lt|gt);", re.I)
BRACKET_LINK_RE = re.compile(r"\[\[|\]\]|\{\{|\}\}")
SENTENCE_RE = re.compile(r".+?(?:[。！？；]+[」』”’）〉》]*|$)")
QA_MARKER_RE = re.compile(r"(?=(?:或问[:：]|又问[:：]|问曰[:：]|答曰[:：]|问[:：]|答[:：]))")
GANZHI_RE = re.compile(r"[甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥]")
LINE_TABLE_TEXT_RE = re.compile(r"(?:初爻|二爻|三爻|四爻|五爻|六爻|世|應|应|父母|兄弟|子孫|子孙|妻財|妻财|官鬼)")
SHORT_FACT_RE = re.compile(
    r"^(?:[乾坤震巽坎離离艮兌兑].{0,3}爲.|[乾坤震巽坎離离艮兌兑]宮八卦屬.|[上下]三爻爲[內内外]卦)"
)
CASE_HEADER_RE = re.compile(r"^(?:又如|如|卽如|即如|例[:：]?).{0,40}占.{0,30}(?:得|遇).{1,24}(?:卦|變|变|之|[乾坤屯蒙需訟讼師师比小畜履泰否同人大有謙谦豫隨随蠱蛊臨临觀观噬嗑賁贲剝剥復复無妄无妄大畜頤颐大過大过坎離离咸恒恆遯遁大壯大壮晉晋明夷家人睽蹇解損损益夬姤萃升困井革鼎震艮漸渐歸妹归妹豐丰旅巽兌兑渙涣節节中孚小過小过既濟既济旣濟旣济未濟未济])。?$")
HEXAGRAM_PAIR_RE = re.compile(r"^(?:[天地水火雷風风山澤泽乾坤震巽坎離离艮兌兑][\u4e00-\u9fff]{1,4}\s*){2,}$")


@dataclass
class PlusSegment:
    segment_id: str
    parent_id: str
    source_file: str
    source_stem: str
    section_path: list[str]
    section_title: str
    paragraph_index: int
    subsegment_index: int
    line_start: int
    line_end: int
    raw_text: str
    clean_text: str
    clean_level: str
    segment_type: str
    quality_score: float
    model_ready: bool
    tags: dict[str, Any]


def normalize_text(text: str) -> tuple[str, list[str]]:
    notes = EDITOR_NOTE_RE.findall(text)
    text = EDITOR_NOTE_RE.sub("", text)
    text = text.replace("\ufeff", "")
    text = text.replace("\u3000", " ")
    text = text.replace("�", "")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([。！？；])\s+", r"\1", text)
    text = re.sub(r"\s+([，、。！？；：])", r"\1", text)
    return text.strip(), list(notes)


def han_ratio(text: str) -> float:
    if not text:
        return 0.0
    return len(HAN_RE.findall(text)) / max(1, len(text))


def classify_clean_level(raw_text: str, clean_text: str) -> str:
    if not clean_text:
        return "discard_empty"
    if WIKI_TABLE_RE.search(clean_text) or HTML_RE.search(clean_text) or BRACKET_LINK_RE.search(clean_text):
        return "noisy_markup"
    if "�" in raw_text and len(clean_text) >= 20 and han_ratio(clean_text) >= 0.65:
        return "clean_repaired"
    if "�" in raw_text:
        return "noisy_replacement_char"
    if len(clean_text) < 6:
        return "discard_too_short"
    if han_ratio(clean_text) < 0.45:
        if LINE_SYMBOL_RE.search(clean_text):
            return "diagram_or_symbolic"
        return "noisy_low_han_ratio"
    return "clean"


def find_terms(text: str, terms: list[str]) -> list[str]:
    return sorted({term for term in terms if term and term in text}, key=lambda item: (len(item), item))


def find_judgment_terms(text: str) -> list[str]:
    found: set[str] = set()
    for term in JUDGMENT_TERMS:
        if term in {"孚", "悔", "咎"}:
            continue
        if term and term in text:
            found.add(term)
    if re.search(r"(?:有孚|孚(?:于|於|号|號|信|乃|盈|洽|允|若))", text):
        found.add("孚")
    if re.search(r"(?:悔亡|有悔|无悔|無悔|悔吝|悔厲|悔厉|悔也)", text):
        found.add("悔")
    if re.search(r"(?<![无無])咎", text):
        found.add("咎")
    return sorted(found, key=lambda item: (len(item), item))


def tag_text(text: str, source_stem: str, section_path: list[str]) -> dict[str, Any]:
    hexagrams = find_terms(text, HEXAGRAM_NAMES)
    trigrams = find_terms(text, TRIGRAM_NAMES)
    judgment = find_judgment_terms(text)
    yao = find_terms(text, YAO_TERMS)
    liuqin = find_terms(text, LIUQIN_TERMS)
    wuxing = find_terms(text, WUXING_TERMS)
    divination = find_terms(text, DIVINATION_TERMS)
    path_text = " / ".join(section_path)
    domain = []
    if source_stem in {"彖", "象", "系辞", "說卦", "说卦"} or "卦" in path_text:
        domain.append("zhouyi_commentary")
    if liuqin or "六爻" in text or source_stem in {"增删卜易", "火珠林", "黄金策", "京氏易传（京房）", "京氏易傳（京房）"}:
        domain.append("liuyao_divination")
    if wuxing:
        domain.append("wuxing")
    return {
        "hexagrams": hexagrams,
        "trigrams": trigrams,
        "judgment_terms": judgment,
        "yao_positions": yao,
        "liuqin_terms": liuqin,
        "wuxing_terms": wuxing,
        "divination_terms": divination,
        "domain": sorted(set(domain)),
        "char_len": len(text),
        "han_ratio": round(han_ratio(text), 4),
        "has_line_symbols": bool(LINE_SYMBOL_RE.search(text)),
    }


def classify_segment_type(raw_text: str, clean_text: str, source_stem: str, tags: dict[str, Any]) -> str:
    if WIKI_TABLE_RE.search(clean_text):
        return "wiki_table_markup"
    if tags["has_line_symbols"] and (tags["liuqin_terms"] or GANZHI_RE.search(clean_text) or LINE_TABLE_TEXT_RE.search(clean_text)):
        return "hexagram_table"
    if tags["has_line_symbols"]:
        return "symbolic_diagram"
    if CASE_HEADER_RE.search(clean_text):
        return "case_header"
    if HEXAGRAM_PAIR_RE.search(clean_text) or (len(clean_text) < 24 and len(tags["hexagrams"]) >= 2 and not tags["judgment_terms"]):
        return "short_fact"
    if len(clean_text) < 16 and (SHORT_FACT_RE.search(clean_text) or tags["trigrams"] or tags["wuxing_terms"]):
        return "short_fact"
    if source_stem in {"彖", "象", "系辞", "說卦", "说卦"}:
        return "zhouyi_commentary"
    if source_stem == "京氏易传（京房）" or source_stem == "京氏易傳（京房）":
        return "jingfang_hexagram"
    if source_stem == "黄金策":
        return "verse_formula"
    if re.search(r"(?:如得|得.+卦|占.+得|卽如|即如).{0,24}(?:卦|之)", clean_text):
        return "case_example"
    if re.search(r"(?:或问|又问|问曰|答曰|问[:：]|答[:：])", clean_text):
        return "qa_rule"
    if tags["liuqin_terms"] or tags["wuxing_terms"] or tags["divination_terms"]:
        return "divination_rule"
    return "general"


def score_segment(clean_text: str, segment_type: str, tags: dict[str, Any], clean_level: str) -> tuple[float, list[str]]:
    score = 1.0
    flags: list[str] = []
    length = len(clean_text)
    if clean_level == "clean_repaired":
        score -= 0.08
        flags.append("replacement_char_repaired")
    if length < 16:
        score -= 0.35
        flags.append("very_short")
    if length > 420:
        score -= 0.1
        flags.append("long")
    if tags["han_ratio"] < 0.6:
        score -= 0.2
        flags.append("low_han_ratio")
    if tags["has_line_symbols"]:
        score -= 0.25
        flags.append("line_symbols")
    if segment_type in {"hexagram_table", "symbolic_diagram", "short_fact", "wiki_table_markup"}:
        score -= 0.35
        flags.append("support_not_semantic")
    if tags["judgment_terms"]:
        score += 0.05
    if segment_type in {"zhouyi_commentary", "jingfang_hexagram", "qa_rule", "divination_rule", "verse_formula", "case_example"}:
        score += 0.05
    return round(max(0.0, min(1.0, score)), 4), flags


def sentence_units(text: str) -> list[str]:
    return [match.group(0).strip() for match in SENTENCE_RE.finditer(text) if match.group(0).strip()]


def clean_chunk_boundary(text: str) -> str:
    text = re.sub(r"^[」』”’）〉》]+", "", text.strip())
    text = re.sub(r"^[，、。！？；：:]+", "", text.strip())
    return text.strip()


def split_long_text(text: str, max_chars: int, min_chars: int, min_model_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    qa_parts = [part.strip() for part in QA_MARKER_RE.split(text) if part.strip()]
    units: list[str] = []
    for part in qa_parts:
        pieces = sentence_units(part)
        units.extend(pieces or [part])

    chunks: list[str] = []
    current = ""
    for unit in units:
        if len(unit) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(hard_split(unit, max_chars))
            continue
        candidate = f"{current}{unit}" if not current else f"{current}{unit}"
        if current and len(candidate) > max_chars:
            chunks.append(current.strip())
            current = unit
        else:
            current = candidate
    if current:
        chunks.append(current.strip())

    merged: list[str] = []
    for chunk in chunks:
        chunk = clean_chunk_boundary(chunk)
        if not chunk:
            continue
        if merged and len(chunk) < min_model_chars and len(merged[-1]) + len(chunk) <= max_chars + min_model_chars:
            merged[-1] += chunk
        else:
            merged.append(chunk)
    return [chunk for chunk in merged if chunk]


def hard_split(text: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    rest = text
    while len(rest) > max_chars:
        cut = max(rest.rfind("，", 0, max_chars), rest.rfind("、", 0, max_chars), rest.rfind(" ", 0, max_chars))
        if cut < max_chars // 2:
            cut = max_chars
        chunks.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        chunks.append(rest)
    return chunks


def detect_heading(line: str) -> tuple[int, str] | None:
    stripped = line.strip()
    if not stripped:
        return None
    match = TITLE_RE.match(stripped)
    if match:
        return min(6, len(match.group("marks"))), match.group("title").strip()
    if CHAPTER_RE.match(stripped):
        return 2, stripped
    if stripped in {"大象", "小象"}:
        return 2, stripped
    if stripped.endswith("卦") and SHORT_SECTION_RE.match(stripped):
        return 3, stripped
    return None


def update_section_stack(stack: list[tuple[int, str]], level: int, title: str) -> list[tuple[int, str]]:
    stack = [item for item in stack if item[0] < level]
    stack.append((level, title))
    return stack


def read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def make_segment(
    source: Path,
    section_stack: list[tuple[int, str]],
    paragraph_index: int,
    line_start: int,
    line_end: int,
    lines: list[str],
) -> PlusSegment:
    raw_text = "\n".join(lines).strip()
    clean_text, notes = normalize_text(raw_text)
    clean_level = classify_clean_level(raw_text, clean_text)
    section_path = [title for _, title in section_stack]
    tags = tag_text(clean_text, source.stem, section_path)
    if notes:
        tags["removed_editor_notes"] = len(notes)
    return PlusSegment(
        segment_id=f"{source.stem}:{paragraph_index:05d}",
        parent_id=f"{source.stem}:{paragraph_index:05d}",
        source_file=str(source),
        source_stem=source.stem,
        section_path=section_path,
        section_title=section_path[-1] if section_path else "",
        paragraph_index=paragraph_index,
        subsegment_index=0,
        line_start=line_start,
        line_end=line_end,
        raw_text=raw_text,
        clean_text=clean_text,
        clean_level=clean_level,
        segment_type="stage1",
        quality_score=0.0,
        model_ready=False,
        tags=tags,
    )


def refine_segment(
    segment: PlusSegment,
    min_chars: int,
    max_chars: int,
    min_model_chars: int,
) -> tuple[list[PlusSegment], list[PlusSegment], list[PlusSegment]]:
    model_segments: list[PlusSegment] = []
    support_segments: list[PlusSegment] = []
    audit_segments: list[PlusSegment] = []

    clean_level = segment.clean_level
    if clean_level not in {"clean", "clean_repaired"}:
        segment_type = classify_segment_type(segment.raw_text, segment.clean_text, segment.source_stem, segment.tags)
        quality_score, flags = score_segment(segment.clean_text, segment_type, segment.tags, clean_level)
        segment.tags["quality_flags"] = flags
        refined = replace(segment, segment_type=segment_type, quality_score=quality_score)
        if clean_level in {"discard_too_short", "discard_below_min_chars", "diagram_or_symbolic"} and segment_type in {
            "short_fact",
            "symbolic_diagram",
            "hexagram_table",
        }:
            support_segments.append(refined)
        else:
            audit_segments.append(refined)
        return model_segments, support_segments, audit_segments

    chunks = split_long_text(segment.clean_text, max_chars=max_chars, min_chars=min_chars, min_model_chars=min_model_chars)
    for sub_index, chunk in enumerate(chunks, start=1):
        tags = tag_text(chunk, segment.source_stem, segment.section_path)
        if "removed_editor_notes" in segment.tags:
            tags["removed_editor_notes"] = segment.tags["removed_editor_notes"]
        segment_type = classify_segment_type(segment.raw_text, chunk, segment.source_stem, tags)
        quality_score, flags = score_segment(chunk, segment_type, tags, clean_level)
        short_but_labeled = (
            len(chunk) >= min_chars
            and bool(tags["judgment_terms"])
            and (bool(tags["hexagrams"]) or segment_type in {"zhouyi_commentary", "jingfang_hexagram"})
        )
        model_ready = (
            clean_level in {"clean", "clean_repaired"}
            and (len(chunk) >= min_model_chars or short_but_labeled)
            and quality_score >= 0.55
            and not tags["has_line_symbols"]
            and segment_type not in {"hexagram_table", "symbolic_diagram", "short_fact", "wiki_table_markup", "case_header"}
        )
        tags["quality_flags"] = flags
        refined = replace(
            segment,
            segment_id=f"{segment.parent_id}:{sub_index:02d}" if len(chunks) > 1 else segment.parent_id,
            subsegment_index=sub_index if len(chunks) > 1 else 0,
            clean_text=chunk,
            tags=tags,
            segment_type=segment_type,
            quality_score=quality_score,
            model_ready=model_ready,
        )
        if model_ready:
            model_segments.append(refined)
        elif segment_type in {"hexagram_table", "symbolic_diagram", "short_fact", "case_header"}:
            support_segments.append(refined)
        else:
            refined.clean_level = "discard_stage2_low_quality"
            audit_segments.append(refined)
    return model_segments, support_segments, audit_segments


def parse_file(
    path: Path,
    min_chars: int,
    max_chars: int,
    min_model_chars: int,
) -> tuple[list[PlusSegment], list[PlusSegment], list[PlusSegment]]:
    text = read_text(path)
    lines = text.splitlines()
    section_stack: list[tuple[int, str]] = []
    paragraph: list[str] = []
    paragraph_start = 0
    paragraph_index = 0
    kept: list[PlusSegment] = []
    support: list[PlusSegment] = []
    audit: list[PlusSegment] = []

    def flush(line_end: int) -> None:
        nonlocal paragraph, paragraph_start, paragraph_index, kept, support, audit
        if not paragraph:
            return
        paragraph_index += 1
        segment = make_segment(path, section_stack, paragraph_index, paragraph_start, line_end, paragraph)
        if segment.clean_level in {"clean", "clean_repaired"} and len(segment.clean_text) < min_chars:
            segment.clean_level = "discard_below_min_chars"
        refined_kept, refined_support, refined_audit = refine_segment(
            segment,
            min_chars=min_chars,
            max_chars=max_chars,
            min_model_chars=min_model_chars,
        )
        kept.extend(refined_kept)
        support.extend(refined_support)
        audit.extend(refined_audit)
        paragraph = []
        paragraph_start = 0

    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        heading = detect_heading(stripped)
        if heading is not None:
            flush(line_number - 1)
            section_stack = update_section_stack(section_stack, heading[0], heading[1])
            continue
        if not stripped:
            flush(line_number - 1)
            continue
        if not paragraph:
            paragraph_start = line_number
        paragraph.append(stripped)
    flush(len(lines))
    return kept, support, audit


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(segments: list[PlusSegment], support: list[PlusSegment], audit: list[PlusSegment]) -> dict[str, Any]:
    source_counts = Counter(segment.source_stem for segment in segments)
    domain_counts = Counter(domain for segment in segments for domain in segment.tags["domain"])
    judgment_counts = Counter(term for segment in segments for term in segment.tags["judgment_terms"])
    clean_level_counts = Counter(segment.clean_level for segment in segments + support + audit)
    type_counts = Counter(segment.segment_type for segment in segments)
    support_type_counts = Counter(segment.segment_type for segment in support)
    return {
        "segments": len(segments),
        "support_segments": len(support),
        "audit_rows": len(audit),
        "by_source": dict(source_counts),
        "by_domain": dict(domain_counts),
        "judgment_terms": dict(judgment_counts),
        "clean_levels": dict(clean_level_counts),
        "segment_types": dict(type_counts),
        "support_segment_types": dict(support_type_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and segment additional Yi/Liuyao corpora without mixing them into core Zhouyi samples.")
    parser.add_argument("--input-dir", type=Path, default=Path("../plus"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed_plus"))
    parser.add_argument("--glob", default="*.txt")
    parser.add_argument("--min-chars", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=360)
    parser.add_argument("--min-model-chars", type=int, default=32)
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(input_dir.glob(args.glob))
    if not files:
        raise FileNotFoundError(f"no files matched {args.glob!r} under {input_dir}")

    segments: list[PlusSegment] = []
    support: list[PlusSegment] = []
    audit: list[PlusSegment] = []
    for path in files:
        kept, supported, dropped = parse_file(
            path,
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            min_model_chars=args.min_model_chars,
        )
        segments.extend(kept)
        support.extend(supported)
        audit.extend(dropped)

    segment_rows = [asdict(segment) for segment in segments]
    support_rows = [asdict(segment) for segment in support]
    audit_rows = [asdict(segment) for segment in audit]
    summary = summarize(segments, support, audit)
    summary["input_dir"] = str(input_dir)
    summary["files"] = [str(path) for path in files]
    summary["cleaning"] = {
        "stage": "plus_stage2",
        "min_chars": args.min_chars,
        "max_chars": args.max_chars,
        "min_model_chars": args.min_model_chars,
        "segments_jsonl": "model-ready narrative/commentary/rule text",
        "support_segments_jsonl": "short facts, diagrams, and hexagram tables kept out of model text",
    }

    write_jsonl(output_dir / "segments.jsonl", segment_rows)
    write_jsonl(output_dir / "support_segments.jsonl", support_rows)
    write_jsonl(output_dir / "audit.jsonl", audit_rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
