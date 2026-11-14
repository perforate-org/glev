"""Schema-conditioned slot extraction for routed operations.

The extractor is deterministic and explainable: it reads the selected operation card's parameter
schema and applies generic surface patterns per parameter role (range, hops, team, topic, text,
anchor, start, two entities). It returns spans plus typed values; missing required values make the
extraction incomplete so the caller can abstain instead of executing a wrong plan.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from context import OperationCard, ParameterSpec

YEAR = r"(?:19|20)\d{2}"
INT_RANGE_PATTERNS = (
    re.compile(rf"(?P<a>{YEAR})\s*(?:-|–|—|to|through|〜|～|から)\s*(?P<b>{YEAR})", re.I),
    re.compile(rf"between\s+(?P<a>{YEAR})\s+and\s+(?P<b>{YEAR})", re.I),
    re.compile(rf"(?P<a>{YEAR})年\s*(?:から|〜|～)\s*(?P<b>{YEAR})年"),
    re.compile(rf"from\s+(?P<a>{YEAR})\s+to\s+(?P<b>{YEAR})", re.I),
)
DECADE = re.compile(rf"(?P<year>{YEAR})年代")
ENGLISH_DECADE = re.compile(rf"(?i)\b(?P<year>(?:19|20)\d{{2}})'?s\b")
ENGLISH_SHORT_DECADE = re.compile(rf"(?i)\b(?P<year>\d{{2}})'?s\b")
GENRES = (
    "romantic comedy", "science fiction", "sci-fi", "action", "adventure", "animation",
    "anime", "comedy", "crime", "documentary", "drama", "family", "fantasy", "horror",
    "musical", "mystery", "romance", "thriller", "war", "western", "noir",
)
BEFORE = re.compile(rf"(?:before|until|prior to)\s+(?P<year>{YEAR})", re.I)
AFTER = re.compile(rf"(?:after|since|from)\s+(?P<year>{YEAR})", re.I)
JAPANESE_AFTER = re.compile(rf"(?P<year>{YEAR})年(?:以降|から)")
JAPANESE_BEFORE = re.compile(rf"(?P<year>{YEAR})年(?:以前|まで)")
HOPS = re.compile(
    r"(?:(?P<count>\d+)|(?P<word>one|two|three|four|five|six))\s*"
    r"(?:hops?|steps?|levels?|layers?|段|ホップ|階層|回|以内)",
    re.I,
)
DEPTH_WORD = re.compile(
    r"(?:depth|deep|deeper|levels?)\s+(?P<word>one|two|three|four|five|six)"
    r"|(?P<word2>one|two|three|four|five|six)\s+(?:levels?|layers?)",
    re.I,
)
STEPS_WORD = re.compile(
    r"(?P<word>one|two|three|four|five|six)\s+(?:documents?\s+)?deep", re.I
)
ENGLISH_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
JAPANESE_NUMBERS = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6}


def _surface_span(question: str, match: re.Match[str], group: str) -> tuple[str, int, int]:
    return match.group(group), match.start(group), match.end(group)


# Full-width quote pairs that wrap a whole slot value, as Japanese titles usually are
# (『千と千尋の神隠し』). Keep in step with `QUOTE_PAIRS` in crates/glev-general-router/src/slots.rs.
_QUOTE_PAIRS = {("「", "」"), ("『", "』"), ("“", "”"), ("‘", "’"), ("（", "）"), ("【", "】")}


def _clean(text: str) -> str:
    def trim(value: str) -> str:
        return re.sub(r"\s+", " ", value.strip().strip("'\"`.,;:!?()[]{}")).strip()

    value = trim(text)
    # A pair is removed only when it wraps the whole value, so a quoted word inside a longer value
    # (本文検索で「shard」) keeps both of its brackets.
    while len(value) >= 2 and (value[0], value[-1]) in _QUOTE_PAIRS:
        inner = value[1:-1]
        if value[0] in inner or value[-1] in inner:
            break
        value = trim(inner)
    return value


@dataclass(frozen=True)
class SlotValue:
    name: str
    value: str | int
    surface: str
    start: int
    end: int
    rule: str


@dataclass
class SlotExtraction:
    operation: str
    values: dict[str, SlotValue] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    ambiguous: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.missing and not self.ambiguous


def _range_values(question: str, parameters: list[ParameterSpec]) -> dict[str, SlotValue]:
    names = [parameter.name for parameter in parameters]
    values: dict[str, SlotValue] = {}
    for pattern in INT_RANGE_PATTERNS:
        match = pattern.search(question)
        if match:
            a = int(match.group("a"))
            b = int(match.group("b"))
            low, high = min(a, b), max(a, b)
            for name, year in (("from", low), ("to", high), ("year_from", low), ("year_to", high)):
                if name in names:
                    values[name] = SlotValue(name, year, str(year), match.start(), match.end(), "range")
            return values
    match = DECADE.search(question)
    if match:
        start = int(match.group("year"))
        if "year_from" in names:
            values["year_from"] = SlotValue("year_from", start, match.group(0), match.start(), match.end(), "decade")
        if "year_to" in names:
            values["year_to"] = SlotValue("year_to", start + 9, match.group(0), match.start(), match.end(), "decade")
        if "from" in names:
            values["from"] = SlotValue("from", start, match.group(0), match.start(), match.end(), "decade")
        if "to" in names:
            values["to"] = SlotValue("to", start + 9, match.group(0), match.start(), match.end(), "decade")
        return values
    for pattern, short in ((ENGLISH_DECADE, False), (ENGLISH_SHORT_DECADE, True)):
        match = pattern.search(question)
        if not match:
            continue
        raw = int(match.group("year"))
        start = (2000 + raw if raw < 30 else 1900 + raw) if short else raw
        if "year_from" in names:
            values["year_from"] = SlotValue("year_from", start, match.group(0), match.start(), match.end(), "decade")
        if "year_to" in names:
            values["year_to"] = SlotValue("year_to", start + 9, match.group(0), match.start(), match.end(), "decade")
        if "from" in names:
            values["from"] = SlotValue("from", start, match.group(0), match.start(), match.end(), "decade")
        if "to" in names:
            values["to"] = SlotValue("to", start + 9, match.group(0), match.start(), match.end(), "decade")
        return values
    for pattern in (
        re.compile(rf"(?:released\s+)?(?:in|of)\s+(?P<year>{YEAR})", re.I),
        re.compile(rf"(?P<year>{YEAR})年"),
    ):
        match = pattern.search(question)
        if not match:
            continue
        year = int(match.group("year"))
        for name, value in (("from", year), ("to", year), ("year_from", year), ("year_to", year)):
            if name in names:
                values[name] = SlotValue(name, value, match.group(0), match.start(), match.end(), "year")
        return values
    for pattern, is_after in ((JAPANESE_AFTER, True), (JAPANESE_BEFORE, False), (AFTER, True), (BEFORE, False)):
        match = pattern.search(question)
        if not match:
            continue
        year = int(match.group("year"))
        if is_after:
            if "year_from" in names:
                values["year_from"] = SlotValue("year_from", year, match.group(0), match.start(), match.end(), "open-start")
            if "from" in names:
                values["from"] = SlotValue("from", year, match.group(0), match.start(), match.end(), "open-start")
        else:
            if "year_to" in names:
                values["year_to"] = SlotValue("year_to", year, match.group(0), match.start(), match.end(), "open-end")
            if "to" in names:
                values["to"] = SlotValue("to", year, match.group(0), match.start(), match.end(), "open-end")
        return values
    return values


def _hops(question: str, parameter: ParameterSpec) -> SlotValue | None:
    match = HOPS.search(question) or DEPTH_WORD.search(question) or STEPS_WORD.search(question)
    if match:
        if "count" in match.groupdict() and match.group("count"):
            count = int(match.group("count"))
        else:
            word = match.groupdict().get("word") or match.groupdict().get("word2")
            count = ENGLISH_NUMBERS[word.lower()]
        return SlotValue(parameter.name, count, match.group(0), match.start(), match.end(), "hops")
    for character, value in JAPANESE_NUMBERS.items():
        position = question.find(character)
        if position >= 0 and any(unit in question for unit in ("ホップ", "段", "回", "階層")):
            unit = next(unit for unit in ("ホップ", "段", "回", "階層") if unit in question)
            end = question.find(unit, position) + len(unit)
            return SlotValue(parameter.name, value, question[position:end], position, end, "hops-ja")
    return None


def _category(question: str) -> list[tuple[str, int, int, str]]:
    results = []
    for pattern in (
        r"(?:in|of)\s+(?:the\s+)?(?P<value>[A-Za-z][A-Za-z-]*)\s*(?:category|genre)?",
        r"(?P<value>[A-Za-z][A-Za-z-]*)\s+(?:cases|films|movies|cities|papers|documents|products|genes|posts|projects|events)",
        r"(?P<value>[A-Za-z][A-Za-z-]*)\s*(?:映画|作品|事件|都市|街|判例|論文)",
        r"(?P<value>[^\s、。]+?)(?:事件|映画|作品|都市|街|判例|論文)",
    ):
        for match in re.finditer(pattern, question, re.I):
            value = _clean(match.group("value"))
            if value.casefold() in {
                "the", "a", "an", "this", "that", "these", "old", "new", "all",
                "need", "find", "list", "show", "which", "what", "who", "want",
            }:
                continue
            if any(character.isdigit() for character in value):
                continue
            results.append((value, match.start("value"), match.end("value"), "category"))
    genre_pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, GENRES)) + r")\b", re.I)
    for match in genre_pattern.finditer(question):
        results.append((match.group(0).lower(), match.start(), match.end(), "genre"))
    return results


def _team(question: str) -> list[tuple[str, int, int, str]]:
    results = []
    for pattern in (
        r"(?:accessible|available|readable|allowed)\s+to\s+(?P<value>[A-Za-z][^,.;!?]*)",
        r"(?P<value>[A-Za-z][^,.;!?]+?)\s+(?:can|may|could)\s+(?:read|access|view)",
        r"(?:can|may|could)\s+(?P<value>[A-Z][A-Za-z ]*?)\s+(?:read|access|view)",
        r"(?P<value>[^、。]+?)(?:が|は)?(?:読め|閲覧|アクセス)",
    ):
        for match in re.finditer(pattern, question, re.I):
            value = _clean(match.group("value"))
            value = re.sub(r"^(?:the\s+)", "", value, flags=re.I)
            if value.casefold() != "supreme court":
                value = re.sub(r"\s+court$", "", value, flags=re.I)
            if value:
                results.append((value, match.start("value"), match.end("value"), "team"))
    return results


def _topic(question: str) -> list[tuple[str, int, int, str]]:
    results = []
    for pattern in (
        r"(?:about|discussing|covering|on)\s+(?P<value>[^,;!?\n]+)",
        r"(?:which|what)\s+(?P<value>[A-Za-z][A-Za-z ]*?)\s+(?:decisions|cases|documents|films|cities|papers|works)\b",
        r"(?P<value>[A-Za-z][A-Za-z ]*?)\s+(?:decisions|cases|documents|films|cities|papers|works)\b",
        r"(?P<value>[^、。]+?)について",
        r"(?P<value>[^、。]+?)(?:を扱った|に関する|に触れた|が争点|を含む|を検索)",
        r"本文に(?P<value>[^、。]+?)を",
    ):
        for match in re.finditer(pattern, question, re.I):
            value = _clean(match.group("value"))
            value = re.sub(r"^(?:which|what|the|a|an)\s+", "", value, flags=re.I)
            value = re.split(r"\s+(?:are|is|can|may|decided|accessible|available|about|through|within)\b",
                             value, maxsplit=1, flags=re.I)[0]
            value = _clean(value)
            if value and value.casefold() not in {
                "which", "what", "cases", "cities", "documents", "films", "papers", "works", "projects",
            }:
                results.append((value, match.start("value"), match.end("value"), "topic"))
    return results


def _start(question: str) -> list[tuple[str, int, int, str]]:
    results = []
    for pattern in (
        r"(?:downstream of|upstream of|reachable from|starting (?:from|at)|beginning at|beyond|above|from)\s+(?P<value>[^,;!?\n]+)",
        r"(?P<value>[^、。]+?)(?:から|を起点に|を出発点に)",
        r"(?P<value>[^、。]+?)\s*の(?:引用|参考文献|リンク|上流|下流)",
        r"(?P<value>[^、。]+?)\s*(?:へ|に)(?:繋がる|到達する|関連する)",
    ):
        for match in re.finditer(pattern, question, re.I):
            value = re.split(r"\s+(?:via|through|within|for|at most|up to)\b", _clean(match.group("value")), maxsplit=1, flags=re.I)[0]
            value = _clean(value)
            if value:
                results.append((value, match.start("value"), match.end("value"), "start"))
    return results


def _from_to(question: str) -> list[tuple[str, str, int, int]]:
    patterns = (
        (r"from\s+(?P<start>[^,;!?\n]+?)\s+to\s+(?P<end>[^,;!?\n]+)", "from-to"),
        (r"between\s+(?P<start>[^,;!?\n]+?)\s+and\s+(?P<end>[^,;!?\n]+)", "between"),
        (r"(?:connect|join(?:ing|s|ed)?|link(?:ing|s|ed)?)\s+(?P<start>[^,;!?\n]+?)\s+(?:to|and|with)\s+(?P<end>[^,;!?\n]+)", "connect"),
        (r"(?P<start>[^、。\s]+(?:\s+[^、。\s]+)*?)\s*と\s*(?P<end>[^、。\s]+(?:\s+[^、。\s]+)*)", "ja-to"),
    )
    results = []
    for pattern, rule in patterns:
        match = re.search(pattern, question, re.I)
        if match:
            end = re.split(r"\s+(?:with|and|for|via|through)\b", _clean(match.group("end")), maxsplit=1, flags=re.I)[0]
            results = [
                (_clean(match.group("start")), _clean(end), match.start("start"), match.end("end")),
            ]
            break
    return results


def _anchor(question: str) -> list[tuple[str, int, int, str]]:
    results = []
    for pattern in (
        r"(?:fan of|recommend(?:ation)?s? (?:for|to) a fan of)\s+(?P<value>[^,;!?\n]+)",
        r"(?:similar to|close to|like|same vein as|same as|in the vein of|analogue of|analogous to|resembles?)\s+(?P<value>[^,;!?\n]+)",
        r"(?P<value>[^、。]+?)(?:に似|と似|に近い|みたい|っぽい)",
        r"(?P<value>[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)*)\s+(?:has|have)\s+a\s+similar",
    ):
        for match in re.finditer(pattern, question, re.I):
            value = _clean(match.group("value"))
            if value.casefold() in {"it", "this", "that", "these", "those", "作品", "もの"}:
                # Pronoun: fall back to the first proper-noun phrase in the question.
                proper = re.search(
                    r"\b([A-Z][A-Za-z.'-]+(?:\s+(?:v\.?|van|de|von|[A-Z][A-Za-z.'-]+))*)",
                    question,
                )
                if proper:
                    results.append((_clean(proper.group(1)), proper.start(1), proper.end(1), "anchor-pronoun"))
            elif value:
                results.append((value, match.start("value"), match.end("value"), "anchor"))
    return results


def _string_patterns(question: str, name: str) -> list[tuple[str, int, int, str]]:
    if name in {"category", "genre"}:
        return _category(question)
    if name == "team":
        return _team(question)
    if name == "topic":
        return _topic(question)
    if name == "start":
        return _start(question)
    if name == "anchor":
        return _anchor(question)
    patterns: dict[str, tuple[str, ...]] = {
        "left": (
            r"both\s+(?P<value>[^,;!?\n]+?)\s+and\s+",
            r"link(?:s|ed|ing)?\s+(?P<value>[^,;!?\n]+?)\s+and\s+",
            r"(?P<value>[^,;!?\n]+?)\s+and\s+",
        ),
        "right": (
            r"both\s+[^,;!?\n]+?\s+and\s+(?P<value>[^,;!?\n]+)",
            r"link(?:s|ed|ing)?\s+[^,;!?\n]+?\s+and\s+(?P<value>[^,;!?\n]+)",
            r"(?P<value>[^,;!?\n]+)$",
        ),
        "a": (
            r"both\s+(?P<value>[^,;!?\n]+?)\s+and\s+",
            r"link(?:s|ed|ing)?\s+(?P<value>[^,;!?\n]+?)\s+and\s+",
        ),
        "b": (
            r"both\s+[^,;!?\n]+?\s+and\s+(?P<value>[^,;!?\n]+)",
            r"link(?:s|ed|ing)?\s+[^,;!?\n]+?\s+and\s+(?P<value>[^,;!?\n]+)",
        ),
        "query": (
            r"['\"](?P<value>[^'\"]+)['\"]",
            r"(?:looking for|search(?:ing)? for)\s+(?P<value>.+?)\s+(?:movies?|films?|works?|documents?)$",
            r"(?:about|with|featuring|involving|set in|mention(?:s|ing)?|discussing|covering|deal(?:s|ing)? with)\s+(?P<value>[^,;!?\n]+)",
            r"(?P<value>[^、。]+?)(?:が出てくる|が登場する|について|を検索|を含む)",
        ),
        "text": (
            r"['\"](?P<value>[^'\"]+)['\"]",
            r"(?:looking for|search(?:ing)? for)\s+(?P<value>.+?)\s+(?:movies?|films?|works?|documents?)$",
            r"(?:about|with|featuring|involving|set in|mention(?:s|ing)?|discussing|covering|deal(?:s|ing)? with)\s+(?P<value>[^,;!?\n]+)",
            r"(?P<value>[^、。]+?)(?:が出てくる|が登場する|について|を検索|を含む)",
        ),
    }
    results = []
    for pattern in patterns.get(name, ()):
        for match in re.finditer(pattern, question, re.I):
            value = _clean(match.group("value"))
            if value:
                results.append((value, match.start("value"), match.end("value"), name))
    return results


def extract_slots(question: str, card: OperationCard) -> SlotExtraction:
    parameters = list(card.parameters)
    names = [parameter.name for parameter in parameters]
    values: dict[str, SlotValue] = {}
    numeric_from_to = all(
        parameter.type == "int"
        for parameter in parameters
        if parameter.name in {"from", "to"}
    )
    if any(name in names for name in ("year_from", "year_to")) or (
        {"from", "to"} <= set(names) and numeric_from_to
    ):
        values.update(_range_values(question, parameters))
    string_from_to = (
        {"from", "to"} <= set(names)
        and all(
            parameter.type in {"string", "any"}
            for parameter in parameters
            if parameter.name in {"from", "to"}
        )
    )
    if string_from_to:
        pair = _from_to(question)
        if pair:
            start_value, end_value, start, end = pair[0]
            values["from"] = SlotValue("from", start_value, start_value, start, end, "from-to")
            values["to"] = SlotValue("to", end_value, end_value, start, end, "from-to")
    for parameter in parameters:
        if parameter.name in values:
            continue
        if parameter.name in {"hops", "depth"} and parameter.type == "int":
            value = _hops(question, parameter)
            if value:
                values[parameter.name] = value
            continue
        if parameter.type not in {"string", "any"}:
            continue
        candidates = _string_patterns(question, parameter.name)
        if not candidates:
            continue
        normalized = {_clean(candidate[0]).casefold() for candidate in candidates}
        shortest = min(candidates, key=lambda candidate: len(_clean(candidate[0])))
        shortest_value = _clean(shortest[0]).casefold()
        contained = all(shortest_value in _clean(candidate[0]).casefold() for candidate in candidates)
        if len(normalized) == 1 or contained:
            value, start, end, rule = shortest
            values[parameter.name] = SlotValue(parameter.name, _clean(value), _clean(value), start, end, rule)
        elif len(normalized) > 1:
            value, start, end, rule = shortest
            values[parameter.name] = SlotValue(parameter.name, _clean(value), _clean(value), start, end, rule + "-ambiguous")
    missing = [
        parameter.name
        for parameter in parameters
        if parameter.required and parameter.name not in values
    ]
    ambiguous = [
        name for name, value in values.items() if value.rule.endswith("-ambiguous")
    ]
    return SlotExtraction(operation=card.id, values=values, missing=missing, ambiguous=ambiguous)
