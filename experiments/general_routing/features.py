"""Named features for the schema-conditioned operation reranker.

The feature set is intentionally transparent and generic: it must work on unseen domains and unseen
wording, so every cue is keyed by the operation-card contract (parameter names/types, description
phrasing), never by a generated domain name or operation id.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from context import OperationCard, RoutingContext
from evaluate import build_scores, tokens

YEAR = re.compile(r"(?:19|20)\d{2}")
DECADE = re.compile(r"(?:19|20)\d{2}年代")
NUMBER = re.compile(r"\b\d+\b")
RANGE_WORDS = ("between", "from", "through", "since", "after", "before", "年", "年代", "以降",
               "以前", "から", "まで", "〜", "～")

# Cues are generic question words associated with a parameter contract name.
PARAMETER_CUES: dict[str, set[str]] = {
    "year_from": {"between", "from", "through", "since", "after", "before", "released", "year"},
    "year_to": {"between", "to", "through", "before", "year"},
    "category": {"category", "genre", "type", "kind", "in"},
    "text": {"about", "mention", "mentions", "description", "talk", "search", "keyword", "show"},
    "anchor": {"similar", "resemble", "like", "close", "similarity"},
    "left": {"both", "common", "shared", "link", "and"},
    "right": {"both", "common", "shared", "link", "and"},
    "start": {"starting", "from", "reachable", "reach", "follow", "downstream", "via"},
    "hops": {"hops", "hop", "depth", "steps", "within"},
    "topic": {"about", "on", "topic", "mention"},
    "team": {"team", "read", "readable", "accessible", "can"},
}

# Japanese cues are matched as substrings because the tokenizer keeps CJK characters separate.
JA_PARAMETER_CUES: dict[str, tuple[str, ...]] = {
    "year_from": ("年", "年代", "以降", "以前", "から", "〜", "～"),
    "year_to": ("年", "年代", "まで", "以前", "〜", "～"),
    "category": ("ジャンル", "カテゴリ", "種類"),
    "text": ("検索", "本文", "全文", "含む", "書か", "話題", "について", "触れ"),
    "anchor": ("似", "近い", "雰囲気", "同様", "っぽ"),
    "left": ("両方", "共通", "どちらも", "関わ"),
    "right": ("両方", "共通", "どちらも", "関わ"),
    "start": ("から", "起点", "到達", "たど"),
    "hops": ("ホップ", "段", "回", "以内"),
    "topic": ("について", "話題", "関する", "触れ"),
    "team": ("チーム", "読め", "閲覧", "アクセス", "メンバー"),
}
JA_SHAPE_CUES: dict[str, tuple[str, ...]] = {
    "similar": ("似", "近い", "雰囲気", "同様", "っぽ"),
    "shared": ("両方", "共通", "どちらも", "関わ"),
    "reach": ("到達", "たど", "ホップ", "段", "回", "経由"),
    "access": ("読め", "閲覧", "アクセス", "メンバー", "チーム"),
    "search": ("検索", "本文", "全文", "含む", "書か", "話題", "について", "触れ"),
    "filter": ("年", "年代", "以降", "以前", "ジャンル", "カテゴリ", "〜", "～"),
}

# Description phrases that identify a structural operation shape.
SHAPE_CUES: dict[str, set[str]] = {
    "similar": {"similar", "resemble", "like", "close"},
    "shared": {"both", "common", "shared", "link", "two"},
    "reach": {"reach", "reachable", "path", "hop", "depth", "downstream", "follow"},
    "access": {"read", "readable", "access", "team", "member"},
    "search": {"search", "text", "mention", "description", "about", "talk", "keyword"},
    "filter": {"year", "category", "genre", "range", "filter", "released"},
}

# Generic question cues for structural shapes.
QUESTION_CUES: dict[str, set[str]] = {
    "similar": {"similar", "resemble", "like", "close"},
    "shared": {"both", "common", "shared", "link", "and"},
    "reach": {"reach", "reachable", "path", "hop", "hops", "depth", "downstream", "via", "through", "within"},
    "access": {"read", "readable", "access", "accessible", "team", "can"},
    "search": {"about", "mention", "mentions", "description", "talk", "search", "keyword", "show"},
    "filter": {"between", "from", "through", "released", "year", "category", "genre", "in"},
}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    schema_free: bool


FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("bias", True),
    FeatureSpec("lexical", True),
    FeatureSpec("description_overlap", True),
    FeatureSpec("id_overlap", True),
    FeatureSpec("question_len", True),
    FeatureSpec("card_len", True),
    FeatureSpec("numeric_cue", True),
    FeatureSpec("year_cue", True),
    FeatureSpec("decade_cue", True),
    FeatureSpec("range_cue", True),
    FeatureSpec("schema_label_overlap", False),
    FeatureSpec("parameter_name_overlap", False),
    FeatureSpec("parameter_cue_coverage", False),
    FeatureSpec("parameter_cue_count", False),
    FeatureSpec("has_year_parameter", False),
    FeatureSpec("year_interaction", False),
    FeatureSpec("shape_similar", False),
    FeatureSpec("shape_shared", False),
    FeatureSpec("shape_reach", False),
    FeatureSpec("shape_access", False),
    FeatureSpec("shape_search", False),
    FeatureSpec("shape_filter", False),
    FeatureSpec("ja_shape_hit", False),
    FeatureSpec("ja_parameter_cue_coverage", False),
    FeatureSpec("parameter_count", False),
)
FEATURE_NAMES = tuple(spec.name for spec in FEATURES)
SCHEMA_FREE_NAMES = tuple(spec.name for spec in FEATURES if spec.schema_free)


def _has_cue(word_tokens: set[str], cue: set[str]) -> bool:
    return bool(word_tokens & cue)


def _overlap(left: set[str], right: set[str], denominator: int) -> float:
    if not right:
        return 0.0
    return len(left & right) / max(1, denominator)


def schema_words(context: RoutingContext) -> set[str]:
    words: set[str] = set()
    for label in context.schema.labels:
        words.update(tokens(label.name))
        for name, _ in label.properties:
            words.update(tokens(name))
    for edge in context.schema.edges:
        words.update(tokens(edge.name))
    return words


def extract(
    question: str,
    context: RoutingContext,
    card: OperationCard,
    lexical: float,
    mode: str = "schema_conditioned",
) -> dict[str, float]:
    """Return named features for one (question, operation card) pair."""
    question_tokens = set(tokens(question))
    card_tokens = set(tokens(f"{card.id} {card.description}"))
    description_tokens = set(tokens(card.description))
    parameter_tokens = set()
    cue_hits = 0
    ja_cue_hits = 0
    cue_total = 0
    lowered = question.lower()
    for parameter in card.parameters:
        parameter_tokens.update(tokens(parameter.name))
        cues = PARAMETER_CUES.get(parameter.name, set(tokens(parameter.name)))
        cue_total += 1
        cue_hits += int(_has_cue(question_tokens, cues))
        ja_cue_hits += int(
            any(cue in lowered for cue in JA_PARAMETER_CUES.get(parameter.name, ()))
        )
    shape_values = {}
    ja_shape_hits = 0
    for shape, cues in SHAPE_CUES.items():
        question_cue = _has_cue(question_tokens, QUESTION_CUES[shape])
        ja_question_cue = any(cue in lowered for cue in JA_SHAPE_CUES[shape])
        ja_shape_hits += int(ja_question_cue)
        description_cue = _has_cue(description_tokens, cues)
        shape_values[shape] = float((question_cue or ja_question_cue) and description_cue)
    year_cue = float(bool(YEAR.search(question)))
    decade_cue = float(bool(DECADE.search(question)))
    range_cue = float(
        bool(YEAR.search(question) or DECADE.search(question))
        and any(word in lowered for word in RANGE_WORDS)
    )
    numbers = NUMBER.findall(question)
    has_year_parameter = float(
        any(parameter.name in {"year_from", "year_to"} for parameter in card.parameters)
    )
    values = {
        "bias": 1.0,
        "lexical": lexical,
        "description_overlap": _overlap(question_tokens, description_tokens, len(question_tokens)),
        "id_overlap": _overlap(question_tokens, set(tokens(card.id)), len(question_tokens)),
        "question_len": min(1.0, len(question_tokens) / 16.0),
        "card_len": min(1.0, len(card_tokens) / 24.0),
        "numeric_cue": min(1.0, len(numbers) / 2.0),
        "year_cue": year_cue,
        "decade_cue": decade_cue,
        "range_cue": range_cue,
        "schema_label_overlap": _overlap(
            question_tokens, schema_words(context), len(question_tokens)
        ),
        "parameter_name_overlap": _overlap(
            question_tokens, parameter_tokens, len(question_tokens)
        ),
        "parameter_cue_coverage": cue_hits / cue_total if cue_total else 0.0,
        "parameter_cue_count": min(1.0, cue_hits / 2.0),
        "has_year_parameter": has_year_parameter,
        "year_interaction": year_cue * has_year_parameter,
        "shape_similar": shape_values["similar"],
        "shape_shared": shape_values["shared"],
        "shape_reach": shape_values["reach"],
        "shape_access": shape_values["access"],
        "shape_search": shape_values["search"],
        "shape_filter": shape_values["filter"],
        "ja_shape_hit": min(1.0, ja_shape_hits / 3.0),
        "ja_parameter_cue_coverage": ja_cue_hits / cue_total if cue_total else 0.0,
        "parameter_count": min(1.0, len(card.parameters) / 3.0),
    }
    if mode == "schema_free":
        return {name: values[name] for name in SCHEMA_FREE_NAMES}
    if mode != "schema_conditioned":
        raise ValueError(f"unknown feature mode {mode!r}")
    return values


def context_features(
    question: str, context: RoutingContext, mode: str = "schema_conditioned"
) -> tuple[list[str], list[list[float]]]:
    """Feature vectors for every operation card, plus the card ids."""
    cards = list(context.operations)
    lexical = build_scores(question, cards, include_id=True)
    names = list(FEATURE_NAMES if mode == "schema_conditioned" else SCHEMA_FREE_NAMES)
    vectors = [
        [extract(question, context, card, score, mode)[name] for name in names]
        for card, score in zip(cards, lexical, strict=True)
    ]
    return [card.id for card in cards], vectors
