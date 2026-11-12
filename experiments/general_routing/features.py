"""Named features for the schema/catalog-conditioned operation reranker.

The feature set must generalise across operation catalogs, so every cue is keyed by the generic
operation *shape* (filter, search, similar, shared, reach, access) and by the card's parameter
contract, never by a generated domain name or operation id. Japanese and English cues are separate
inputs so the same weights can serve both languages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from context import OperationCard, RoutingContext
from evaluate import build_scores, tokens

YEAR = re.compile(r"(?:19|20)\d{2}")
DECADE = re.compile(r"(?:19|20)\d{2}年代")
NUMBER = re.compile(r"\b\d+\b")
RANGE_WORDS = (
    "between", "from", "through", "since", "after", "before", "released", "recent", "old",
    "new", "年", "年代", "以降", "以前", "から", "まで", "〜", "～", "最近", "古い", "新しい",
)

PARAMETER_CUES: dict[str, set[str]] = {
    "year_from": {"between", "from", "through", "since", "after", "before", "released", "year"},
    "year_to": {"between", "to", "through", "before", "year"},
    "category": {"category", "genre", "type", "kind", "in"},
    "text": {"about", "mention", "mentions", "description", "talk", "search", "keyword", "show"},
    "anchor": {"similar", "resemble", "like", "close", "similarity"},
    "query": {"search", "about", "mention", "text", "keyword", "similar", "read", "access"},
    "left": {"both", "common", "shared", "link", "and"},
    "right": {"both", "common", "shared", "link", "and"},
    "from": {"between", "from", "through", "since", "after", "before", "year", "path", "shortest"},
    "to": {"between", "to", "through", "before", "year", "path", "shortest"},
    "start": {"starting", "from", "reachable", "reach", "follow", "downstream", "via", "citation"},
    "hops": {"hops", "hop", "depth", "steps", "within", "levels", "layers"},
    "depth": {"depth", "levels", "layers", "hops", "steps"},
    "topic": {"about", "on", "topic", "mention"},
    "team": {"team", "read", "readable", "accessible", "can"},
    "a": {"both", "common", "shared", "link", "and"},
    "b": {"both", "common", "shared", "link", "and"},
    "genre": {"category", "genre", "type", "kind", "in"},
}

JA_PARAMETER_CUES: dict[str, tuple[str, ...]] = {
    "year_from": ("年", "年代", "以降", "以前", "から", "〜", "～", "最近", "古い", "新しい"),
    "year_to": ("年", "年代", "まで", "以前", "〜", "～"),
    "category": ("ジャンル", "カテゴリ", "種類"),
    "genre": ("ジャンル", "カテゴリ", "種類"),
    "text": ("検索", "本文", "全文", "含む", "書か", "話題", "について", "触れ", "出てくる", "舞台"),
    "query": ("検索", "本文", "全文", "含む", "書か", "話題", "について", "触れ", "似", "読め"),
    "anchor": ("似", "近い", "雰囲気", "同様", "っぽ", "みたい"),
    "left": ("両方", "共通", "どちらも", "関わ", "一緒"),
    "right": ("両方", "共通", "どちらも", "関わ", "一緒"),
    "from": ("から", "起点", "間", "最短", "道筋"),
    "to": ("まで", "間", "最短", "道筋"),
    "start": ("から", "起点", "到達", "たど", "引用", "参考文献", "リンク"),
    "hops": ("ホップ", "段", "回", "以内", "階層", "レベル", "深さ"),
    "depth": ("階層", "レベル", "深さ", "段"),
    "topic": ("について", "話題", "関する", "触れ"),
    "team": ("チーム", "読め", "閲覧", "アクセス", "メンバー"),
    "a": ("両方", "共通", "どちらも", "関わ", "一緒"),
    "b": ("両方", "共通", "どちらも", "関わ", "一緒"),
}

SHAPE_CUES: dict[str, set[str]] = {
    "similar": {"similar", "resemble", "like", "close", "analogue", "vein"},
    "shared": {"both", "common", "shared", "link", "two", "connect"},
    "reach": {"reach", "reachable", "path", "hop", "depth", "downstream", "follow", "chain",
              "citation", "references", "levels", "layers", "shortest"},
    "access": {"read", "readable", "access", "accessible", "team", "member", "allowed"},
    "search": {"search", "text", "mention", "description", "about", "talk", "keyword", "full-text"},
    "filter": {"year", "category", "genre", "range", "filter", "released", "decade", "recent",
               "action", "adventure", "animation", "anime", "comedy", "comedies", "crime",
               "documentary", "documentaries", "drama", "dramas", "family", "fantasy", "horror",
               "musical", "mystery", "romance", "romantic", "sci-fi", "science", "fiction",
               "thriller", "thrillers", "war", "western", "noir"},
    "path": {"shortest", "path", "between", "chain", "minimum", "connect"},
}

QUESTION_CUES: dict[str, set[str]] = {
    "similar": {"similar", "resemble", "like", "close", "analogue", "vein", "feel"},
    "shared": {"both", "common", "shared", "link", "and", "cast", "appear", "together"},
    "reach": {"reach", "reaches", "reachable", "path", "hop", "hops", "depth", "downstream",
              "via", "through", "within", "above", "edges", "from", "citation", "citations",
              "references", "chain", "levels", "layers", "follow", "trace", "series", "sequel"},
    "access": {"read", "readable", "accessible", "team", "can", "available", "allowed", "permission"},
    "search": {"about", "mention", "mentions", "description", "talk", "search", "keyword",
               "show", "discussing", "covers", "whose", "plot", "story", "setting", "set",
               "explosions", "effects", "twist", "ending", "theme", "themes", "symbolism",
               "symbolic", "metaphor", "esoteric"},
    "filter": {"between", "from", "through", "released", "year", "category", "genre", "in",
               "recent", "old", "new", "decade", "period", "action", "adventure", "animation",
               "anime", "comedy", "comedies", "crime", "documentary", "documentaries", "drama",
               "dramas", "family", "fantasy", "horror", "musical", "mystery", "romance",
               "romantic", "sci-fi", "science", "fiction", "thriller", "thrillers", "war",
               "western", "noir"},
    "path": {"shortest", "minimum", "between", "connect"},
}

JA_SHAPE_CUES: dict[str, tuple[str, ...]] = {
    "similar": ("似", "近い", "雰囲気", "同様", "っぽ", "みたい", "ような"),
    "shared": ("両方", "共通", "どちらも", "関わ", "一緒", "共演", "つながり"),
    "reach": ("到達", "たど", "ホップ", "段", "回", "経由", "引用", "参考文献", "リンク",
              "階層", "レベル", "深さ", "先", "続編", "シリーズ", "順番", "出発点"),
    "access": ("読め", "閲覧", "アクセス", "メンバー", "チーム", "見られ", "公開"),
    "search": ("検索", "本文", "全文", "含む", "書か", "話題", "について", "触れ", "出てくる",
               "舞台", "登場", "話", "内容"),
    "filter": ("年", "年代", "以降", "以前", "ジャンル", "カテゴリ", "〜", "～", "最近",
               "古い", "新しい", "ホラー", "アクション", "ドラマ"),
    "path": ("最短", "道筋", "結ぶ", "間", "つなぐ"),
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
    FeatureSpec("numeric_cue", True),
    FeatureSpec("year_cue", True),
    FeatureSpec("decade_cue", True),
    FeatureSpec("range_cue", True),
    FeatureSpec("schema_label_overlap", False),
    FeatureSpec("parameter_name_overlap", False),
    FeatureSpec("parameter_cue_coverage", False),
    FeatureSpec("parameter_cue_count", False),
    FeatureSpec("ja_parameter_cue_coverage", False),
    FeatureSpec("has_year_parameter", False),
    FeatureSpec("year_interaction", False),
    FeatureSpec("shape_match_similar", False),
    FeatureSpec("shape_match_shared", False),
    FeatureSpec("shape_match_reach", False),
    FeatureSpec("shape_match_access", False),
    FeatureSpec("shape_match_search", False),
    FeatureSpec("shape_match_filter", False),
    FeatureSpec("shape_match_path", False),
    FeatureSpec("parameter_match_range", False),
    FeatureSpec("parameter_match_text", False),
    FeatureSpec("parameter_match_anchor", False),
    FeatureSpec("parameter_match_path", False),
    FeatureSpec("parameter_match_reach", False),
    FeatureSpec("parameter_match_access", False),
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


def _parameter_shape(card: OperationCard) -> dict[str, float]:
    names = {parameter.name for parameter in card.parameters}
    types = {parameter.name: parameter.type for parameter in card.parameters}
    size = len(card.parameters)
    has_range = bool(names & {"year_from", "year_to"}) or (
        {"from", "to"} <= names and all(types.get(name) == "int" for name in ("from", "to"))
    )
    has_text = bool(names & {"text", "query"})
    has_anchor = bool(names & {"anchor"})
    two_entities = size >= 2 and sum(types.get(name) == "string" for name in names) >= 2
    has_reach = bool(names & {"start", "hops", "depth"}) or ("from" in names and "to" not in names)
    has_path = (
        {"from", "to"} <= names
        and all(types.get(name) in {"string", "any"} for name in ("from", "to"))
    ) or "shortest" in card.description.lower() or "path" in card.description.lower()
    has_access = bool(names & {"team", "topic"})
    return {
        "parameter_shape_range": float(has_range),
        "parameter_shape_text": float(has_text),
        "parameter_shape_anchor": float(has_anchor),
        "parameter_shape_reach": float(has_reach),
        "parameter_shape_path": float(has_path),
        "parameter_shape_access": float(has_access),
    }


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
    lowered = question.lower()
    parameter_tokens = set()
    cue_hits = 0
    ja_cue_hits = 0
    cue_total = 0
    for parameter in card.parameters:
        parameter_tokens.update(tokens(parameter.name))
        cues = PARAMETER_CUES.get(parameter.name, set(tokens(parameter.name)))
        cue_total += 1
        cue_hits += int(_has_cue(question_tokens, cues))
        ja_cue_hits += int(
            any(cue in lowered for cue in JA_PARAMETER_CUES.get(parameter.name, ()))
        )
    question_shape = {}
    card_shape = {}
    for shape, cues in SHAPE_CUES.items():
        question_shape[shape] = float(
            _has_cue(question_tokens, QUESTION_CUES[shape])
            or any(cue in lowered for cue in JA_SHAPE_CUES[shape])
        )
        card_shape[shape] = float(_has_cue(description_tokens, cues))
    year_cue = float(bool(YEAR.search(question)))
    decade_cue = float(bool(DECADE.search(question)))
    range_cue = float(
        bool(YEAR.search(question) or DECADE.search(question))
        and any(word in lowered for word in RANGE_WORDS)
    )
    has_year_parameter = float(
        any(parameter.name in {"year_from", "year_to"} for parameter in card.parameters)
    )
    values = {
        "bias": 1.0,
        "lexical": lexical,
        "description_overlap": _overlap(question_tokens, description_tokens, len(question_tokens)),
        "id_overlap": _overlap(question_tokens, set(tokens(card.id)), len(question_tokens)),
        "question_len": min(1.0, len(question_tokens) / 16.0),
        "numeric_cue": min(1.0, len(NUMBER.findall(question)) / 2.0),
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
        "ja_parameter_cue_coverage": ja_cue_hits / cue_total if cue_total else 0.0,
        "has_year_parameter": has_year_parameter,
        "year_interaction": year_cue * has_year_parameter,
        **{
            f"shape_match_{shape}": question_shape[shape] * card_shape[shape]
            for shape in SHAPE_CUES
        },
        **{
            f"parameter_match_{name.removeprefix('parameter_shape_')}": value
            * question_shape[{"range": "filter", "text": "search", "anchor": "similar",
                              "path": "path", "reach": "reach", "access": "access"}[name.removeprefix("parameter_shape_")]]
            for name, value in _parameter_shape(card).items()
        },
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
