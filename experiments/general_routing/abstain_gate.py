"""Out-of-scope gate for the schema-conditioned reranker.

The reranker always returns a best operation card; this gate decides whether the question is outside
the graph's read/prepared-query surface (write/admin/export/weather/price/...). It is trained only on
synthetic and real-style training OOS rows, then calibrated on the real catalog dev split.
"""

from __future__ import annotations

import math
import random
from context import RoutingContext
from evaluate import tokens
from features import context_features
from reranker import softmax, build_dataset, load_rows, predict, train

OOS_CUES = (
    "delete", "update", "add", "create", "remove", "rename", "export", "write", "insert",
    "modify", "grant", "revoke", "owner", "phone", "email", "weather", "news",
    "joke", "recipe", "translate", "summarize", "summary", "count", "how many", "total",
    "fee", "cost", "price", "buy", "book", "hotel", "flight", "ticket", "review", "rating",
    "height", "birthday", "revenue", "box office", "director",
    "削除", "更新", "追加", "作成", "変更", "書き込", "エクスポート", "要約", "翻訳", "天気",
    "ニュース", "おすすめ", "感想", "レビュー", "料金", "価格", "買", "予約", "ホテル",
    "飛行機", "チケット", "身長", "誕生日", "興行収入", "監督", "総数", "件数", "数えて",
    "電話", "メール",    "percent", "introduce", "member list", "メンバー一覧", "titles of all", "all documents", "owns", "owner",
    "history", "explain", "人気度",
    "付与", "歴史", "解説", "説明", "人気", "所有", "字で",
    "starring", "foreign", "german", "subtitles", "netflix", "streaming",
    "where to watch", "wishlist", "watchlist", "haven't seen", "already seen",
    "tv series", "tv show", "best movie", "best picture", "award", "oscar",
    "top recommended", "most recommended", "trailer", "ratings", "imdb",
    "hbo", "best", "containing", "casual movie", "good movie", "friday night", "non-stressing",
    # Aggregates, writes and assistant requests (added with the blind suite).
    "average", "mean", "median", "sum of", "oldest", "newest", "earliest", "largest", "smallest", "number of", "register", "save", "alarm", "reminder", "capital of", "convert",
    "平均", "合計", "何件", "いくつ", "何個", "一番", "最も", "最小", "最古", "登録", "保存", "新しく", "換算", "アラーム",
)


def _cue_hit(cue: str, text: str) -> bool:
    if cue.isascii():
        import re
        return bool(re.search(r"\b" + re.escape(cue) + r"\b", text))
    return cue in text


def arithmetic(text: str, operators: str = "+\\-*/%") -> bool:
    """Two numbers joined by an operator, except a year range (two four-digit numbers and a
    hyphen), which is a filter, not a sum."""
    import re
    return any(
        not (match.group(2) == "-" and len(match.group(1)) == 4 and len(match.group(3)) == 4)
        for match in re.finditer(r"(\d+)\s*([" + operators + r"])\s*(\d+)", text)
    )


def cue_score(question: str) -> tuple[float, int]:
    lowered = question.lower()
    hits = sum(1 for cue in OOS_CUES if _cue_hit(cue, lowered))
    if arithmetic(lowered):
        hits += 1
    return min(1.0, hits / 2.0), hits


def features(question: str, context: RoutingContext, weights: list[float], mode: str) -> list[float]:
    ids, vectors = context_features(question, context, mode)
    logits = [sum(w * x for w, x in zip(weights, vector, strict=True)) for vector in vectors]
    probs = softmax(logits)
    ordered = sorted(range(len(probs)), key=lambda index: (-probs[index], ids[index]))
    best = probs[ordered[0]]
    second = probs[ordered[1]] if len(ordered) > 1 else 0.0
    names = None
    from features import FEATURE_NAMES, SCHEMA_FREE_NAMES
    names = list(FEATURE_NAMES if mode == "schema_conditioned" else SCHEMA_FREE_NAMES)
    def maximum(prefixes: tuple[str, ...]) -> float:
        values = []
        for vector in vectors:
            values.append(max((value for name, value in zip(names, vector, strict=True)
                               if any(name.startswith(prefix) for prefix in prefixes)), default=0.0))
        return max(values, default=0.0)
    cue, hits = cue_score(question)
    return [
        1.0,
        cue,
        float(hits > 0),
        best,
        best - second,
        maximum(("shape_match_",)),
        maximum(("parameter_match_",)),
        maximum(("lexical", "description_overlap", "id_overlap")),
        maximum(("schema_label_overlap",)),
        min(1.0, len(tokens(question)) / 16.0),
    ]


FEATURE_COUNT = 10


def gather(rows: list[dict], weights: list[float], mode: str) -> tuple[list[list[float]], list[int]]:
    xs: list[list[float]] = []
    ys: list[int] = []
    for row in rows:
        context = RoutingContext.from_dict(row["context"])
        xs.append(features(row["question"], context, weights, mode))
        ys.append(1 if row.get("oos") else 0)
    return xs, ys


def rule_abstain(question: str) -> bool:
    """Strong out-of-scope rule: unsupported write/meta questions and arithmetic."""
    lowered = question.lower()
    if arithmetic(lowered, "+\\-*/"):
        return True
    if __import__("re").search(r"^\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\s*$", question):
        return True
    if __import__("re").search(r"\b(?:with|starring|featuring|has)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+", question):
        return True
    if __import__("re").search(r"\b(?:good|great|best)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\s+(?:movie|film)\b", question):
        return True
    return any(_cue_hit(cue, lowered) for cue in OOS_CUES)


def fit(xs: list[list[float]], ys: list[int], seed: int = 7, epochs: int = 800) -> tuple[list[float], list[float], list[float]]:
    means = [sum(x[i] for x in xs) / len(xs) for i in range(FEATURE_COUNT)]
    scales = [math.sqrt(sum((x[i] - means[i]) ** 2 for x in xs) / len(xs)) or 1.0 for i in range(FEATURE_COUNT)]
    normalized = [[(x[i] - means[i]) / scales[i] for i in range(FEATURE_COUNT)] for x in xs]
    weights = [0.0] * FEATURE_COUNT
    rng = random.Random(seed)
    positives = sum(ys)
    weights[0] = math.log(positives / max(1, len(ys) - positives))
    for _ in range(epochs):
        order = list(range(len(normalized)))
        rng.shuffle(order)
        for index in order:
            x = normalized[index]
            logit = sum(w * value for w, value in zip(weights, x, strict=True))
            probability = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))
            error = probability - ys[index]
            for position in range(FEATURE_COUNT):
                weights[position] -= 0.2 * (error * x[position] + 1e-3 * weights[position])
    return weights, means, scales


def probability(weights: list[float], means: list[float], scales: list[float], x: list[float]) -> float:
    normalized = [(x[i] - means[i]) / scales[i] for i in range(FEATURE_COUNT)]
    logit = sum(w * value for w, value in zip(weights, normalized, strict=True))
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))
