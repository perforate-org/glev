"""Lexical control arm for the general routing benchmark.

Usage (from the repository root or this directory):
    python3 experiments/general_routing/evaluate.py --seed 7

The baseline ranks operation cards by idf-weighted token overlap with the question and abstains
below a threshold tuned on the dev domain. It is intentionally simple: it measures how far plain
surface matching gets on held-out schemas, not what the eventual schema-conditioned model should do.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from context import OperationCard, RoutingContext, operation_text

TOKEN = re.compile(r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u9fff]")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "between", "both", "by", "can", "do", "does",
    "for", "from", "in", "is", "it", "me", "of", "on", "or", "that", "the", "their", "to",
    "which", "who", "with", "within", "appear", "find", "list", "show", "tell",
}


def tokens(text: str) -> list[str]:
    return [token for token in TOKEN.findall(text.lower()) if token not in STOPWORDS]


def card_text(card: OperationCard, include_id: bool = True) -> str:
    text = operation_text(card)
    if include_id:
        return text
    return text.split(". ", 1)[1] if ". " in text else text


def build_scores(question: str, cards: list[OperationCard], include_id: bool) -> list[float]:
    query = tokens(question)
    documents = [tokens(card_text(card, include_id)) for card in cards]
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(set(document))
    total = len(documents)
    scores = []
    for document in documents:
        counts = Counter(document)
        matched = 0.0
        possible = 0.0
        for token in set(query):
            idf = math.log((total + 1) / (document_frequency[token] + 1)) + 1.0
            possible += idf
            if counts[token]:
                matched += idf
        scores.append(matched / possible if possible else 0.0)
    return scores


def rank(question: str, context: RoutingContext, include_id: bool = True) -> list[tuple[str, float]]:
    cards = list(context.operations)
    scores = build_scores(question, cards, include_id)
    return sorted(
        ((card.id, score) for card, score in zip(cards, scores, strict=True)),
        key=lambda item: (-item[1], item[0]),
    )


def metrics(rows: list[dict], include_id: bool = True) -> dict:
    in_domain = [row for row in rows if not row.get("oos")]
    oos = [row for row in rows if row.get("oos")]
    ranks = []
    for row in in_domain:
        context = RoutingContext.from_dict(row["context"])
        ordered = rank(row["question"], context, include_id)
        ids = [operation_id for operation_id, _ in ordered]
        ranks.append(ids.index(row["expected_op"]) + 1 if row["expected_op"] in ids else len(ids) + 1)
    total = max(1, len(ranks))
    return {
        "examples": len(rows),
        "in_domain": len(in_domain),
        "oos": len(oos),
        "top1": sum(rank_value <= 1 for rank_value in ranks) / total,
        "top3": sum(rank_value <= 3 for rank_value in ranks) / total,
        "top5": sum(rank_value <= 5 for rank_value in ranks) / total,
        "mrr": sum(1.0 / rank_value for rank_value in ranks) / total,
        "_ranks": ranks,
    }


def adjust_abstain(rows: list[dict], include_id: bool, threshold: float) -> dict:
    in_domain = [row for row in rows if not row.get("oos")]
    oos = [row for row in rows if row.get("oos")]
    correct = 0
    for row in in_domain:
        context = RoutingContext.from_dict(row["context"])
        best = max(score for _, score in rank(row["question"], context, include_id))
        correct += best >= threshold
    abstained = 0
    for row in oos:
        context = RoutingContext.from_dict(row["context"])
        best = max(score for _, score in rank(row["question"], context, include_id))
        abstained += best < threshold
    return {
        "threshold": threshold,
        "in_domain_pass": correct / max(1, len(in_domain)),
        "oos_abstain": abstained / max(1, len(oos)),
        "balanced": (correct / max(1, len(in_domain)) + abstained / max(1, len(oos))) / 2.0,
    }


def best_threshold(rows: list[dict], include_id: bool) -> dict:
    values = []
    for row in rows:
        context = RoutingContext.from_dict(row["context"])
        values.append(max(score for _, score in rank(row["question"], context, include_id)))
    candidates = sorted(set(values))
    best = None
    for threshold in candidates:
        result = adjust_abstain(rows, include_id, threshold)
        if best is None or result["balanced"] > best["balanced"]:
            best = result
    return best or {"threshold": 0.0, "balanced": 0.0, "in_domain_pass": 0.0, "oos_abstain": 0.0}


def per_domain(rows: list[dict], include_id: bool) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if not row.get("oos"):
            grouped[row["domain"]].append(row)
    return {domain: metrics(items, include_id)["top1"] for domain, items in sorted(grouped.items())}


def random_control(rows: list[dict], seed: int) -> dict:
    rng = random.Random(seed)
    correct = 0
    for row in rows:
        if row.get("oos"):
            continue
        context = RoutingContext.from_dict(row["context"])
        ids = [card.id for card in context.operations]
        rng.shuffle(ids)
        correct += ids[0] == row["expected_op"]
    total = max(1, sum(not row.get("oos") for row in rows))
    return {"top1": correct / total, "examples": sum(not row.get("oos") for row in rows)}


def evaluate(rows: list[dict], seed: int = 7) -> dict:
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "dev"]
    test = [row for row in rows if row["split"] == "test"]
    threshold = best_threshold(dev, include_id=True)
    report = {
        "seed": seed,
        "split": {
            "train": {"examples": len(train), "top1": metrics(train, True)["top1"]},
            "dev": metrics(dev, True),
            "test": metrics(test, True),
        },
        "description_only": {
            "test": metrics(test, False),
        },
        "per_domain_test_top1": per_domain(test, True),
        "random_control_test": random_control(test, seed),
        "abstain": {
            "dev_tuned": threshold,
            "test_at_dev_threshold": adjust_abstain(test, True, threshold["threshold"]),
            "test_oracle": best_threshold(test, True),
        },
        "domains": {
            "train": sorted({row["domain"] for row in train}),
            "dev": sorted({row["domain"] for row in dev}),
            "test": sorted({row["domain"] for row in test}),
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/examples.jsonl")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line]
    report = evaluate(rows, args.seed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "split"}, indent=2, sort_keys=True))
    print("dev:", {key: value for key, value in report["split"]["dev"].items() if not key.startswith("_")})
    print("test:", {key: value for key, value in report["split"]["test"].items() if not key.startswith("_")})


if __name__ == "__main__":
    main()
