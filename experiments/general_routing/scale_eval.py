"""How does the schema-conditioned router behave as a graph's operation catalog grows?

Fixed 6-operation training data; the evaluation expands each test context to N cards in two modes:
- `mix`: add operations from other domain catalogs (same shapes, different vocabulary);
- `clone`: add hard-negative variants of the existing cards (same shape and parameters).

For each N and mode, measure all-card top-1/top-5, lexical top-k gold recall, and top-k retrieval +
rerank. OOS rows are expanded the same way and use the 6-op dev threshold.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from context import OperationCard, RoutingContext
from evaluate import best_threshold, rank
from features import context_features
from generate import DOMAINS, _context
from reranker import build_dataset, load_rows, metrics_for, predict, train


def _distractors(mode: str) -> list[OperationCard]:
    cards: list[OperationCard] = []
    for domain in DOMAINS:
        cards.extend(_context(domain).operations)
    return cards


def expand(context: RoutingContext, n: int, mode: str, seed: int) -> RoutingContext:
    cards = list(context.operations)
    if n <= len(cards):
        return context
    if mode == "mix":
        pool = [card for card in _distractors(mode) if card.id not in {c.id for c in cards}]
        if not pool:
            pool = _distractors(mode)
        index = seed % len(pool)
        used = {card.id for card in cards}
        while len(cards) < n:
            card = pool[index % len(pool)]
            candidate = card if card.id not in used else replace(card, id=f"{card.id}-mix{index}")
            cards.append(candidate)
            used.add(candidate.id)
            index += 7
    elif mode == "clone":
        index = seed
        while len(cards) < n:
            base = cards[index % len(context.operations)]
            variant = index // len(context.operations) + 2
            cards.append(replace(base, id=f"{base.id}-alt{variant}", description=f"{base.description} Alternative variant {variant}."))
            index += 1
    else:
        raise ValueError(mode)
    return RoutingContext(schema=context.schema, operations=tuple(cards), abstain_option=context.abstain_option)


def expand_rows(rows: list[dict], n: int, mode: str) -> list[dict]:
    expanded = []
    for index, row in enumerate(rows):
        context = RoutingContext.from_dict(row["context"])
        new_context = expand(context, n, mode, index)
        expanded.append(dict(row, context=new_context.to_dict()))
    return expanded


def predict_rerank(weights, mode: str, context, question: str):
    ids, vectors = context_features(question, context, mode)
    return predict(weights, ids, vectors)


def lexical_topk(context, question: str, k: int) -> list[str]:
    return [operation_id for operation_id, _ in rank(question, context, include_id=True)][:k]


def topk_predict(weights, feature_mode: str, k: int):
    def predict_row(row):
        context = RoutingContext.from_dict(row["context"])
        candidates = lexical_topk(context, row["question"], k)
        ids, vectors = context_features(row["question"], context, feature_mode)
        selected = [(operation_id, vector) for operation_id, vector in zip(ids, vectors, strict=True) if operation_id in candidates]
        if not selected:
            selected = list(zip(ids, vectors, strict=True))[:1]
        scores = [sum(w * x for w, x in zip(weights, vector, strict=True)) for _, vector in selected]
        ordered = [
            operation_id
            for (operation_id, _), _score in sorted(
                zip(selected, scores, strict=True), key=lambda item: item[1], reverse=True
            )
        ]
        return ordered, max(scores)
    return predict_row


def all_card_predict(weights, feature_mode: str):
    def predict_row(row):
        context = RoutingContext.from_dict(row["context"])
        return predict_rerank(weights, feature_mode, context, row["question"])
    return predict_row


def recall_at_k(rows: list[dict], k: int) -> float:
    hits = 0
    total = 0
    for row in rows:
        if row.get("oos"):
            continue
        context = RoutingContext.from_dict(row["context"])
        total += 1
        hits += row["expected_op"] in lexical_topk(context, row["question"], k)
    return hits / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/examples.jsonl")
    parser.add_argument("--extra-train", type=Path, default=Path(__file__).parent / "data/real_style_train.jsonl")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--sizes", default="6,10,20,50")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sizes = [int(value) for value in args.sizes.split(",") if value]
    rows = load_rows(args.data)
    train_rows = [row for row in rows if row["split"] == "train"]
    extra = load_rows(args.extra_train)
    for row in extra:
        row["split"] = "train"
    train_rows.extend(extra)
    weights = train(build_dataset(train_rows, "schema_conditioned"), "schema_conditioned", args.seed, args.epochs)
    dev = [row for row in rows if row["split"] == "dev"]
    test = [row for row in rows if row["split"] == "test"]
    report = {}
    for mode in ("mix", "clone"):
        for n in sizes:
            dev_expanded = expand_rows(dev, n, mode)
            test_expanded = expand_rows(test, n, mode)
            # Calibrate only on the 6-op threshold for cross-size comparability.
            threshold = best_threshold(dev, True)
            all_card = metrics_for(test_expanded, all_card_predict(weights, "schema_conditioned"), threshold["threshold"])
            entry = {
                "size": n,
                "mode": mode,
                "all_card_top1": all_card["top1"],
                "all_card_top5": all_card["top5"],
                "coverage": all_card["coverage"],
                "oos_abstain": all_card["oos_abstain"],
                "lexical_recall@3": recall_at_k(test_expanded, 3),
                "lexical_recall@5": recall_at_k(test_expanded, 5),
                "lexical_recall@10": recall_at_k(test_expanded, 10),
            }
            for k in (3, 5, 10):
                retrieved = metrics_for(test_expanded, topk_predict(weights, "schema_conditioned", k), threshold["threshold"])
                entry[f"top{k}_retrieval_top1"] = retrieved["top1"]
            report[f"{mode}-{n}"] = entry
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print("mode size all_top1 all_top5 cov oos recall@3/5/10 top3_top1 top5_top1 top10_top1")
    for key, entry in report.items():
        print(
            f"{entry['mode']:5} {entry['size']:3} {entry['all_card_top1']:.3f} "
            f"{entry['all_card_top5']:.3f} {entry['coverage']:.3f} {entry['oos_abstain']:.3f} "
            f"{entry['lexical_recall@3']:.3f}/{entry['lexical_recall@5']:.3f}/{entry['lexical_recall@10']:.3f} "
            f"{entry['top3_retrieval_top1']:.3f} {entry['top5_retrieval_top1']:.3f} {entry['top10_retrieval_top1']:.3f}"
        )


if __name__ == "__main__":
    main()
