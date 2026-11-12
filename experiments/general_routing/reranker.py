"""Schema-conditioned feature reranker for the general routing benchmark.

A conditional-logit model over the named features in `features.py`. It is trained only on the train
domains/variants and evaluated on the held-out schema and unseen question wording. This is the
control that decides whether a neural schema-conditioned encoder is worth building.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from context import RoutingContext
from evaluate import adjust_abstain, best_threshold, metrics, rank, random_control
from features import FEATURES, SCHEMA_FREE_NAMES, context_features


@dataclass
class Dataset:
    rows: list[dict]
    examples: list[tuple[list[str], list[list[float]], int]]


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build_dataset(rows: list[dict], mode: str) -> Dataset:
    examples = []
    for row in rows:
        if row.get("oos"):
            continue
        context = RoutingContext.from_dict(row["context"])
        ids, vectors = context_features(row["question"], context, mode)
        if row["expected_op"] not in ids:
            continue
        examples.append((ids, vectors, ids.index(row["expected_op"])))
    return Dataset(rows=rows, examples=examples)


def softmax(logits: list[float]) -> list[float]:
    maximum = max(logits)
    exponents = [math.exp(value - maximum) for value in logits]
    total = sum(exponents)
    return [value / total for value in exponents]


def train(dataset: Dataset, mode: str, seed: int = 7, epochs: int = 400, lr: float = 0.25, l2: float = 1e-4) -> list[float]:
    names = list(SCHEMA_FREE_NAMES) if mode == "schema_free" else None
    width = len(dataset.examples[0][1][0])
    if names is not None:
        assert width == len(names)
    weights = [0.0] * width
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(dataset.examples)))
        rng.shuffle(order)
        for index in order:
            _, vectors, gold = dataset.examples[index]
            logits = [sum(w * x for w, x in zip(weights, vector, strict=True)) for vector in vectors]
            probabilities = softmax(logits)
            for card, (vector, probability) in enumerate(zip(vectors, probabilities, strict=True)):
                error = probability - (1.0 if card == gold else 0.0)
                for position, value in enumerate(vector):
                    weights[position] -= lr * (error * value + l2 * weights[position])
    return weights


def predict(weights: list[float], ids: list[str], vectors: list[list[float]]) -> tuple[list[str], float]:
    probabilities = softmax([sum(w * x for w, x in zip(weights, vector, strict=True)) for vector in vectors])
    ordered = sorted(zip(ids, probabilities, strict=True), key=lambda item: (-item[1], item[0]))
    return [card_id for card_id, _ in ordered], max(probabilities)


def evaluate_mode(rows: list[dict], mode: str, weights: list[float]) -> dict:
    def predict_row(row: dict) -> tuple[list[str], float]:
        context = RoutingContext.from_dict(row["context"])
        ids, vectors = context_features(row["question"], context, mode)
        return predict(weights, ids, vectors)

    dev = [row for row in rows if row["split"] == "dev"]
    test = [row for row in rows if row["split"] == "test"]
    threshold = tune_threshold(dev, lambda row: predict_row(row)[1])
    test_threshold = tune_threshold(test, lambda row: predict_row(row)[1])
    test_metrics = metrics_for(test, predict_row, threshold["threshold"])
    failures = []
    for row in test:
        if row.get("oos"):
            continue
        ordered, _ = predict_row(row)
        if ordered[0] != row["expected_op"]:
            failures.append({
                "domain": row["domain"],
                "question": row["question"],
                "expected": row["expected_op"],
                "predicted": ordered[0],
            })
    test_metrics["per_domain_top1"] = per_domain(test, predict_row)
    test_metrics["failure_examples"] = failures[:12]
    return {
        "dev": metrics_for(dev, predict_row, threshold["threshold"]),
        "test": test_metrics,
        "threshold": threshold,
        "test_oracle_threshold": test_threshold,
    }


def tune_threshold(rows: list[dict], probability) -> dict:
    values = [probability(row) for row in rows]
    in_domain = [row for row in rows if not row.get("oos")]
    oos = [row for row in rows if row.get("oos")]
    best = None
    for threshold in sorted(set(values)):
        covered = sum(probability(row) > threshold for row in in_domain) / max(1, len(in_domain))
        abstained = sum(probability(row) <= threshold for row in oos) / max(1, len(oos))
        balanced = (covered + abstained) / 2.0
        candidate = {
            "threshold": threshold,
            "coverage": covered,
            "oos_abstain": abstained,
            "balanced": balanced,
        }
        if best is None or candidate["balanced"] > best["balanced"]:
            best = candidate
    return best or {"threshold": 0.0, "coverage": 0.0, "oos_abstain": 0.0, "balanced": 0.0}


def metrics_for(rows: list[dict], predict_row, threshold: float) -> dict:
    in_domain = [row for row in rows if not row.get("oos")]
    oos = [row for row in rows if row.get("oos")]
    correct = 0
    covered = 0
    covered_correct = 0
    top3 = 0
    top5 = 0
    reciprocal = 0.0
    for row in in_domain:
        ordered, maximum = predict_row(row)
        position = ordered.index(row["expected_op"]) + 1 if row["expected_op"] in ordered else len(ordered) + 1
        hit = position == 1
        correct += hit
        covered_correct += hit and maximum > threshold
        top3 += position <= 3
        top5 += position <= 5
        reciprocal += 1.0 / position
        covered += maximum > threshold
    abstained = sum(predict_row(row)[1] <= threshold for row in oos)
    total = max(1, len(in_domain))
    return {
        "examples": len(rows),
        "in_domain": len(in_domain),
        "oos": len(oos),
        "top1": correct / total,
        "top3": top3 / total,
        "top5": top5 / total,
        "mrr": reciprocal / total,
        "coverage": covered / total,
        "oos_abstain": abstained / max(1, len(oos)),
        "balanced": (covered / total + abstained / max(1, len(oos))) / 2.0,
        "selective_accuracy": covered_correct / max(1, covered),
    }


def per_domain(rows: list[dict], predict_row) -> dict:
    grouped: dict[str, list[bool]] = {}
    for row in rows:
        if row.get("oos"):
            continue
        ordered, _ = predict_row(row)
        grouped.setdefault(row["domain"], []).append(ordered[0] == row["expected_op"])
    return {
        domain: sum(values) / len(values)
        for domain, values in sorted(grouped.items())
    }


def lexical_report(rows: list[dict], seed: int) -> dict:
    dev = [row for row in rows if row["split"] == "dev"]
    test = [row for row in rows if row["split"] == "test"]
    threshold = best_threshold(dev, include_id=True)
    return {
        "dev": {**metrics(dev, True), **adjust_abstain(dev, True, threshold["threshold"])},
        "test": {**metrics(test, True), **adjust_abstain(test, True, threshold["threshold"])},
        "threshold": threshold,
        "random_control_test": random_control(test, seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/examples.jsonl")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument(
        "--extra-train",
        type=Path,
        default=Path(__file__).parent / "data/real_style_train.jsonl",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = load_rows(args.data)
    train_rows = [row for row in rows if row["split"] == "train"]
    if args.extra_train.exists():
        extra = load_rows(args.extra_train)
        for row in extra:
            row["split"] = "train"
        train_rows.extend(extra)
    reports = {}
    for mode in ("schema_free", "schema_conditioned"):
        dataset = build_dataset(train_rows, mode)
        weights = train(dataset, mode, args.seed, args.epochs)
        report = evaluate_mode(rows, mode, weights)
        report["weights"] = weights
        report["feature_names"] = (
            list(SCHEMA_FREE_NAMES) if mode == "schema_free"
            else [spec.name for spec in FEATURES]
        )
        reports[mode] = report
    fail = []
    for mode in ("schema_free", "schema_conditioned"):
        mode_report = reports[mode]
        if mode_report["test"]["top1"] < 0.7:
            fail.append(mode)
    result = {
        "seed": args.seed,
        "epochs": args.epochs,
        "lexical": lexical_report(rows, args.seed),
        "schema_free": reports["schema_free"],
        "schema_conditioned": reports["schema_conditioned"],
        "modes_below_top1_0.7": fail,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    for name in ("lexical", "schema_free", "schema_conditioned"):
        block = result[name]
        test = block["test"]
        print(
            f"{name}: test top1={test['top1']:.3f} top5={test['top5']:.3f} "
            f"mrr={test['mrr']:.3f} coverage={test.get('coverage', test.get('in_domain_pass', 0)):.3f} "
            f"oos_abstain={test['oos_abstain']:.3f} "
            f"per_domain={test.get('per_domain_top1')}"
        )
        if test.get("failure_examples"):
            print(f"  failures: {test['failure_examples'][:3]}")


if __name__ == "__main__":
    main()
