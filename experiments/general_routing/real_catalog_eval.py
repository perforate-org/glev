"""Evaluate schema-conditioned routing on the checked-in Gleaph demo catalogs.

The catalogs' questions are human-written and evaluation-only. Each catalog is split by original
order into even/odd dev/test rows (OOS included); the threshold is tuned on dev only, and the test
rows are reported once per iteration.

Usage:
    python3 real_catalog_eval.py \
        --movie-eval /Users/yota/dev/gleaph/demo/movies/eval/routing.jsonl \
        --knowledge-blind /Users/yota/dev/gleaph/demo/knowledge/eval/routing/blind-2026-11-09.jsonl \
        --out data/real-catalog-report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import abstain_gate
from context import RoutingContext
from evaluate import rank
from features import context_features
from real_catalogs import CATALOGS
from reranker import build_dataset, load_rows, metrics_for, predict, train, tune_threshold

MOVIE_CATALOG = "movie"
KNOWLEDGE_CATALOG = "knowledge"


def load_movie(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        raw = json.loads(line)
        rows.append({
            "domain": MOVIE_CATALOG,
            "lang": raw.get("lang", "ja"),
            "question": raw["question"],
            "expected_op": "none-of-these" if raw.get("expect_abstain") else raw["expected_op"],
            "oos": bool(raw.get("expect_abstain")),
            "context": CATALOGS[MOVIE_CATALOG].to_dict(),
        })
    return rows


def load_knowledge(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        raw = json.loads(line)
        rows.append({
            "domain": KNOWLEDGE_CATALOG,
            "lang": raw.get("lang", "en"),
            "question": raw["question"],
            "expected_op": raw.get("expected_op") or "none-of-these",
            "oos": not raw.get("expected_op"),
            "context": CATALOGS[KNOWLEDGE_CATALOG].to_dict(),
        })
    return rows


def split_even_odd(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    dev = [row for index, row in enumerate(rows) if index % 2 == 0]
    test = [row for index, row in enumerate(rows) if index % 2 == 1]
    for row in dev:
        row["split"] = "dev"
    for row in test:
        row["split"] = "test"
    return dev, test


def predict_fn(weights, mode):
    def run(row):
        context = RoutingContext.from_dict(row["context"])
        ids, vectors = context_features(row["question"], context, mode)
        return predict(weights, ids, vectors)
    return run


def lexical_predict(row):
    context = RoutingContext.from_dict(row["context"])
    ordered = rank(row["question"], context, include_id=True)
    return [operation_id for operation_id, _ in ordered], max(score for _, score in ordered)


def failures(rows, predict_row, threshold: float) -> list[dict]:
    out = []
    for row in rows:
        if row.get("oos"):
            continue
        ordered, _ = predict_row(row)
        if ordered[0] != row["expected_op"]:
            out.append({
                "lang": row["lang"],
                "question": row["question"],
                "expected": row["expected_op"],
                "predicted": ordered[0],
            })
    return out


def evaluate_catalog(rows: list[dict], predict_row, threshold: float) -> dict:
    dev, test = split_even_odd(rows)
    test_metrics = metrics_for(test, predict_row, threshold)
    dev_metrics = metrics_for(dev, predict_row, threshold)
    return {
        "threshold": threshold,
        "dev": dev_metrics,
        "test": test_metrics,
        "test_per_lang": {
            lang: metrics_for([row for row in test if row["lang"] == lang], predict_row, threshold)
            for lang in sorted({row["lang"] for row in test})
        },
        "test_failures": failures(test, predict_row, threshold),
    }


def gate_probabilities(rows: list[dict], weights: list[float], mode: str, gate) -> dict[int, float]:
    gate_weights, means, scales = gate
    values = {}
    for index, row in enumerate(rows):
        context = RoutingContext.from_dict(row["context"])
        x = abstain_gate.features(row["question"], context, weights, mode)
        values[index] = abstain_gate.probability(gate_weights, means, scales, x)
    return values


def tuned_gate_threshold(rows: list[dict], probabilities: dict[int, float]) -> dict:
    in_domain = [index for index, row in enumerate(rows) if not row.get("oos")]
    oos = [index for index, row in enumerate(rows) if row.get("oos")]
    best = None
    for threshold in sorted(set(probabilities.values())):
        covered = sum(probabilities[index] < threshold for index in in_domain) / max(1, len(in_domain))
        abstained = sum(probabilities[index] >= threshold for index in oos) / max(1, len(oos))
        candidate = {"threshold": threshold, "coverage": covered, "oos_abstain": abstained,
                     "balanced": (covered + abstained) / 2.0}
        if best is None or candidate["balanced"] > best["balanced"]:
            best = candidate
    return best or {"threshold": 0.5, "coverage": 1.0, "oos_abstain": 0.0, "balanced": 0.5}


def rule_metrics(rows: list[dict], predict_row) -> dict:
    in_domain = [row for row in rows if not row.get("oos")]
    oos = [row for row in rows if row.get("oos")]
    correct = covered = covered_correct = top5 = 0
    for row in in_domain:
        ordered, _ = predict_row(row)
        position = ordered.index(row["expected_op"]) + 1 if row["expected_op"] in ordered else len(ordered) + 1
        hit = position == 1
        correct += hit
        top5 += position <= 5
        if not abstain_gate.rule_abstain(row["question"]):
            covered += 1
            covered_correct += hit
    abstained = sum(abstain_gate.rule_abstain(row["question"]) for row in oos)
    total = max(1, len(in_domain))
    return {
        "examples": len(rows), "in_domain": len(in_domain), "oos": len(oos),
        "top1": correct / total, "top5": top5 / total,
        "coverage": covered / total, "oos_abstain": abstained / max(1, len(oos)),
        "selective_accuracy": covered_correct / max(1, covered),
    }


def gated_metrics(rows: list[dict], predict_row, probabilities: dict[int, float], threshold: float) -> dict:
    in_domain = [index for index, row in enumerate(rows) if not row.get("oos")]
    oos = [index for index, row in enumerate(rows) if row.get("oos")]
    correct = covered = covered_correct = top5 = 0
    for index in in_domain:
        row = rows[index]
        ordered, _ = predict_row(row)
        position = ordered.index(row["expected_op"]) + 1 if row["expected_op"] in ordered else len(ordered) + 1
        hit = position == 1
        correct += hit
        top5 += position <= 5
        if probabilities[index] < threshold:
            covered += 1
            covered_correct += hit
    abstained = sum(probabilities[index] >= threshold for index in oos)
    total = max(1, len(in_domain))
    return {
        "examples": len(rows),
        "in_domain": len(in_domain),
        "oos": len(oos),
        "top1": correct / total,
        "top5": top5 / total,
        "coverage": covered / total,
        "oos_abstain": abstained / max(1, len(oos)),
        "selective_accuracy": covered_correct / max(1, covered),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movie-eval", type=Path, required=True)
    parser.add_argument("--knowledge-blind", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/examples.jsonl")
    parser.add_argument("--extra-train", type=Path, default=Path(__file__).parent / "data/real_style_train.jsonl")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    synth = load_rows(args.data)
    train_rows = [row for row in synth if row["split"] == "train"]
    extra = load_rows(args.extra_train)
    for row in extra:
        row["split"] = "train"
    train_rows.extend(extra)

    catalogs = {"movie": load_movie(args.movie_eval)}
    if args.knowledge_blind:
        catalogs["knowledge"] = load_knowledge(args.knowledge_blind)

    report: dict[str, dict] = {}
    for mode in ("schema_free", "schema_conditioned"):
        weights = train(build_dataset(train_rows, mode), mode, args.seed, args.epochs)
        run = predict_fn(weights, mode)
        for name, rows in catalogs.items():
            dev, _ = split_even_odd(rows)
            threshold = tune_threshold(
                [dict(row, split="dev") for row in dev],
                lambda row: run(row)[1],
            )
            report.setdefault(name, {})[mode] = evaluate_catalog(rows, run, threshold["threshold"])
    for name, rows in catalogs.items():
        dev, _ = split_even_odd(rows)
        lexical_threshold = tune_threshold(dev, lambda row: lexical_predict(row)[1])
        report.setdefault(name, {})["lexical"] = evaluate_catalog(
            rows, lexical_predict, lexical_threshold["threshold"]
        )

    # Out-of-scope gate trained on the same synthetic/paraphrase rows, evaluated with a
    # per-catalog dev threshold. It never sees the demo catalogs or their dev rows for training.
    gate_weights, means, scales = abstain_gate.fit(
        *abstain_gate.gather(train_rows, weights, "schema_conditioned"),
        seed=args.seed,
    )
    gate = (gate_weights, means, scales)
    for name, rows in catalogs.items():
        dev, test = split_even_odd(rows)
        dev_prob = gate_probabilities(dev, weights, "schema_conditioned", gate)
        test_prob = gate_probabilities(test, weights, "schema_conditioned", gate)
        threshold = tuned_gate_threshold(dev, dev_prob)
        report.setdefault(name, {})["schema_conditioned_gated"] = {
            "gate_threshold": threshold,
            "dev": gated_metrics(dev, predict_fn(weights, "schema_conditioned"), dev_prob, threshold["threshold"]),
            "test": gated_metrics(test, predict_fn(weights, "schema_conditioned"), test_prob, threshold["threshold"]),
        }

    for name, rows in catalogs.items():
        dev, test = split_even_odd(rows)
        predict_row = predict_fn(weights, "schema_conditioned")
        report.setdefault(name, {})["schema_conditioned_rule"] = {
            "dev": rule_metrics(dev, predict_row),
            "test": rule_metrics(test, predict_row),
        }

    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    for name, blocks in report.items():
        print(f"== {name}")
        for mode in ("lexical", "schema_free", "schema_conditioned", "schema_conditioned_gated", "schema_conditioned_rule"):
            block = blocks.get(mode)
            if not block:
                continue
            dev = block["dev"]
            test = block["test"]
            lang = block.get("test_per_lang", {})
            print(
                f"{mode}: dev(top1={dev['top1']:.3f},cov={dev['coverage']:.3f},oos={dev['oos_abstain']:.3f}) "
                f"test(top1={test['top1']:.3f},top5={test['top5']:.3f},cov={test['coverage']:.3f},"
                f"sel={test['selective_accuracy']:.3f},oos={test['oos_abstain']:.3f}) "
                f"lang={ {k: round(v['top1'], 3) for k, v in lang.items()} }"
            )
        for failure in blocks.get("schema_conditioned", {}).get("test_failures", [])[:4]:
            print("  fail:", failure)


if __name__ == "__main__":
    main()
