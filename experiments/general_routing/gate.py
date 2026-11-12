"""Evaluate the schema-conditioned reranker on the hand-authored paraphrase gate.

The gate is authored independently of the generator templates and is never used for training or
threshold tuning. Synthetic train/dev data supplies the model and abstain threshold; the gate is
test-only. Usage:

    python3 gate.py --seed 7 --out data/gate-report.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from context import RoutingContext
from evaluate import adjust_abstain, best_threshold, metrics, rank
from features import SCHEMA_FREE_NAMES
from generate import DOMAINS, _context
from reranker import (
    build_dataset,
    load_rows,
    metrics_for,
    per_domain,
    predict,
    train,
    tune_threshold,
)

ROOT = Path(__file__).parent
CONTEXTS = {domain.name: _context(domain).to_dict() for domain in DOMAINS}
# Real questions from organization/movies calibrate the abstain threshold; legal/travel are the
# untouched real test domains. The synthetic threshold is reported as well.
CALIBRATION_DOMAINS = {"organization", "movies"}
REAL_TEST_DOMAINS = {"legal", "travel"}


def load_gate(path: Path = ROOT / "real_paraphrase.jsonl") -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for row in rows:
        if row["domain"] not in CONTEXTS:
            raise ValueError(f"gate row refers to unknown domain {row['domain']!r}")
        row["context"] = CONTEXTS[row["domain"]]
        row["split"] = "real_dev" if row["domain"] in CALIBRATION_DOMAINS else "real_test"
    return rows


def gate_predictions(rows: list[dict], mode: str, weights: list[float]):
    def predict_row(row: dict) -> tuple[list[str], float]:
        context = RoutingContext.from_dict(row["context"])
        ids, vectors = build_features(row["question"], context, mode)
        return predict(weights, ids, vectors)
    return predict_row


def build_features(question, context, mode):
    # Imported lazily so gate.py stays importable without the reranker being trained.
    from features import context_features
    return context_features(question, context, mode)


def lexical_predictions(threshold: float):
    def predict_row(row: dict) -> tuple[list[str], float]:
        context = RoutingContext.from_dict(row["context"])
        ordered = rank(row["question"], context, include_id=True)
        return [operation_id for operation_id, _ in ordered], max(score for _, score in ordered)
    return predict_row


def failure_rows(rows: list[dict], predict_row, limit: int = 20) -> list[dict]:
    failures = []
    for row in rows:
        if row.get("oos"):
            continue
        ordered, _ = predict_row(row)
        if ordered[0] != row["expected_op"]:
            failures.append({
                "domain": row["domain"],
                "lang": row["lang"],
                "question": row["question"],
                "expected": row["expected_op"],
                "predicted": ordered[0],
            })
    return failures[:limit]


def slice_metrics(rows: list[dict], predict_row, threshold: float, key: str) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row[key], []).append(row)
    return {
        name: {
            "top1": metrics_for(items, predict_row, threshold)["top1"],
            "top5": metrics_for(items, predict_row, threshold)["top5"],
            "oos_abstain": metrics_for(items, predict_row, threshold)["oos_abstain"],
            "examples": len(items),
        }
        for name, items in sorted(grouped.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/examples.jsonl")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--gate-file", type=Path, default=ROOT / "real_paraphrase.jsonl")
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=ROOT / "real_paraphrase.jsonl",
        help="file whose organization/movies rows calibrate the abstain threshold",
    )
    parser.add_argument(
        "--extra-train",
        type=Path,
        default=ROOT / "data/real_style_train.jsonl",
        help="real-style paraphrase rows for the training domains (never the gate)",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    synth = load_rows(args.data)
    gate = load_gate(args.gate_file)
    calibration = load_gate(args.calibration_file) if args.calibration_file != args.gate_file else gate
    train_rows = [row for row in synth if row["split"] == "train"]
    if args.extra_train.exists():
        extra = load_rows(args.extra_train)
        for row in extra:
            row["split"] = "train"
        train_rows.extend(extra)
        print(f"extra train rows: {len(extra)}")
    synth_dev = [row for row in synth if row["split"] == "dev"]
    real_dev = [row for row in calibration if row["split"] == "real_dev"]
    real_test = [row for row in gate if row["split"] == "real_test"]

    def lexical_predict_row(row: dict) -> tuple[list[str], float]:
        context = RoutingContext.from_dict(row["context"])
        ordered = rank(row["question"], context, include_id=True)
        return [operation_id for operation_id, _ in ordered], max(score for _, score in ordered)

    lexical_synthetic_threshold = best_threshold(synth_dev, include_id=True)["threshold"]
    lexical_real_threshold = tune_threshold(real_dev, lambda row: lexical_predict_row(row)[1])
    reports = {
        "lexical": {
            "synthetic_threshold": lexical_synthetic_threshold,
            "real_dev_threshold": lexical_real_threshold,
            "all_at_synthetic_threshold": {
                "test": metrics_for(gate, lexical_predict_row, lexical_synthetic_threshold),
                "per_domain": slice_metrics(gate, lexical_predict_row, lexical_synthetic_threshold, "domain"),
                "per_lang": slice_metrics(gate, lexical_predict_row, lexical_synthetic_threshold, "lang"),
                "failures": failure_rows(gate, lexical_predict_row),
            },
            "real_test_at_real_dev_threshold": {
                "test": metrics_for(real_test, lexical_predict_row, lexical_real_threshold["threshold"]),
                "per_domain": slice_metrics(real_test, lexical_predict_row, lexical_real_threshold["threshold"], "domain"),
                "per_lang": slice_metrics(real_test, lexical_predict_row, lexical_real_threshold["threshold"], "lang"),
                "failures": failure_rows(real_test, lexical_predict_row),
            },
        }
    }
    for mode in ("schema_free", "schema_conditioned"):
        dataset = build_dataset(train_rows, mode)
        weights = train(dataset, mode, args.seed, args.epochs)

        def predict_row(row: dict, mode=mode, weights=weights) -> tuple[list[str], float]:
            context = RoutingContext.from_dict(row["context"])
            ids, vectors = build_features(row["question"], context, mode)
            return predict(weights, ids, vectors)

        synthetic_threshold = tune_threshold(synth_dev, lambda row: predict_row(row)[1])
        real_threshold = tune_threshold(real_dev, lambda row: predict_row(row)[1])
        reports[mode] = {
            "synthetic_threshold": synthetic_threshold,
            "real_dev_threshold": real_threshold,
            "all_at_synthetic_threshold": {
                "test": metrics_for(gate, predict_row, synthetic_threshold["threshold"]),
                "per_domain": slice_metrics(gate, predict_row, synthetic_threshold["threshold"], "domain"),
                "per_lang": slice_metrics(gate, predict_row, synthetic_threshold["threshold"], "lang"),
                "failures": failure_rows(gate, predict_row),
            },
            "real_test_at_real_dev_threshold": {
                "test": metrics_for(real_test, predict_row, real_threshold["threshold"]),
                "per_domain": slice_metrics(real_test, predict_row, real_threshold["threshold"], "domain"),
                "per_lang": slice_metrics(real_test, predict_row, real_threshold["threshold"], "lang"),
                "failures": failure_rows(real_test, predict_row),
            },
        }
        rng = random.Random(args.seed)
    correct = 0
    total = 0
    for row in gate:
        if row.get("oos"):
            continue
        ids = [card["id"] for card in row["context"]["operations"]]
        rng.shuffle(ids)
        total += 1
        correct += ids[0] == row["expected_op"]
    reports["random"] = {"top1": correct / max(1, total), "examples": total}
    result = {
        "seed": args.seed,
        "gate_file": str(args.gate_file),
        "gate_examples": len(gate),
        "gate_in_domain": sum(not row.get("oos") for row in gate),
        "gate_oos": sum(bool(row.get("oos")) for row in gate),
        "reports": reports,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    for name in ("lexical", "schema_free", "schema_conditioned", "random"):
        block = reports[name]
        if name == "random":
            print(f"random: top1={block['top1']:.3f} examples={block['examples']}")
            continue
        synthetic = block["all_at_synthetic_threshold"]["test"]
        real = block["real_test_at_real_dev_threshold"]["test"]
        print(
            f"{name}: synthetic-threshold top1={synthetic['top1']:.3f} "
            f"coverage={synthetic['coverage']:.3f} selective={synthetic['selective_accuracy']:.3f}; "
            f"real-dev-threshold top1={real['top1']:.3f} coverage={real['coverage']:.3f} "
            f"selective={real['selective_accuracy']:.3f} oos_abstain={real['oos_abstain']:.3f}"
        )
        print(f"  real test per_domain={block['real_test_at_real_dev_threshold']['per_domain']}")
        print(f"  real test per_lang={block['real_test_at_real_dev_threshold']['per_lang']}")
        failures = block["real_test_at_real_dev_threshold"]["failures"]
        if failures:
            print(f"  first failures: {failures[:2]}")


if __name__ == "__main__":
    main()
