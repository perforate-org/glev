"""Freeze the general router into a versioned artifact plus parity fixtures.

This is the Python side of plan 0414. It trains the exact production arm (schema_conditioned,
seed 7, 800 epochs), writes a checksummed artifact for the Rust runtime, and exports every fixed
case with the Python probabilities/slots and expected suite metrics. The Rust parity runner reads
both files and must reproduce them.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from pathlib import Path

# Training iterates Python sets; fix the hash seed before importing the model so artifact
# regeneration is byte-identical across processes. This re-exec is the single owner of the rule.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])


from abstain_gate import rule_abstain
from context import RoutingContext
from features import FEATURE_NAMES, context_features
from gate import CALIBRATION_DOMAINS, load_gate
from real_catalog_eval import (
    MOVIE_CATALOG,
    KNOWLEDGE_CATALOG,
    load_knowledge,
    load_movie,
    rule_metrics,
    split_even_odd,
)
from real_catalogs import CATALOGS
from reranker import build_dataset, load_rows, metrics_for, predict, softmax, train, tune_threshold
from slots import extract_slots

ROOT = Path(__file__).parent
GLEV = ROOT.parents[1]
CRATE = GLEV / "crates/glev-general-router"
ARTIFACT = CRATE / "artifacts/general-router-v1.json"
CASES = CRATE / "tests/fixtures/cases.jsonl"
EXPECTED = CRATE / "tests/fixtures/expected.json"

GATE = ROOT / "real_paraphrase.jsonl"
HOLDOUT = ROOT / "real_paraphrase_holdout.jsonl"
MOVIE = Path("/Users/yota/dev/gleaph/demo/movies/eval/routing.jsonl")
KNOWLEDGE = Path("/Users/yota/dev/gleaph/demo/knowledge/eval/routing/blind-2026-11-09.jsonl")
WILD = Path("/Users/yota/dev/gleaph/demo/knowledge/eval/routing/wild-handwritten-2026-11-09.jsonl")
ANNOTATIONS = ROOT / "demo_slot_annotations.jsonl"


def checksum_payload(artifact: dict) -> str:
    weights = "|".join(artifact["schema_conditioned"]["weights_hex"])
    training = artifact["training"]
    return "|".join([
        str(artifact["artifact_version"]),
        str(artifact["model_version"]),
        artifact["model"],
        ",".join(artifact["feature_spec"]),
        weights,
        str(artifact["cue_lexicon_version"]),
        str(artifact["slot_rule_version"]),
        str(training["seed"]),
        str(training["epochs"]),
        training["arm"],
        str(training["rows"]),
    ])


def train_rows() -> list[dict]:
    rows = [row for row in load_rows(ROOT / "data/examples.jsonl") if row["split"] == "train"]
    extra = load_rows(ROOT / "data/real_style_train.jsonl")
    for row in extra:
        row["split"] = "train"
    movie = load_rows(ROOT / "data/real_movie_train.jsonl")
    for row in movie:
        row["split"] = "train"
    return rows + extra + movie


def probabilities(weights: list[float], question: str, context: RoutingContext) -> dict[str, float]:
    ids, vectors = context_features(question, context, "schema_conditioned")
    values = softmax([
        sum(weight * value for weight, value in zip(weights, vector, strict=True))
        for vector in vectors
    ])
    return dict(zip(ids, values, strict=True))


def make_rows(weights: list[float]) -> tuple[list[dict], dict[str, float]]:
    synth = load_rows(ROOT / "data/examples.jsonl")
    gate = load_gate(GATE)
    holdout = load_gate(HOLDOUT)
    movie_rows = load_movie(MOVIE)
    movie_dev, movie_test = split_even_odd(movie_rows)
    knowledge_rows = load_knowledge(KNOWLEDGE)
    knowledge_dev, knowledge_test = split_even_odd(knowledge_rows)
    wild = load_knowledge(WILD)
    for row in wild:
        row["split"] = "wild"

    def prob(row: dict) -> float:
        context = RoutingContext.from_dict(row["context"])
        return max(probabilities(weights, row["question"], context).values())

    thresholds = {
        "synthetic": tune_threshold(
            [row for row in synth if row["split"] == "dev"], prob
        )["threshold"],
        "gate": tune_threshold(
            [row for row in gate if row["domain"] in CALIBRATION_DOMAINS], prob
        )["threshold"],
        "movie": tune_threshold(movie_dev, prob)["threshold"],
        "knowledge": tune_threshold(knowledge_dev, prob)["threshold"],
    }
    thresholds["wild"] = thresholds["knowledge"]
    for row in synth:
        row["suite"] = "synthetic"
        row["route_threshold"] = thresholds["synthetic"]
    for row in gate:
        row["suite"] = "gate"
        row["route_threshold"] = thresholds["gate"]
    for row in holdout:
        row["suite"] = "holdout"
        row["route_threshold"] = thresholds["gate"]
    for row in movie_rows:
        row["suite"] = "movie"
        row["route_threshold"] = thresholds["movie"]
    for row in knowledge_rows:
        row["suite"] = "knowledge"
        row["route_threshold"] = thresholds["knowledge"]
    for row in wild:
        row["suite"] = "wild"
        row["route_threshold"] = thresholds["wild"]
    annotations = []
    for line in ANNOTATIONS.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        row.update({
            "suite": "slot_demo",
            "split": "demo",
            "domain": row["catalog"],
            "lang": "mixed",
            "oos": False,
            "context": CATALOGS[row["catalog"]].to_dict(),
            "route_threshold": 0.0,
        })
        annotations.append(row)
    cases = synth + gate + holdout + movie_rows + knowledge_rows + wild + annotations
    for case in cases:
        context = RoutingContext.from_dict(case["context"])
        case["python_probabilities"] = probabilities(
            weights, case["question"], context
        )
        expected_op = case.get("expected_op")
        if expected_op and expected_op != "none-of-these":
            card = next(card for card in context.operations if card.id == expected_op)
            extraction = extract_slots(case["question"], card)
            case["python_slots"] = {
                name: {
                    "value": value.value,
                    "surface": value.surface,
                    "start": value.start,
                    "end": value.end,
                    "rule": value.rule,
                }
                for name, value in extraction.values.items()
            }
            case["python_slot_missing"] = extraction.missing
            case["python_slot_ambiguous"] = extraction.ambiguous
        if case["suite"] == "wild":
            case["python_rule_abstain"] = rule_abstain(case["question"])
    return cases, thresholds


def expected_metrics(weights: list[float], cases: list[dict], thresholds: dict[str, float]) -> dict:
    def predict_row(row: dict):
        context = RoutingContext.from_dict(row["context"])
        ids, vectors = context_features(row["question"], context, "schema_conditioned")
        return predict(weights, ids, vectors)

    def suite(name: str, split: str | None = None) -> list[dict]:
        rows = [row for row in cases if row["suite"] == name]
        if split:
            rows = [row for row in rows if row["split"] == split]
        return rows

    metrics = {
        "thresholds": thresholds,
        "synthetic_test": metrics_for(suite("synthetic", "test"), predict_row, thresholds["synthetic"]),
        "gate_real_dev": metrics_for(
            [row for row in suite("gate") if row["split"] == "real_dev"],
            predict_row,
            thresholds["gate"],
        ),
        "gate_real_test": metrics_for(
            [row for row in suite("gate") if row["split"] == "real_test"],
            predict_row,
            thresholds["gate"],
        ),
        "holdout": metrics_for(suite("holdout"), predict_row, thresholds["gate"]),
        "movie_dev": metrics_for(
            [row for row in suite("movie") if row["split"] == "dev"], predict_row, thresholds["movie"]
        ),
        "movie_test": metrics_for(
            [row for row in suite("movie") if row["split"] == "test"], predict_row, thresholds["movie"]
        ),
        "knowledge_dev": metrics_for(
            [row for row in suite("knowledge") if row["split"] == "dev"],
            predict_row,
            thresholds["knowledge"],
        ),
        "knowledge_test": metrics_for(
            [row for row in suite("knowledge") if row["split"] == "test"],
            predict_row,
            thresholds["knowledge"],
        ),
        "wild_rule": rule_metrics(suite("wild"), predict_row),
    }
    import slot_eval
    from scale_eval import expand_rows

    metrics["slot_demo"] = slot_eval.evaluate(suite("slot_demo"))
    scale_rows = expand_rows(suite("synthetic", "test"), 50, "clone")
    metrics["scale_clone_50"] = metrics_for(scale_rows, predict_row, 0.0)
    return metrics


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the checked-in artifact/fixtures")
    args = parser.parse_args()
    weights = train(
        build_dataset(train_rows(), "schema_conditioned"),
        "schema_conditioned",
        7,
        800,
    )
    cases, thresholds = make_rows(weights)
    artifact = {
        "artifact_version": 1,
        "model_version": 1,
        "model": "schema-conditioned-linear-v1",
        "feature_spec": list(FEATURE_NAMES),
        "schema_conditioned": {
            "weights": weights,
            "weights_hex": [struct.pack(">d", float(weight)).hex() for weight in weights],
        },
        "cue_lexicon_version": 6,
        "slot_rule_version": 4,
        "training": {
            "seed": 7,
            "epochs": 800,
            "arm": "schema_conditioned",
            "rows": len(train_rows()),
        },
    }
    artifact["checksum"] = hashlib.sha256(checksum_payload(artifact).encode()).hexdigest()
    artifact_text = json.dumps(artifact, indent=2) + "\n"
    cases_text = "".join(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n" for case in cases)
    expected = {
        "artifact_checksum": artifact["checksum"],
        "artifact_version": 1,
        "model_version": 1,
        "cases_sha256": hashlib.sha256(cases_text.encode()).hexdigest(),
        "metrics": expected_metrics(weights, cases, thresholds),
    }
    expected_text = json.dumps(expected, indent=2, sort_keys=True) + "\n"
    if args.check:
        mismatches = []
        for path, actual in ((ARTIFACT, artifact_text), (CASES, cases_text), (EXPECTED, expected_text)):
            if not path.exists() or path.read_text(encoding="utf-8") != actual:
                mismatches.append(str(path))
        if mismatches:
            raise SystemExit("artifact check failed: " + ", ".join(mismatches))
        print(f"artifact check passed: {len(cases)} cases, checksum={artifact['checksum'][:16]}")
        return
    ARTIFACT.write_text(artifact_text, encoding="utf-8")
    CASES.write_text(cases_text, encoding="utf-8")
    EXPECTED.write_text(expected_text, encoding="utf-8")
    print(f"artifact {ARTIFACT} weights={len(weights)} checksum={artifact['checksum'][:16]}")
    print(f"cases {len(cases)} -> {CASES}")
    print(f"expected -> {EXPECTED}")


if __name__ == "__main__":
    main()
