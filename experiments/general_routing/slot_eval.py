"""Evaluate typed slot extraction on the routing benchmark and fixed gates.

The gold operation is supplied (routing is evaluated separately); this measures whether the
selected operation's parameter schema can be filled from the question.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from context import RoutingContext
from gate import load_gate
from real_catalogs import CATALOGS
from slots import SlotExtraction, extract_slots


def _normalize(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return str(int(value))
    return " ".join(str(value).casefold().strip().split())


def score_row(row: dict) -> dict:
    context = RoutingContext.from_dict(row["context"])
    card = next(card for card in context.operations if card.id == row["expected_op"])
    extraction = extract_slots(row["question"], card)
    expected = row.get("slots") or {}
    actual = {name: value.value for name, value in extraction.values.items()}
    expected_names = set(expected)
    actual_names = set(actual)
    matched = {
        name for name in expected_names & actual_names
        if _normalize(expected[name]) == _normalize(actual[name])
    }
    return {
        "question": row["question"],
        "operation": card.id,
        "expected": expected,
        "actual": actual,
        "missed": sorted(expected_names - matched),
        "extra": sorted(actual_names - expected_names),
        "complete": extraction.complete,
        "missing_required": extraction.missing,
        "ambiguous": extraction.ambiguous,
        "exact": expected_names == matched and not extraction.missing,
    }


def evaluate(rows: list[dict]) -> dict:
    scored = [score_row(row) for row in rows]
    true_positive = sum(len(set(s["expected"]) & {
        name for name in s["expected"] if _normalize(s["expected"][name]) == _normalize(s["actual"].get(name, ""))
    }) for s in scored)
    expected_total = sum(len(s["expected"]) for s in scored)
    actual_total = sum(len(s["actual"]) for s in scored)
    precision = true_positive / max(1, actual_total)
    recall = true_positive / max(1, expected_total)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "examples": len(scored),
        "exact": sum(s["exact"] for s in scored) / max(1, len(scored)),
        "complete": sum(s["complete"] for s in scored) / max(1, len(scored)),
        "slot_precision": precision,
        "slot_recall": recall,
        "slot_f1": f1,
        "missed": [s for s in scored if s["missed"]][:10],
    }


def _gate_subset(rows: list[dict]) -> list[dict]:
    """English/explicit-value subset where canonical values are derivable from surface text."""
    subset = []
    for row in rows:
        if row.get("lang") != "en" or not row.get("slots"):
            continue
        question = row["question"].casefold()
        if all(
            (isinstance(value, int) and (value in (1950, 1970, 1980, 2020))) or str(value).casefold() in question
            for value in row["slots"].values()
        ) and not ("before" in question or "以降" in question or "以前" in question):
            subset.append(row)
    return subset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/examples.jsonl")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line]
    synthetic_test = [
        row for row in rows
        if row["split"] == "test" and row.get("expected_op") != "none-of-these" and row.get("slots")
    ]
    gate = _gate_subset(load_gate())
    annotations = []
    for line in (Path(__file__).parent / "demo_slot_annotations.jsonl").read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        row["context"] = CATALOGS[row["catalog"]].to_dict()
        annotations.append(row)
    report = {
        "synthetic_test": evaluate(synthetic_test),
        "gate_explicit_en": evaluate(gate),
        "demo_dev_annotated": evaluate(annotations),
    }
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    for name, block in report.items():
        print(f"{name}: examples={block['examples']} exact={block['exact']:.3f} "
              f"complete={block['complete']:.3f} P={block['slot_precision']:.3f} "
              f"R={block['slot_recall']:.3f} F1={block['slot_f1']:.3f}")
        for miss in block["missed"][:3]:
            print("  miss:", miss)


if __name__ == "__main__":
    main()
