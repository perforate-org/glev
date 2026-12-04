#!/usr/bin/env python3
"""Label routing questions with a teacher decision model behind a Jev-compatible endpoint.

Reads JSON lines that carry `question` and `context` (the `RoutingContext` contract: the fixture
`crates/glev-general-router/tests/fixtures/cases.jsonl`, or `general_routing/generate.py` and
`paraphrase_train.py` output) and asks the teacher one `choice` question per row: which of the
graph's operations answers it, with the context's abstain option as one more choice. Writes one
JSON line per row with the teacher's distribution, averaged over `--orders` option orders
(decision models move a few percent of answers when the options are reordered).

The endpoint is any server that speaks the Jev request shape (`state` + typed `questions`, answers
with `probabilities`), e.g. llama.cpp's `POST /v1/systemone`. Only the standard library is used.

Rows already present in `--out` (by `row` index) are skipped, so an interrupted run resumes.
Labels of evaluation suites are for measuring the teacher only; never train on them.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

QUESTION_ID = "operation"
INSTRUCTIONS = (
    "Which of the graph's operations answers the user's question? "
    "Choose the abstain option when none of them does."
)


def operation_text(card: dict) -> str:
    """Mirror of `RoutingContext::operation_text` in glev-general-router."""
    parameters = ", ".join(f"{p['name']}:{p['type']}" for p in card.get("parameters", []))
    return f"{card['id']}. {card['description']} Parameters: {parameters}."


def schema_text(context: dict) -> str:
    labels = "; ".join(
        f"{label['name']}({', '.join(p['name'] + ':' + p['type'] for p in label.get('properties', []))})"
        for label in context["graph"]["labels"]
    )
    edges = "; ".join(
        f"{edge['from']}-[{edge['name']}]->{edge['to']}" for edge in context["graph"].get("edges", [])
    )
    return f"Graph labels: {labels}.\nGraph edges: {edges or 'none'}."


def state_text(row: dict) -> str:
    return f"User question: {row['question']}\n\n{schema_text(row['context'])}"


def criteria(context: dict, order: list[int]) -> dict:
    cards = context["operations"]
    options = {cards[i]["id"]: operation_text(cards[i]) for i in order}
    options[context.get("abstain_option", "none-of-these")] = (
        "None of these operations answers the question."
    )
    return options


def ask(endpoint: str, model: str, state: str, options: dict, timeout: float) -> dict:
    body = {
        "model": model,
        "state": state,
        "questions": {
            QUESTION_ID: {"type": "choice", "instructions": INSTRUCTIONS, "criteria": options}
        },
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    answer = payload["answers"][QUESTION_ID]
    probabilities = answer.get("probabilities")
    if not isinstance(probabilities, dict) or set(probabilities) != set(options):
        raise ValueError(f"answer does not cover the options: {answer!r}")
    return {
        "probabilities": {key: float(value) for key, value in probabilities.items()},
        "model": payload.get("model", model),
        "input_tokens": payload.get("usage", {}).get("input_tokens"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/systemone")
    parser.add_argument("--model", default="jev-9b")
    parser.add_argument("--orders", type=int, default=3, help="option orders to average over")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit", type=int, default=0, help="label only the first N rows (0 = all)")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if args.out.exists():
        done = {json.loads(line)["row"] for line in args.out.read_text().splitlines() if line.strip()}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    started = time.monotonic()
    with args.out.open("a") as out:
        for index, row in enumerate(rows):
            orders = []
            count = len(row["context"]["operations"])
            for k in range(args.orders):
                order = list(range(count))
                if k:
                    rng.shuffle(order)
                orders.append(order)
            if index in done:
                continue
            state = state_text(row)
            answers = []
            tokens = 0
            for order in orders:
                for attempt in range(3):
                    try:
                        answers.append(ask(args.endpoint, args.model, state, criteria(row["context"], order), args.timeout))
                        break
                    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as error:
                        if attempt == 2:
                            sys.exit(f"row {index}: {error}")
                        time.sleep(2 ** attempt)
                tokens += answers[-1]["input_tokens"] or 0
            keys = answers[0]["probabilities"].keys()
            mean = {key: sum(a["probabilities"][key] for a in answers) / len(answers) for key in keys}
            flips = len({max(a["probabilities"], key=a["probabilities"].get) for a in answers}) > 1
            out.write(json.dumps({
                "row": index,
                "question": row["question"],
                "suite": row.get("suite"),
                "split": row.get("split"),
                "expected_op": row.get("expected_op"),
                "teacher": answers[0]["model"],
                "orders": len(answers),
                "order_flip": flips,
                "probabilities": mean,
                "input_tokens": tokens,
            }, ensure_ascii=False) + "\n")
            out.flush()
            elapsed = time.monotonic() - started
            print(f"{index + 1}/{len(rows)} {elapsed:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
