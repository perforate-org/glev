"""How often the "none of these" card abstains, per margin, for one or more embedding tables.

The hybrid abstains when the question's cosine with `NONE_CARD_TEXT` beats its cosine with every
operation card by more than the margin (`glev_student::NONE_CARD_MARGIN`). This script computes
that margin for every question of these sets and prints the abstention rate at several margins:

- in-scope dev: the fixture's `dev`/`real_dev` and the blind suite's `dev` in-scope rows, plus the
  held-out (odd) style, path/reach and twin templates (one filling each);
- out-of-scope dev: `probe_dev`, the held-out out-of-scope and twin templates;
- in-scope test: the fixture's `test`/`real_test`/`wild` and the blind `test` in-scope rows;
- out-of-scope test: `probe_test`.

Rule abstention and the per-graph threshold are not applied: this isolates the none card.

    python3 experiments/static_embed/none_eval.py target/embed/a.bin target/embed/b.bin
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from templates import fill_oos, fill_path_reach, fill_templates, fill_twins  # noqa: E402
from tune_table import DIGEST, NONE_CARD_TEXT, ROWS_AT, card_text, table_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "crates" / "glev-general-router" / "tests" / "fixtures" / "cases.jsonl"
BLIND = ROOT / "crates" / "glev-eval" / "suites" / "blind-v1.jsonl"
PROBE = ROOT / "crates" / "glev-eval" / "suites" / "oos-probe-v1.jsonl"
MARGINS = (0.2, 0.15, 0.1, 0.05, 0.0)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def in_scope(row: dict) -> bool:
    return not row.get("oos") and row.get("expected_op") not in (None, "none-of-these")


def sets() -> dict[str, list[dict]]:
    fixture, blind, probe = read_jsonl(FIXTURE), read_jsonl(BLIND), read_jsonl(PROBE)
    heldout = fill_templates(1, 1, 7) + fill_path_reach(1, 1, 7) + fill_oos(1, 1, 7) + fill_twins(1, 1, 7)
    return {
        "in/dev": [r for r in fixture + blind if in_scope(r) and r["split"] in ("dev", "real_dev")]
        + [r for r in heldout if in_scope(r)],
        "in/dev-real": [r for r in fixture if in_scope(r) and r["split"] == "real_dev"],
        "oos/dev": [r for r in probe if r["split"] == "probe_dev"] + [r for r in heldout if not in_scope(r)],
        "oos/probe_dev": [r for r in probe if r["split"] == "probe_dev"],
        "in/test": [r for r in fixture + blind
                    if in_scope(r) and r["split"] in ("test", "real_test", "wild")],
        "in/test-real": [r for r in fixture if in_scope(r) and r["split"] in ("real_test", "wild")],
        "oos/probe_test": [r for r in probe if r["split"] == "probe_test"],
    }


def load_table(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    count, = struct.unpack_from("<I", raw, ROWS_AT)
    dim, = struct.unpack_from("<I", raw, ROWS_AT + 4)
    start = len(raw) - DIGEST - count * dim
    return np.frombuffer(raw[start:len(raw) - DIGEST], dtype=np.int8).reshape(count, dim).astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tables", type=Path, nargs="+")
    args = parser.parse_args()
    named = sets()
    texts: dict[str, list[int]] = {NONE_CARD_TEXT: []}
    for rows in named.values():
        for row in rows:
            texts.setdefault(row["question"], [])
            for card in row["context"]["operations"]:
                texts.setdefault(card_text(card), [])
    order = list(texts)
    for text, ids in zip(order, table_rows(order)):
        texts[text] = ids
    print("| table | set | n | " + " | ".join(f"m={m}" for m in MARGINS) + " |")
    print("| --- | --- | --: | " + " | ".join("--:" for _ in MARGINS) + " |")
    for path in args.tables:
        table = load_table(path)

        def vector(text: str) -> np.ndarray:
            summed = table[texts[text]].sum(axis=0) if texts[text] else np.zeros(table.shape[1])
            return summed / (np.linalg.norm(summed) + 1e-12)

        cache: dict[str, np.ndarray] = {}

        def cached(text: str) -> np.ndarray:
            if text not in cache:
                cache[text] = vector(text)
            return cache[text]

        none = cached(NONE_CARD_TEXT)
        for name, rows in named.items():
            margins = []
            for row in rows:
                question = cached(row["question"])
                cards = max(float(cached(card_text(card)) @ question) for card in row["context"]["operations"])
                margins.append(float(none @ question) - cards)
            rates = [100 * sum(m > cut for m in margins) / len(margins) for cut in MARGINS]
            print(f"| {path.stem} | {name} | {len(rows)} | " + " | ".join(f"{r:.1f}" for r in rates) + " |")


if __name__ == "__main__":
    main()
