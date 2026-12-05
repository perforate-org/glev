"""Contrast training rows for the three topic/anchor operations: search, similar and access.

    python3 contrast_train.py --out data/contrast_train.jsonl

The base corpus has few search and similar rows after deduplication (a handful of templates over
four topics per domain) and many access rows, and a student trained on it sends an uncued search
or similar question to the access card. This script adds, for the training domains only:

- search questions in many phrasings, none naming a group;
- similar questions in many phrasings, anchored on a named item;
- access questions built from the *same* search phrasings plus an explicit group-and-reading cue,
  so the only difference between a search row and its access twin is that cue.

The phrasings are written for this script and differ from the blind suite's templates; the blind
suite stays evaluation-only.

Result (2026-12-04, 5 seeds, appended to the base corpus): worse, so the shipped student does not
use it. blind/test top-1 94.1 -> 92.4, wild 86.2 -> 77.8, knowledge/test 88.2 -> 70.9; without the
access twins blind/test fell to 90.2. The remaining errors are phrasings no training row contains
("lookalikes", "along the lines of", "好きな人に合う"), which a hashed n-gram model cannot link to
the operation without outside lexical knowledge.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from generate import DOMAINS, TRAIN_DOMAINS, _context

SEARCH = (
    ("en", "Which {items} cover {topic}?"),
    ("en", "Get me {items} on the subject of {topic}."),
    ("en", "{topic}: which {items} talk about it?"),
    ("en", "Search the {items} text for {topic}."),
    ("en", "I'm researching {topic}; what {items} do you have?"),
    ("en", "{items} related to {topic}"),
    ("en", "Do any {items} discuss {topic}?"),
    ("en", "Text search over {items} for {topic}."),
    ("ja", "{topic}に関する{items}"),
    ("ja", "{topic}について書いてある{items}はどれ"),
    ("ja", "{items}の中から{topic}を含むものを検索"),
    ("ja", "{topic}が出てくる{items}"),
    ("ja", "{topic}を調べたい。該当する{items}は？"),
    ("ja", "{topic}を扱う{items}を一覧"),
    ("ja", "{topic}関連の{items}"),
)
SIMILAR = (
    ("en", "{items} like {item}"),
    ("en", "What else is like {item}?"),
    ("en", "Something similar to {item}, please."),
    ("en", "Suggest {items} comparable to {item}."),
    ("en", "Give me {items} in the style of {item}."),
    ("en", "Closest {items} to {item}?"),
    ("en", "I enjoyed {item}; recommend similar {items}."),
    ("ja", "{item}に似た感じの{items}"),
    ("ja", "{item}のような{items}を教えて"),
    ("ja", "{item}系の{items}"),
    ("ja", "{item}と同じ雰囲気の{items}"),
    ("ja", "{item}が気に入ったので似た{items}を"),
    ("ja", "{item}に近い{items}はある？"),
    ("ja", "{item}っぽいものを探して"),
)
# The access twin of a search phrasing: the same words plus a group that must be able to read.
ACCESS_CUE = {
    "en": (
        "{question} Only ones {team} can read.",
        "{question} Limit it to what {team} is allowed to see.",
        "For {team}: {question}",
        "{question} (readable by {team})",
    ),
    "ja": (
        "{team}が読めるものだけで、{question}",
        "{question}（{team}が閲覧できるもの）",
        "{team}の権限で見られる範囲で{question}",
        "{question} ただし{team}に閲覧権限があるもの",
    ),
}
KIND_INDEX = {"search": 1, "similar": 2, "access": 5}


def generate(seed: int) -> list[dict]:
    rows: list[dict] = []
    for domain in DOMAINS:
        if domain.name not in TRAIN_DOMAINS:
            continue
        rng = random.Random(f"{seed}:{domain.name}:contrast")
        context = _context(domain).to_dict()
        cards = context["operations"]

        def row(kind: str, lang: str, question: str, slots: dict) -> dict:
            return {
                "domain": domain.name, "split": "train", "context": context,
                "question": question, "expected_op": cards[KIND_INDEX[kind]]["id"],
                "slots": slots, "lang": lang, "family": f"contrast/{kind}",
            }

        for lang, template in SEARCH:
            for topic in domain.topics:
                question = template.format(items=domain.item_plural, topic=topic)
                rows.append(row("search", lang, question, {"text": topic}))
                team = rng.choice(domain.team_names)
                cue = rng.choice(ACCESS_CUE[lang])
                rows.append(row("access", lang, cue.format(question=question, team=team),
                                {"topic": topic, "team": team}))
        for lang, template in SIMILAR:
            for item in rng.sample(domain.item_names, 4):
                question = template.format(items=domain.item_plural, item=item)
                rows.append(row("similar", lang, question, {"anchor": item}))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data/contrast_train.jsonl")
    args = parser.parse_args()
    rows = generate(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} contrast rows to {args.out}")


if __name__ == "__main__":
    main()
