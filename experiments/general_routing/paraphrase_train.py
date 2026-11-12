"""Real-style paraphrase training corpus for the gate domains' *training* schemas.

The gate file is fixed and never used here. This script varies English/Japanese phrasing for the
five training domains only, so the legal/travel test schemas stay unseen by training.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from generate import DOMAINS, TRAIN_DOMAINS, _context

JA = {
    "filter": (
        "{y1}年から{y2}年までの{category}の{items}",
        "{category}で{y1}〜{y2}年の{items}を探す",
        "{y1}年以降の{category}の{items}はどれ",
        "{category}カテゴリの{y1}年から{y2}年の{items}",
    ),
    "search": (
        "{topic}について書かれた{items}",
        "{topic}を扱った{items}を検索",
        "本文に{topic}を含む{items}",
        "{topic}の話題がある{items}",
    ),
    "similar": (
        "{item}に似た{items}",
        "{item}と雰囲気が近い{items}",
        "{item}に近いもの",
        "{item}っぽい{items}",
    ),
    "shared": (
        "{a}と{b}の両方に関わった{connectors}",
        "{a}と{b}に共通する{connectors}",
        "{a}も{b}も担当した{connectors}",
        "{a}・{b}の共通{connectors}",
    ),
    "reach": (
        "{item}から{edge}を{hops}ホップたどる",
        "{item}から{edge}で到達できる{items}",
        "{item}を起点に{edge}を{hops}段",
        "{item}から{hops}回{edge}をたどった先",
    ),
    "access": (
        "{team}が読める{topic}の{items}",
        "{topic}について{team}がアクセスできる{items}",
        "{team}のメンバーが閲覧できる{topic}の{items}",
        "{topic}を{team}が読めるか",
    ),
}
EN = {
    "filter": (
        "I need {items} from {y1} to {y2} in the {category} category.",
        "Show me {category} {items} released between {y1} and {y2}.",
        "Which {items} from the {y1}-{y2} period are {category}?",
        "{category} {items} made after {y1} and before {y2}.",
    ),
    "search": (
        "Find {items} that discuss {topic}.",
        "Which {items} mention {topic}?",
        "Search {items} for the phrase {topic}.",
        "{items} whose text covers {topic}.",
    ),
    "similar": (
        "What {items} are close to {item}?",
        "Recommend {items} like {item}.",
        "Which {items} have a similar feel to {item}?",
        "{items} in the same vein as {item}.",
    ),
    "shared": (
        "Which {connectors} worked on both {a} and {b}?",
        "Find {connectors} shared by {a} and {b}.",
        "{connectors} involved with both {a} and {b}.",
        "Which {connectors} connect {a} with {b}?",
    ),
    "reach": (
        "From {item}, follow {edge} for {hops} hops.",
        "Which {items} can I reach from {item} via {edge} within {stage}?",
        "Starting at {item}, trace {edge} {stage}.",
        "{hops} steps along {edge} from {item}.",
    ),
    "access": (
        "Which {items} about {topic} can {team} access?",
        "Find {items} on {topic} available to {team}.",
        "{team} wants {items} covering {topic}.",
        "Which {items} about {topic} is {team} allowed to read?",
    ),
}
OOS_JA = ("東京の明日の天気は？", "おすすめのレシピを教えて。", "サッカーの試合結果は？")
OOS_EN = ("What is the weather tomorrow?", "Tell me a joke.", "Who won the match?")
OP_ORDER = (
    "filter", "search", "similar", "shared", "reach", "access",
)


def _question(domain, kind: str, index: int, rng: random.Random) -> tuple[str, dict]:
    item = rng.choice(domain.item_names)
    topic = rng.choice(domain.topics)
    category = rng.choice(domain.categories)
    a = rng.choice(domain.connector_names)
    b = rng.choice([name for name in domain.connector_names if name != a])
    team = rng.choice(domain.team_names)
    y1 = rng.randint(domain.years[0], domain.years[1] - 5)
    y2 = y1 + rng.randint(1, 5)
    hops = rng.randint(1, 3)
    slots = {
        "filter": {"year_from": y1, "year_to": y2, "category": category},
        "search": {"text": topic},
        "similar": {"anchor": item},
        "shared": {"left": a, "right": b},
        "reach": {"start": item, "hops": hops},
        "access": {"topic": topic, "team": team},
    }[kind]
    formatter = {
        "y1": y1, "y2": y2, "category": category, "items": domain.item_plural,
        "topic": topic, "item": item, "a": a, "b": b, "connectors": domain.connector_plural,
        "edge": domain.path_edge.lower(), "hops": hops, "team": team,
        "stage": f"{hops} hops" if index % 2 == 0 else "two hops",
    }
    pattern = (JA if index % 2 else EN)[kind][index % 4]
    return pattern.format(**formatter), slots


def generate(seed: int = 7, per_kind: int = 4) -> list[dict]:
    rows = []
    for domain in DOMAINS:
        if domain.name not in TRAIN_DOMAINS:
            continue
        context = _context(domain).to_dict()
        rng = random.Random(f"{seed}:{domain.name}:paraphrase")
        cards = context["operations"]
        for kind_index, kind in enumerate(OP_ORDER):
            for index in range(per_kind):
                question, slots = _question(domain, kind, index, rng)
                rows.append({
                    "domain": domain.name,
                    "split": "train",
                    "context": context,
                    "question": question,
                    "expected_op": cards[kind_index]["id"],
                    "slots": slots,
                    "lang": "ja" if index % 2 else "en",
                    "family": f"paraphrase/{kind}",
                })
        for index, question in enumerate(OOS_JA + OOS_EN):
            rows.append({
                "domain": domain.name,
                "split": "train",
                "context": context,
                "question": question,
                "expected_op": "none-of-these",
                "slots": {},
                "lang": "ja" if index < len(OOS_JA) else "en",
                "family": "paraphrase/oos",
                "oos": True,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--per-kind", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data/real_style_train.jsonl")
    args = parser.parse_args()
    rows = generate(args.seed, args.per_kind)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} real-style training examples to {args.out}")


if __name__ == "__main__":
    main()
