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
# Style v2 (`--style v2`), from auditing the 27B teacher's disagreements with the expected
# operation (experiments/student_eval/README.md): v1 tied the template to the language (English
# rows only ever used templates 0 and 2, Japanese rows 1 and 3), left English plural nouns inside
# Japanese questions ("…っぽいpapers"), and had templates a reader resolves to another operation
# ("{team} wants {items} covering {topic}" reads as plain search; "close to {item}" reads as graph
# proximity in a pathway graph). The fixture's real Japanese questions use the same wordings
# ("Beacon に近いプロジェクト"), so v2 keeps every v1 template and adds ones that state the cue each
# operation needs (similarity, read access); it cycles every template in both languages and uses
# Japanese nouns in Japanese questions.
JA_NOUNS = {
    "papers": "論文", "authors": "著者", "films": "映画", "people": "人物", "products": "商品",
    "brands": "ブランド", "genes": "遺伝子", "proteins": "タンパク質", "posts": "投稿", "users": "ユーザー",
}
JA_V2 = dict(JA)
JA_V2["similar"] = (
    "{item}に似た{items}",
    "{item}と雰囲気が近い{items}",
    "{item}に近いもの",
    "{item}っぽい{items}",
    "{item}と似ている{items}を探して",
    "{item}に類似した{items}はある？",
    "{item}が好きな人におすすめの{items}",
)
JA_V2["access"] = (
    "{team}が読める{topic}の{items}",
    "{topic}について{team}がアクセスできる{items}",
    "{team}のメンバーが閲覧できる{topic}の{items}",
    "{topic}を{team}が読めるか",
    "{team}に閲覧権限がある{topic}の{items}",
    "{topic}の{items}のうち{team}が読めるもの",
    "{team}が見られる{topic}関連の{items}",
)
EN_V2 = dict(EN)
EN_V2["similar"] = (
    "What {items} are close to {item}?",
    "Recommend {items} like {item}.",
    "Which {items} have a similar feel to {item}?",
    "{items} in the same vein as {item}.",
    "Show me {items} that resemble {item}.",
    "If I liked {item}, which {items} would I like?",
    "What {items} are similar to {item}?",
)
EN_V2["access"] = (
    "Which {items} about {topic} can {team} access?",
    "Find {items} on {topic} available to {team}.",
    "{team} wants {items} covering {topic}.",
    "Which {items} about {topic} is {team} allowed to read?",
    "{items} on {topic} that {team} has read access to.",
    "Show {topic} {items} readable by {team}.",
    "{team} wants {items} covering {topic} that its members can read.",
)
# Style v3 (`--style v3`): v2 without the three v1 templates the audit found ambiguous, which v2
# had kept. In the 27B teacher's labels of the v1 corpus, 81 of its 88 disagreements with the
# expected operation came from them: "{team} wants {items} covering {topic}." names no access
# (55 rows read as plain search), "{topic}を{team}が読めるか" asks a yes/no question about a topic
# (read as search), and "What {items} are close to {item}?" reads as graph proximity where the
# catalog has a pathway relationship (genes: read as reach). v2's templates that state the cue
# (read access, similarity) stay.
AMBIGUOUS_V1 = {
    "{team} wants {items} covering {topic}.",
    "{topic}を{team}が読めるか",
    "What {items} are close to {item}?",
}
JA_V3 = {kind: tuple(t for t in texts if t not in AMBIGUOUS_V1) for kind, texts in JA_V2.items()}
EN_V3 = {kind: tuple(t for t in texts if t not in AMBIGUOUS_V1) for kind, texts in EN_V2.items()}
STYLES = {"v2": (EN_V2, JA_V2), "v3": (EN_V3, JA_V3)}
OOS_JA = ("東京の明日の天気は？", "おすすめのレシピを教えて。", "サッカーの試合結果は？")
OOS_EN = ("What is the weather tomorrow?", "Tell me a joke.", "Who won the match?")
OP_ORDER = (
    "filter", "search", "similar", "shared", "reach", "access",
)


def _question(domain, kind: str, index: int, rng: random.Random, style: str = "v1") -> tuple[str, dict]:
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
    if style == "v1":
        pattern = (JA if index % 2 else EN)[kind][index % 4]
        return pattern.format(**formatter), slots
    english, japanese = STYLES[style]
    templates = (japanese if index % 2 else english)[kind]
    if index % 2:
        formatter["items"] = JA_NOUNS.get(domain.item_plural, domain.item_plural)
        formatter["connectors"] = JA_NOUNS.get(domain.connector_plural, domain.connector_plural)
    return templates[(index // 2) % len(templates)].format(**formatter), slots


def generate(seed: int = 7, per_kind: int = 4, style: str = "v1") -> list[dict]:
    rows = []
    for domain in DOMAINS:
        if domain.name not in TRAIN_DOMAINS:
            continue
        context = _context(domain).to_dict()
        rng = random.Random(f"{seed}:{domain.name}:paraphrase")
        cards = context["operations"]
        for kind_index, kind in enumerate(OP_ORDER):
            for index in range(per_kind):
                question, slots = _question(domain, kind, index, rng, style)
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
    parser.add_argument("--style", choices=("v1", "v2", "v3"), default="v1",
                        help="v1 reproduces data/real_style_train.jsonl; v2 adds explicit-cue "
                             "templates; v3 is v2 without the ambiguous v1 templates")
    args = parser.parse_args()
    rows = generate(args.seed, args.per_kind, args.style)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(rows)} real-style training examples to {args.out}")


if __name__ == "__main__":
    main()
