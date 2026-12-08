"""Training questions filled from the LLM-written templates over the five training domains of
`generate.py` (`style_templates.json`, `oos_templates.json`, `path_reach_templates.json`).

Even-numbered templates train, odd-numbered ones are held out. `tune_table.py` trains the
embedding table on them, and `experiments/teacher/build_corpus.py --style-templates` adds the
training parity to the student's corpus. No third-party imports, so both can use it.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "general_routing"))
from generate import DOMAINS, TRAIN_DOMAINS, _context  # noqa: E402
from paraphrase_train import JA_NOUNS  # noqa: E402

CARD_INDEX = {"filter": 0, "search": 1, "similar": 2, "shared": 3, "reach": 4, "access": 5}
TEMPLATES = Path(__file__).with_name("style_templates.json")
OOS_TEMPLATES = Path(__file__).with_name("oos_templates.json")
PATH_REACH_TEMPLATES = Path(__file__).with_name("path_reach_templates.json")
# A second item-to-item relationship per training domain, and a natural word for each relationship
# (English, Japanese), for catalogs with two reach cards and a shortest-path card.
SECOND_EDGE = {
    "bibliographic": "SAME_TOPIC_AS", "movies": "REMAKE_OF", "commerce": "COMPATIBLE_WITH",
    "biology": "INTERACTS_WITH", "social": "REPOSTS",
}
EDGE_WORDS = {
    "CITES": ("citations", "引用"), "SAME_TOPIC_AS": ("topic links", "同じテーマのつながり"),
    "SEQUEL_OF": ("sequels", "続編"), "REMAKE_OF": ("remakes", "リメイク"),
    "ACCESSORY_OF": ("accessories", "アクセサリー関係"), "COMPATIBLE_WITH": ("compatibility", "互換性"),
    "PATHWAY_OF": ("pathways", "経路"), "INTERACTS_WITH": ("interactions", "相互作用"),
    "REPLY_TO": ("replies", "返信"), "REPOSTS": ("reposts", "リポスト"),
}
def fill_templates(part: int, fills: int, seed: int) -> list[dict]:
    """Template rows of one parity (0 trains, 1 is held out), `fills` fillings each."""
    templates = json.loads(TEMPLATES.read_text(encoding="utf-8"))
    rows = []
    for domain in DOMAINS:
        if domain.name not in TRAIN_DOMAINS:
            continue
        rng = random.Random(f"{seed}:{domain.name}:style:{part}")
        context = _context(domain).to_dict()
        cards = context["operations"]
        for kind, languages in templates.items():
            for lang, texts in languages.items():
                for index, template in enumerate(texts):
                    if index % 2 != part:
                        continue
                    for _ in range(fills):
                        a, b = rng.sample(domain.item_names, 2)
                        year = rng.randint(domain.years[0], domain.years[1] - 6)
                        question = template.format(
                            items=domain.item_plural, singular=domain.item_singular, item=a,
                            item2=b, topic=rng.choice(domain.topics),
                            category=rng.choice(domain.categories), year_from=year,
                            year_to=year + rng.randint(1, 6), hops=rng.randint(1, 4),
                            connectors=domain.connector_plural, edge=domain.path_edge,
                            team=rng.choice(domain.team_names),
                        )
                        rows.append({
                            "domain": domain.name, "split": "train", "context": context,
                            "question": question, "expected_op": cards[CARD_INDEX[kind]]["id"],
                            "lang": lang, "family": f"style/{kind}/{lang}/{index}",
                        })
    return rows


def fill_oos(part: int, fills: int, seed: int) -> list[dict]:
    """Out-of-scope template rows of one parity over the training domains."""
    templates = json.loads(OOS_TEMPLATES.read_text(encoding="utf-8"))
    rows = []
    for domain in DOMAINS:
        if domain.name not in TRAIN_DOMAINS:
            continue
        rng = random.Random(f"{seed}:{domain.name}:oos:{part}")
        context = _context(domain).to_dict()
        for lang, texts in templates.items():
            for index, template in enumerate(texts):
                if index % 2 != part:
                    continue
                for _ in range(fills):
                    a, b = rng.sample(domain.item_names, 2)
                    question = template.format(
                        items=domain.item_plural, singular=domain.item_singular, item=a, item2=b,
                        topic=rng.choice(domain.topics), category=rng.choice(domain.categories),
                        connectors=domain.connector_plural, team=rng.choice(domain.team_names),
                    )
                    rows.append({
                        "domain": domain.name, "split": "train", "context": context,
                        "question": question, "expected_op": "none-of-these", "oos": True,
                        "lang": lang, "family": f"oos/{lang}/{index}",
                    })
    return rows


def extended_context(domain) -> dict:
    """The training catalog plus a reach card over a second relationship and a shortest-path card,
    so that the table learns to tell reach cards apart by relationship and to know paths."""
    context = _context(domain).to_dict()
    second = SECOND_EDGE[domain.name]
    label = domain.item_label
    context["graph"]["edges"].append({"from": label, "name": second, "to": label})
    words = EDGE_WORDS[second][0]
    context["operations"] += [
        {
            "id": f"{second.lower()}-reach",
            "description": f"Follow {second} ({words}) from a starting {domain.item_singular} for a "
                           f"bounded number of hops.",
            "parameters": [{"name": "start", "type": "string", "required": True},
                           {"name": "hops", "type": "int", "required": True}],
            "result": ["name", "depth"],
        },
        {
            "id": f"shortest-{domain.path_edge.lower()}-path",
            "description": f"Shortest {domain.path_edge} chain between two named "
                           f"{domain.item_plural}.",
            "parameters": [{"name": "from", "type": "string", "required": True},
                           {"name": "to", "type": "string", "required": True}],
            "result": ["path", "length"],
        },
    ]
    return context


def fill_path_reach(part: int, fills: int, seed: int) -> list[dict]:
    """Path and relationship-named reach templates over the extended training catalogs."""
    templates = json.loads(PATH_REACH_TEMPLATES.read_text(encoding="utf-8"))
    rows = []
    for domain in DOMAINS:
        if domain.name not in TRAIN_DOMAINS:
            continue
        rng = random.Random(f"{seed}:{domain.name}:path-reach:{part}")
        context = extended_context(domain)
        ids = [card["id"] for card in context["operations"]]
        second = SECOND_EDGE[domain.name]
        for kind, languages in templates.items():
            for lang, texts in languages.items():
                for index, template in enumerate(texts):
                    if index % 2 != part:
                        continue
                    for _ in range(fills):
                        a, b = rng.sample(domain.item_names, 2)
                        edge = domain.path_edge if kind == "path" else rng.choice(
                            (domain.path_edge, second))
                        word = EDGE_WORDS[edge][0 if lang == "en" else 1]
                        question = template.format(
                            item=a, item2=b, edge=edge, edge_word=word,
                            hops=rng.randint(1, 4), items=domain.item_plural)
                        if kind == "path":
                            expected = f"shortest-{domain.path_edge.lower()}-path"
                        elif edge == second:
                            expected = f"{second.lower()}-reach"
                        else:
                            expected = ids[CARD_INDEX["reach"]]
                        rows.append({
                            "domain": domain.name, "split": "train", "context": context,
                            "question": question, "expected_op": expected, "lang": lang,
                            "family": f"path-reach/{kind}/{lang}/{index}",
                        })
    return rows


TWIN_TEMPLATES = Path(__file__).with_name("twin_templates.json")


def fill_twins(part: int, fills: int, seed: int) -> list[dict]:
    """Minimal pairs of one parity over the training domains: an out-of-scope request (target: the
    none card) and an in-scope twin that reuses its content words (target: the twin's card).
    Japanese pairs get Japanese nouns, as real Japanese questions use them."""
    pairs = json.loads(TWIN_TEMPLATES.read_text(encoding="utf-8"))
    rows = []
    for domain in DOMAINS:
        if domain.name not in TRAIN_DOMAINS:
            continue
        rng = random.Random(f"{seed}:{domain.name}:twins:{part}")
        context = _context(domain).to_dict()
        cards = context["operations"]
        for lang, entries in pairs.items():
            for index, pair in enumerate(entries):
                if index % 2 != part:
                    continue
                for _ in range(fills):
                    a, b = rng.sample(domain.item_names, 2)
                    year = rng.randint(domain.years[0], domain.years[1] - 6)
                    values = {
                        "items": domain.item_plural, "singular": domain.item_singular, "item": a,
                        "item2": b, "topic": rng.choice(domain.topics),
                        "category": rng.choice(domain.categories), "year_from": year,
                        "year_to": year + rng.randint(1, 6), "hops": rng.randint(1, 4),
                        "connectors": domain.connector_plural, "edge": domain.path_edge,
                        "team": rng.choice(domain.team_names),
                    }
                    if lang == "ja":
                        noun = JA_NOUNS.get(domain.item_plural, domain.item_plural)
                        values.update(items=noun, singular=noun, connectors=JA_NOUNS.get(
                            domain.connector_plural, domain.connector_plural))
                    family = f"twins/{lang}/{index}"
                    rows.append({
                        "domain": domain.name, "split": "train", "context": context,
                        "question": pair["oos"].format(**values), "expected_op": "none-of-these",
                        "oos": True, "lang": lang, "family": family,
                    })
                    rows.append({
                        "domain": domain.name, "split": "train", "context": context,
                        "question": pair["twin"].format(**values),
                        "expected_op": cards[CARD_INDEX[pair["op"]]]["id"], "lang": lang,
                        "family": family,
                    })
    return rows
