"""Fine-tune the static embedding table for routing (`glev-embed` model version 4).

The pretrained table (`mrl128-v1`) ranks cards by cosine but does not know which wordings select
which operation. This script trains its rows so that, for each training question, the cosine with
the expected card beats the cosine with the other cards of the same context (softmax over the
context's cards, temperature `--tau`). Only rows that occur in the training texts move; pretrained
neighbours of a moved word stay where they were, which is what lets a wording learned on the
training domains carry to unseen domains and card texts. With `--none-card`, every question is
also scored against `NONE_CARD_TEXT`, and the out-of-scope templates must land nearest it.
With `--path-reach`, `path_reach_templates.json` is filled over a wider catalog (a second reach
card over another relationship and a shortest-path card), so that the table learns which
relationship a reach question names and what a shortest-path question looks like; the training
catalogs otherwise hold one reach card and no path card.

Training questions: the student's corpus (`experiments/teacher/build_corpus.py`) plus
`style_templates.json` (and with `--none-card` `oos_templates.json`) filled over the five training
domains of `generate.py`. The templates were written for this purpose by LLM writers shown only
the six operation definitions, never the fixture, the blind suite or the probe. From the first
writer, who was given example synonyms, the ten templates whose wording coincides with known
blind-suite failures ("lookalikes", "along the lines of", "in the vein of", "reminiscent of",
"same vibe", "fans of", "好きな人", "好きなら", "合う") were removed before any measurement; the
later writers were given no examples. Even-numbered templates train; odd-numbered ones are filled
into `--heldout-out` (a style-held-out set).

    cargo build --release -p glev-embed --example table_rows
    python3 experiments/teacher/build_corpus.py --out target/teacher/train-input.jsonl
    python3 experiments/static_embed/tune_table.py --corpus target/teacher/train-input.jsonl \\
        --base target/embed/mrl128-v1.bin --weight 12 --model-version 4 --none-card --path-reach \\
        --out crates/glev-embed/artifacts/mrl128-v4.bin

Needs `torch` (CPU is enough: about ten seconds). One thread, fixed seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "general_routing"))
from generate import DOMAINS, TRAIN_DOMAINS, _context  # noqa: E402

TABLE_ROWS = ROOT / "target" / "release" / "examples" / "table_rows"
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
# The text of the abstain "card" (`glev_student::hybrid::NONE_CARD_TEXT`): every question is also
# scored against it, and out-of-scope training questions must land nearest it.
NONE_CARD_TEXT = "none-of-these. The request asks for something no operation of this catalog provides."
CARD_INDEX = {"filter": 0, "search": 1, "similar": 2, "shared": 3, "reach": 4, "access": 5}
# GLEVEMB1 header: magic (8), model version, spec version, vocab, specials, rows, dim, max chars,
# unk id (u32 each), scale, weight (f32 each).
VERSION_AT, ROWS_AT, SCALE_AT, WEIGHT_AT = 8, 24, 40, 44
DIGEST = 32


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


def card_text(card: dict) -> str:
    """`RoutingContext::operation_text`."""
    parameters = ", ".join(f"{p['name']}:{p['type']}" for p in card.get("parameters", []))
    return f"{card['id']}. {card['description']} Parameters: {parameters}."


def table_rows(texts: list[str]) -> list[list[int]]:
    lines = "".join(json.dumps(text, ensure_ascii=False) + "\n" for text in texts)
    result = subprocess.run([str(TABLE_ROWS)], input=lines, capture_output=True, text=True,
                            check=True)
    return [json.loads(line) for line in result.stdout.splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, nargs="+", required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--model-version", type=int, required=True)
    parser.add_argument("--heldout-out", type=Path)
    parser.add_argument("--path-reach", action="store_true",
                        help="add path_reach_templates.json over catalogs with a second reach "
                             "card and a shortest-path card")
    parser.add_argument("--none-card", action="store_true",
                        help="score every question against NONE_CARD_TEXT too and train the "
                             "out-of-scope templates to land nearest it")
    parser.add_argument("--fills", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.3)
    parser.add_argument("--tau", type=float, default=20.0)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    examples = [json.loads(line) for path in args.corpus
                for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples += fill_templates(0, args.fills, args.seed)
    if args.path_reach:
        examples += fill_path_reach(0, args.fills, args.seed)
    if args.none_card:
        examples += fill_oos(0, args.fills, args.seed)
    if args.heldout_out:
        args.heldout_out.parent.mkdir(parents=True, exist_ok=True)
        heldout = fill_templates(1, 1, args.seed)
        if args.none_card:
            heldout += fill_oos(1, 1, args.seed)
        with args.heldout_out.open("w", encoding="utf-8") as handle:
            for row in heldout:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    data, texts = [], {}
    for row in examples:
        cards = row["context"]["operations"]
        ids = [card["id"] for card in cards]
        card_texts = [card_text(card) for card in cards]
        if args.none_card:
            ids.append("none-of-these")
            card_texts.append(NONE_CARD_TEXT)
        if row.get("expected_op") not in ids:
            continue
        for text in (row["question"], *card_texts):
            texts.setdefault(text, None)
        data.append((row["question"], card_texts, ids.index(row["expected_op"])))
    order = list(texts)
    for text, rows in zip(order, table_rows(order)):
        texts[text] = rows

    raw = args.base.read_bytes()
    count, = struct.unpack_from("<I", raw, ROWS_AT)
    dim, = struct.unpack_from("<I", raw, ROWS_AT + 4)
    start = len(raw) - DIGEST - count * dim
    table = np.frombuffer(raw[start:len(raw) - DIGEST], dtype=np.int8).reshape(count, dim)
    used = sorted({row for rows in texts.values() for row in rows})
    local = {row: index for index, row in enumerate(used)}
    for text in texts:
        texts[text] = [local[row] for row in texts[text]]
    weights = torch.tensor(table[used].astype(np.float32), requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=args.lr)

    def vectors(batch: list[str]) -> torch.Tensor:
        flat, offsets = [], []
        for text in batch:
            offsets.append(len(flat))
            flat.extend(texts[text])
        summed = torch.nn.functional.embedding_bag(
            torch.tensor(flat, dtype=torch.long), weights,
            torch.tensor(offsets, dtype=torch.long), mode="sum")
        return summed / (summed.norm(dim=1, keepdim=True) + 1e-9)

    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        rng.shuffle(data)
        right = 0
        for at in range(0, len(data), args.batch):
            batch = data[at:at + args.batch]
            questions = vectors([question for question, _, _ in batch])
            loss = torch.zeros(())
            for index, (_, card_texts, expected) in enumerate(batch):
                scores = args.tau * (vectors(card_texts) @ questions[index])
                loss = loss + torch.nn.functional.cross_entropy(
                    scores[None], torch.tensor([expected]))
                right += int(scores.argmax().item() == expected)
            optimizer.zero_grad()
            (loss / len(batch)).backward()
            optimizer.step()
        print(f"epoch {epoch}: {len(data)} questions, cosine top-1 during the epoch "
              f"{right / len(data):.3f}")

    tuned = table.copy()
    tuned[used] = np.clip(np.rint(weights.detach().numpy()), -127, 127).astype(np.int8)
    changed = int((tuned != table).any(axis=1).sum())
    body = bytearray(raw[:start])
    struct.pack_into("<I", body, VERSION_AT, args.model_version)
    struct.pack_into("<f", body, WEIGHT_AT, args.weight)
    body += tuned.tobytes()
    args.out.write_bytes(bytes(body) + hashlib.sha256(body).digest())
    print(f"{changed} of {count} rows changed; wrote {args.out} "
          f"(sha256 {hashlib.sha256(args.out.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    main()
