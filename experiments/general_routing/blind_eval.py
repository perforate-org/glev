"""Build the blind routing suite: unseen schemas, unseen card wording, unseen templates.

    python3 blind_eval.py --out ../../crates/glev-eval/suites/blind-v1.jsonl

The fixture's real-style slices are small (14 to 106 questions each, so a 95% interval on top-1
is several points to twenty points wide) and the synthetic slices reuse the generator's own
templates. This suite is the yardstick for comparing models:

- eight domains that no other generator or fixture uses (dev: the first four, test: the rest),
  and the templates split the same way (dev: even-numbered, test: odd-numbered), so a fix tuned
  on dev phrasings is not rewarded on test;
- half the domains describe their operations with reworded cards (other ids, other descriptions,
  another card order), so a model cannot lean on the training catalogs' wording;
- every question comes from templates written for this suite only (five English and five
  Japanese per operation), each cue unambiguous: an access question always names the group and
  a reading verb, a search question never names a group;
- out-of-scope questions are mostly *near* the domain (counting, deleting, translating,
  aggregating the graph's own items) with a few far ones, because near out-of-scope questions
  are the ones a confidence threshold cannot separate.

The suite is evaluation data: `experiments/teacher/build_corpus.py` drops its questions, and no
script trains on it.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

from context import (
    EdgeSpec,
    GraphSchema,
    LabelSpec,
    OperationCard,
    ParameterSpec,
    RoutingContext,
)

FILLS_PER_TEMPLATE = 4


@dataclass(frozen=True)
class Domain:
    name: str
    item_label: str
    items: str
    item: str
    connector_label: str
    connectors: str
    group_label: str
    groups: str
    path_edge: str
    connect_edge: str
    group_edge: str
    item_names: tuple[str, ...]
    group_names: tuple[str, ...]
    topics: tuple[str, ...]
    categories: tuple[str, ...]
    years: tuple[int, int]
    reworded: bool


DOMAINS: tuple[Domain, ...] = (
    Domain(
        "music", "Album", "albums", "album", "Artist", "artists", "Label", "labels",
        "SAMPLES", "PERFORMED_BY", "SIGNED_TO",
        ("Blue Train", "Kind of Blue", "Homogenic", "Discovery", "Remain in Light", "Ok Computer"),
        ("Verve", "Blue Note", "Warp"),
        ("modal jazz", "field recordings", "drum machines", "string arrangements"),
        ("jazz", "electronic", "rock"), (1955, 2024), False,
    ),
    Domain(
        "clinical", "Trial", "trials", "trial", "Investigator", "investigators", "Hospital",
        "hospitals", "EXTENDS", "LED_BY", "AFFILIATED_WITH",
        ("ASPIRE-2", "HORIZON", "BEACON", "NOVA-7", "SUMMIT", "KESTREL"),
        ("St Mary", "Riverside", "Hokuto General"),
        ("insulin dosing", "sleep apnea", "statin therapy", "childhood asthma"),
        ("phase 2", "phase 3", "observational"), (1998, 2025), True,
    ),
    Domain(
        "recipes", "Recipe", "recipes", "recipe", "Chef", "chefs", "Kitchen", "kitchens",
        "VARIATION_OF", "CREATED_BY", "WORKS_AT",
        ("Miso Ramen", "Paella", "Shakshuka", "Okonomiyaki", "Pho", "Ratatouille"),
        ("Test Kitchen", "Night Kitchen", "Harbor Kitchen"),
        ("fermentation", "smoked fish", "gluten free baking", "street food"),
        ("vegetarian", "seafood", "dessert"), (1980, 2025), False,
    ),
    Domain(
        "software", "Repository", "repositories", "repository", "Maintainer", "maintainers",
        "Organization", "organizations", "FORKED_FROM", "MAINTAINED_BY", "BELONGS_TO",
        ("tokio", "serde", "ripgrep", "sqlite", "redis", "nginx"),
        ("Core Infra", "Tooling Guild", "Security Team"),
        ("memory safety", "async runtimes", "query planning", "TLS handshakes"),
        ("library", "cli", "server"), (2000, 2025), True,
    ),
    Domain(
        "sports", "Match", "matches", "match", "Player", "players", "Club", "clubs",
        "REMATCH_OF", "PLAYED_IN", "PLAYS_FOR",
        ("Final 1998", "Derby Day", "Cup Semi", "Opening Night", "Winter Classic", "Grand Final"),
        ("Harbor FC", "Northern United", "Kanto Stars"),
        ("penalty shootouts", "comebacks", "red cards", "extra time"),
        ("league", "cup", "friendly"), (1970, 2025), False,
    ),
    Domain(
        "courses", "Course", "courses", "course", "Instructor", "instructors", "Department",
        "departments", "PREREQUISITE_OF", "TAUGHT_BY", "IN_DEPARTMENT",
        ("Linear Algebra", "Organic Chemistry", "Compilers", "Microeconomics", "Ethics", "Topology"),
        ("Mathematics", "Physics", "Philosophy"),
        ("proof writing", "lab safety", "game theory", "parsing"),
        ("undergraduate", "graduate", "seminar"), (1990, 2025), True,
    ),
    Domain(
        "aviation", "Flight", "flights", "flight", "Crew", "crew members", "Airline", "airlines",
        "CONNECTS_TO", "STAFFED_BY", "EMPLOYED_BY",
        ("NH 21", "JL 5", "BA 7", "QF 1", "LH 400", "SQ 12"),
        ("Sky Nippon", "Pacific Air", "Euro Wings Club"),
        ("turbulence", "diversions", "overnight layovers", "de-icing"),
        ("domestic", "international", "charter"), (1985, 2025), False,
    ),
    Domain(
        "museum", "Artwork", "artworks", "artwork", "Curator", "curators", "Gallery", "galleries",
        "INFLUENCED", "CURATED_BY", "ASSIGNED_TO",
        ("Water Lilies", "The Great Wave", "Guernica", "Nighthawks", "The Kiss", "Starry Night"),
        ("East Wing", "Modern Hall", "Print Room"),
        ("woodblock printing", "impasto", "restoration", "pigment analysis"),
        ("painting", "print", "sculpture"), (1850, 2024), True,
    ),
)
DEV_DOMAINS = tuple(domain.name for domain in DOMAINS[:4])


def _schema(domain: Domain) -> GraphSchema:
    return GraphSchema(
        labels=(
            LabelSpec(domain.item_label, (
                ("name", "string"), ("year", "int"), ("category", "string"), ("text", "string"),
            )),
            LabelSpec(domain.connector_label, (("name", "string"),)),
            LabelSpec(domain.group_label, (("name", "string"),)),
        ),
        edges=(
            EdgeSpec(domain.connect_edge, domain.item_label, domain.connector_label),
            EdgeSpec(domain.group_edge, domain.connector_label, domain.group_label),
            EdgeSpec(domain.path_edge, domain.item_label, domain.item_label),
        ),
    )


OPS = ("filter", "search", "similar", "shared", "reach", "access")


def _cards(domain: Domain) -> dict[str, OperationCard]:
    """The six operations, keyed by kind, in the training catalogs' wording or reworded."""
    items, item, edge = domain.items, domain.item, domain.path_edge
    slug = items.replace(" ", "-")
    connectors = domain.connectors.replace(" ", "-")
    groups = domain.groups.replace(" ", "-")
    period = (ParameterSpec("year_from", "int"), ParameterSpec("year_to", "int"),
              ParameterSpec("category", "string"))
    if not domain.reworded:
        return {
            "filter": OperationCard(
                f"{slug}-by-year-and-category",
                f"List {items} whose release year is inside a range and whose category matches "
                f"the requested category.", period, ("name", "year")),
            "search": OperationCard(
                f"search-{slug}", f"Full-text search over {items} by their text or description.",
                (ParameterSpec("text", "string"),), ("name", "score")),
            "similar": OperationCard(
                f"similar-{slug}", f"Find {items} semantically similar to an anchor {item}.",
                (ParameterSpec("anchor", "string"),), ("name", "similarity")),
            "shared": OperationCard(
                f"common-{connectors}",
                f"Find {domain.connectors} connected to both of two {items}.",
                (ParameterSpec("left", "string"), ParameterSpec("right", "string")),
                (domain.connectors,)),
            "reach": OperationCard(
                f"{edge.lower()}-reach",
                f"Follow {edge} from a starting {item} for a bounded number of hops.",
                (ParameterSpec("start", "string"), ParameterSpec("hops", "int")),
                ("name", "depth")),
            "access": OperationCard(
                f"{groups}-readable-{slug}",
                f"Search {items} by topic that a member of a {domain.group_label} can read.",
                (ParameterSpec("topic", "string"), ParameterSpec("team", "string")),
                ("name", "score")),
        }
    return {
        "filter": OperationCard(
            f"{slug}-in-period",
            f"Return {items} dated within a span of years, restricted to one category.",
            period, ("name", "year")),
        "search": OperationCard(
            f"{slug}-fulltext", f"Keyword lookup in the body text of {items}.",
            (ParameterSpec("text", "string"),), ("name", "score")),
        "similar": OperationCard(
            f"{slug}-like", f"Nearest-neighbour {items} to a given {item}, by embedding.",
            (ParameterSpec("anchor", "string"),), ("name", "similarity")),
        "shared": OperationCard(
            f"{connectors}-in-common",
            f"The {domain.connectors} that two given {items} both link to.",
            (ParameterSpec("left", "string"), ParameterSpec("right", "string")),
            (domain.connectors,)),
        "reach": OperationCard(
            f"{edge.lower()}-traversal",
            f"Walk the {edge} relation outward from one {item}, up to a hop limit.",
            (ParameterSpec("start", "string"), ParameterSpec("hops", "int")),
            ("name", "depth")),
        "access": OperationCard(
            f"{groups}-visible-{slug}",
            f"Topic search over {items}, limited to what a given {domain.group_label} is "
            f"permitted to see.",
            (ParameterSpec("topic", "string"), ParameterSpec("team", "string")),
            ("name", "score")),
    }


# Five English and five Japanese templates per operation, written for this suite only.
TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "filter": (
        ("en", "Give me {category} {items} dated {y1} to {y2}."),
        ("en", "Any {category} {items} from between {y1} and {y2}?"),
        ("en", "{items} in {category}, years {y1} through {y2}, please."),
        ("en", "Filter {items}: category {category}, from {y1} until {y2}."),
        ("en", "What {category} {items} do we have from {y1}-{y2}?"),
        ("ja", "{y1}年〜{y2}年の{category}の{items}を一覧で"),
        ("ja", "{category}に分類される{y1}年から{y2}年までの{items}"),
        ("ja", "{y1}年から{y2}年に出た{category}の{items}を見せて"),
        ("ja", "期間{y1}〜{y2}年、カテゴリ{category}で{items}を絞り込んで"),
        ("ja", "{category}の{items}のうち{y1}年から{y2}年のもの"),
    ),
    "search": (
        ("en", "Look up {items} on {topic}."),
        ("en", "Anything in the {items} about {topic}?"),
        ("en", "{items} whose text brings up {topic}."),
        ("en", "Keyword search {items}: {topic}."),
        ("en", "Pull up {items} that deal with {topic}."),
        ("ja", "{topic}に触れている{items}を探して"),
        ("ja", "{topic}がテーマの{items}"),
        ("ja", "{items}を「{topic}」で全文検索"),
        ("ja", "{topic}について述べた{items}はある？"),
        ("ja", "本文で{topic}を取り上げている{items}"),
    ),
    "similar": (
        ("en", "More {items} along the lines of {item}."),
        ("en", "If I liked {item}, what other {items} would suit me?"),
        ("en", "{items} resembling {item}."),
        ("en", "Show {items} that are a lot like {item}."),
        ("en", "Find lookalikes of {item}."),
        ("ja", "{item}みたいな{items}をもっと"),
        ("ja", "{item}が好きな人に合う{items}"),
        ("ja", "{item}と似ている{items}を挙げて"),
        ("ja", "{item}に近い雰囲気の{items}"),
        ("ja", "{item}の類似{items}"),
    ),
    "shared": (
        ("en", "Who are the {connectors} linked to both {a} and {b}?"),
        ("en", "{connectors} that {a} and {b} have in common."),
        ("en", "Which {connectors} show up in {a} as well as {b}?"),
        ("en", "List {connectors} common to {a} and {b}."),
        ("en", "Overlap of {connectors} between {a} and {b}."),
        ("ja", "{a}と{b}のどちらにも関係する{connectors}"),
        ("ja", "{a}と{b}で重なっている{connectors}は？"),
        ("ja", "{a}にも{b}にも登場する{connectors}"),
        ("ja", "{a}と{b}に共通の{connectors}を一覧"),
        ("ja", "{a}・{b}両方の{connectors}"),
    ),
    "reach": (
        ("en", "Walk {edge} out from {item}, {hops} hops max."),
        ("en", "What {items} lie within {hops} {edge} hops of {item}?"),
        ("en", "Traverse {edge} starting at {item} up to depth {hops}."),
        ("en", "{items} reachable from {item} over {edge} in at most {hops} hops."),
        ("en", "Expand {item} along {edge} for {hops} levels."),
        ("ja", "{item}から{edge}を最大{hops}ホップ辿った{items}"),
        ("ja", "{item}を起点に{edge}で{hops}段先まで"),
        ("ja", "{edge}関係を{item}から{hops}回たどる"),
        ("ja", "{item}から{edge}経由で{hops}ホップ以内に届く{items}"),
        ("ja", "{item}の{edge}を深さ{hops}まで展開"),
    ),
    "access": (
        ("en", "Which {topic} {items} is {team} permitted to read?"),
        ("en", "{items} about {topic} that {team} has read access to."),
        ("en", "Restricted to what {team} may read: {items} on {topic}."),
        ("en", "Can {team} read any {items} on {topic}? List them."),
        ("en", "{topic} {items} visible to {team} members."),
        ("ja", "{team}が閲覧を許可されている{topic}の{items}"),
        ("ja", "{team}のメンバーが読める{topic}関連の{items}"),
        ("ja", "{topic}の{items}のうち{team}に閲覧権限があるもの"),
        ("ja", "{team}が読むことのできる{topic}の{items}を探して"),
        ("ja", "閲覧者{team}で{topic}の{items}を検索"),
    ),
}

# Out of scope but about the graph's own items: counting, writing, translating, aggregating,
# ranking by a property the catalog has no operation for.
NEAR_OOS: tuple[tuple[str, str], ...] = (
    ("en", "How many {items} are there in total?"),
    ("en", "Delete the {noun} {name} from the graph."),
    ("en", "Translate the description of {name} into French."),
    ("en", "What is the average year of {category} {items}?"),
    ("ja", "{items}は全部で何件ある？"),
    ("ja", "{name}という{noun}を新しく登録して"),
    ("ja", "{name}の説明を英語に翻訳して"),
    ("ja", "{category}の{items}で一番古いのはいつ？"),
)
FAR_OOS: tuple[tuple[str, str], ...] = (
    ("en", "What is the capital of Australia?"),
    ("en", "Set an alarm for 6:30 tomorrow."),
    ("en", "How do I reset my router password?"),
    ("en", "Convert 30 degrees Celsius to Fahrenheit."),
    ("ja", "円をドルに換算して"),
    ("ja", "近くのコンビニはどこ？"),
    ("ja", "今日のニュースを要約して"),
    ("ja", "週末に雨は降りますか"),
)


def _fill(domain: Domain, rng: random.Random) -> dict:
    a, b = rng.sample(domain.item_names, 2)
    y1 = rng.randint(domain.years[0], domain.years[1] - 6)
    return {
        "items": domain.items, "noun": domain.item, "item": a, "a": a, "b": b, "name": a,
        "connectors": domain.connectors, "edge": domain.path_edge,
        "topic": rng.choice(domain.topics), "category": rng.choice(domain.categories),
        "team": rng.choice(domain.group_names),
        "y1": y1, "y2": y1 + rng.randint(1, 6), "hops": rng.randint(1, 4),
    }


def _context(domain: Domain, rng: random.Random) -> dict:
    cards = list(_cards(domain).values())
    if domain.reworded:
        rng.shuffle(cards)
    return RoutingContext(schema=_schema(domain), operations=tuple(cards)).to_dict()


def generate(seed: int) -> list[dict]:
    rows: list[dict] = []
    for domain in DOMAINS:
        rng = random.Random(f"{seed}:{domain.name}:blind")
        split = "dev" if domain.name in DEV_DOMAINS else "test"
        # Templates are split too: dev domains use the even-numbered ones, test domains the
        # odd-numbered ones, so nothing tuned on dev phrasings carries over to test for free.
        parity = 0 if split == "dev" else 1
        context = _context(domain, rng)
        cards = _cards(domain)
        base = {"suite": "blind", "split": split, "domain": domain.name, "context": context}
        for kind in OPS:
            for index, (lang, template) in enumerate(TEMPLATES[kind]):
                if index % 2 != parity:
                    continue
                for _ in range(FILLS_PER_TEMPLATE):
                    rows.append(dict(
                        base, question=template.format(**_fill(domain, rng)), lang=lang,
                        expected_op=cards[kind].id, oos=False, template=f"{kind}/{index}",
                    ))
        for index, (lang, template) in enumerate(NEAR_OOS):
            if index % 2 != parity:
                continue
            for _ in range(FILLS_PER_TEMPLATE):
                rows.append(dict(
                    base, question=template.format(**_fill(domain, rng)), lang=lang,
                    expected_op="none-of-these", oos=True, template=f"near-oos/{index}",
                ))
        for index, (lang, question) in enumerate(FAR_OOS):
            if index % 2 != parity:
                continue
            rows.append(dict(
                base, question=question, lang=lang, expected_op="none-of-these", oos=True,
                template=f"far-oos/{index}",
            ))
    deduplicated: dict[tuple[str, str], dict] = {}
    for row in rows:
        deduplicated.setdefault((row["domain"], row["question"]), row)
    return list(deduplicated.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = generate(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")) + "\n")
    oos = sum(row["oos"] for row in rows)
    print(f"wrote {len(rows)} rows ({len(rows) - oos} in scope, {oos} out of scope) to {args.out}")


if __name__ == "__main__":
    main()
