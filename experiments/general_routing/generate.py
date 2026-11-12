"""Generate a multi-domain, schema-held-out benchmark for a Gleaph routing context.

Usage:
    python3 generate.py --seed 7 --out data/examples.jsonl

The generated data is a proxy, not user traffic: each domain has a distinct graph type and a
six-card operation catalog (filter, text search, similar, shared connection, reachability,
access-constrained search). Domains are split by *domain*, never by example, so the test split
measures operation-card retrieval on graph schemas the model never saw.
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


@dataclass(frozen=True)
class Domain:
    name: str
    item_label: str
    item_plural: str
    item_singular: str
    connector_label: str
    connector_plural: str
    team_label: str
    team_plural: str
    path_edge: str
    connect_edge: str
    team_edge: str
    item_names: tuple[str, ...]
    connector_names: tuple[str, ...]
    team_names: tuple[str, ...]
    topics: tuple[str, ...]
    categories: tuple[str, ...]
    years: tuple[int, int]


DOMAINS: tuple[Domain, ...] = (
    Domain(
        "bibliographic", "Paper", "papers", "paper", "Author", "authors", "Team", "teams",
        "CITES", "AUTHORED_BY", "MEMBER_OF",
        ("GraphRAG retrieval", "Vector search", "Long-context evaluation", "Graph databases",
         "Query planning", "Distributed indexes", "Semantic parsing", "Knowledge fusion"),
        ("Ada", "Grace", "Alan", "Edsger", "Barbara", "Donald"),
        ("Platform", "Retrieval", "Graph"),
        ("machine learning", "graph databases", "long context", "vector indexing"),
        ("systems", "databases", "ML"), (1990, 2025),
    ),
    Domain(
        "movies", "Film", "films", "film", "Person", "people", "Team", "teams",
        "SEQUEL_OF", "ACTED_IN", "MEMBER_OF",
        ("Spirited Away", "Mulholland Drive", "Seven Samurai", "Yojimbo", "Interstellar",
         "The Matrix", "Blade Runner", "Arrival"),
        ("Toshiro", "Akira", "Harrison", "Keanu", "Natalie", "Ridley"),
        ("Platform", "Editorial", "Archive"),
        ("time travel", "space exploration", "samurai", "artificial intelligence"),
        ("science fiction", "drama", "action"), (1950, 2025),
    ),
    Domain(
        "commerce", "Product", "products", "product", "Brand", "brands", "Team", "teams",
        "ACCESSORY_OF", "MADE_BY", "MEMBER_OF",
        ("Studio Headphones", "Travel Backpack", "Desk Lamp", "Running Shoe", "Coffee Grinder",
         "Mechanical Keyboard", "Water Bottle", "Camera Bag"),
        ("Aster", "Northwind", "Kite", "Lumen", "Terra", "Mono"),
        ("Retail", "Support", "Catalog"),
        ("noise cancelling", "commuting", "minimal desk", "outdoor travel"),
        ("audio", "accessories", "home"), (2005, 2025),
    ),
    Domain(
        "biology", "Gene", "genes", "gene", "Protein", "proteins", "Team", "labs",
        "PATHWAY_OF", "ENCODES", "MEMBER_OF",
        ("TP53", "BRCA1", "EGFR", "KRAS", "MYC", "PTEN", "RB1", "APC"),
        ("p53", "BRCA1", "EGFR", "KRAS", "MYC", "PTEN"),
        ("Genomics", "Oncology", "Cell"),
        ("DNA repair", "cell growth", "apoptosis", "immune signaling"),
        ("repair", "signaling", "metabolism"), (1980, 2025),
    ),
    Domain(
        "social", "Post", "posts", "post", "User", "users", "Group", "groups",
        "REPLY_TO", "POSTED_BY", "MEMBER_OF",
        ("Launch notes", "GraphQL migration", "Release checklist", "Incident review",
         "Design critique", "Benchmark report", "Roadmap draft", "Hiring update"),
        ("ada", "grace", "alan", "edsger", "barbara", "donald"),
        ("Core", "Platform", "Community"),
        ("release process", "incident response", "graph API", "hiring"),
        ("announcement", "discussion", "question"), (2015, 2025),
    ),
    Domain(
        "organization", "Project", "projects", "project", "Employee", "employees", "Team", "teams",
        "DEPENDS_ON", "OWNED_BY", "MEMBER_OF",
        ("Atlas", "Beacon", "Cascade", "Delta", "Ember", "Fathom", "Grove", "Harbor"),
        ("Ada", "Grace", "Alan", "Edsger", "Barbara", "Donald"),
        ("Platform", "Data", "Security"),
        ("migration", "cost reduction", "reliability", "onboarding"),
        ("infrastructure", "analytics", "security"), (2018, 2025),
    ),
    Domain(
        "legal", "Case", "cases", "case", "Judge", "judges", "Court", "courts",
        "CITES", "DECIDED_BY", "MEMBER_OF",
        ("Roe v. Wade", "Brown v. Board", "Miranda v. Arizona", "Marbury v. Madison",
         "Katz v. United States", "Gideon v. Wainwright", "Loving v. Virginia", "Obergefell v. Hodges"),
        ("Warren", "Marshall", "Brennan", "Stewart", "Black", "Douglas"),
        ("Supreme Court", "Appellate", "District"),
        ("privacy", "equal protection", "due process", "free speech"),
        ("constitutional", "criminal", "civil"), (1950, 2020),
    ),
    Domain(
        "travel", "City", "cities", "city", "Station", "stations", "Region", "regions",
        "ROUTE_TO", "SERVED_BY", "MEMBER_OF",
        ("Kyoto", "Osaka", "Nara", "Kobe", "Tokyo", "Sapporo", "Fukuoka", "Sendai"),
        ("Central", "North", "Harbor", "Airport", "Garden", "Castle"),
        ("Kansai", "Kanto", "Tohoku"),
        ("temples", "nightlife", "nature", "food"),
        ("coastal", "mountain", "urban"), (1990, 2025),
    ),
)

TRAIN_DOMAINS = tuple(domain.name for domain in DOMAINS[:5])
DEV_DOMAINS = (DOMAINS[5].name,)
TEST_DOMAINS = tuple(domain.name for domain in DOMAINS[6:])
OOS_QUESTIONS = (
    "What is the weather in Tokyo tomorrow?",
    "Tell me a joke.",
    "Who won the 2010 World Cup?",
    "How do I bake sourdough bread?",
    "What time is it in New York?",
    "Recommend a good pizza place.",
)


def _schema(domain: Domain) -> GraphSchema:
    item_properties = (
        ("name", "string"),
        ("year", "int"),
        ("category", "string"),
        ("text", "string"),
    )
    return GraphSchema(
        labels=(
            LabelSpec(domain.item_label, item_properties),
            LabelSpec(domain.connector_label, (("name", "string"),)),
            LabelSpec(domain.team_label, (("name", "string"),)),
        ),
        edges=(
            EdgeSpec(domain.connect_edge, domain.item_label, domain.connector_label),
            EdgeSpec(domain.team_edge, domain.connector_label, domain.team_label),
            EdgeSpec(domain.path_edge, domain.item_label, domain.item_label),
        ),
    )


def _catalog(domain: Domain) -> tuple[OperationCard, ...]:
    items = domain.item_plural
    singular = domain.item_singular
    return (
        OperationCard(
            f"{items}-by-year-and-category",
            f"List {items} whose release year is inside a range and whose category matches the "
            f"requested category.",
            (
                ParameterSpec("year_from", "int"),
                ParameterSpec("year_to", "int"),
                ParameterSpec("category", "string"),
            ),
            ("name", "year"),
        ),
        OperationCard(
            f"search-{items}",
            f"Full-text search over {items} by their text or description.",
            (ParameterSpec("text", "string"),),
            ("name", "score"),
        ),
        OperationCard(
            f"similar-{items}",
            f"Find {items} semantically similar to an anchor {singular}.",
            (ParameterSpec("anchor", "string"),),
            ("name", "similarity"),
        ),
        OperationCard(
            f"common-{domain.connector_plural}",
            f"Find {domain.connector_plural} connected to both of two {items}.",
            (ParameterSpec("left", "string"), ParameterSpec("right", "string")),
            (domain.connector_plural,),
        ),
        OperationCard(
            f"{domain.path_edge.lower()}-reach",
            f"Follow {domain.path_edge} from a starting {singular} for a bounded number of hops.",
            (ParameterSpec("start", "string"), ParameterSpec("hops", "int")),
            ("name", "depth"),
        ),
        OperationCard(
            f"{domain.team_plural}-readable-{items}",
            f"Search {items} by topic that a member of a {domain.team_label} can read.",
            (ParameterSpec("topic", "string"), ParameterSpec("team", "string")),
            ("name", "score"),
        ),
    )


def _context(domain: Domain) -> RoutingContext:
    return RoutingContext(schema=_schema(domain), operations=_catalog(domain))


def _positive(domain: Domain, index: int, rng: random.Random) -> dict:
    item = rng.choice(domain.item_names)
    topic = rng.choice(domain.topics)
    category = rng.choice(domain.categories)
    connector = rng.choice(domain.connector_names)
    other_connector = rng.choice([name for name in domain.connector_names if name != connector])
    team = rng.choice(domain.team_names)
    year_from = rng.randint(domain.years[0], domain.years[1] - 5)
    year_to = year_from + rng.randint(1, 5)
    hops = rng.randint(1, 3)
    cards = _catalog(domain)
    if index == 0:
        question = f"Which {domain.item_plural} came out between {year_from} and {year_to} in the {category} category?"
        gold, slots = cards[0].id, {"year_from": year_from, "year_to": year_to, "category": category}
    elif index == 1:
        question = f"Find {domain.item_plural} about {topic}."
        gold, slots = cards[1].id, {"text": topic}
    elif index == 2:
        question = f"Which {domain.item_plural} are similar to {item}?"
        gold, slots = cards[2].id, {"anchor": item}
    elif index == 3:
        question = f"Which {domain.connector_plural} appear in both {item} and {rng.choice(domain.item_names)}?"
        gold, slots = cards[3].id, {"left": item, "right": rng.choice(domain.item_names)}
    elif index == 4:
        question = f"Starting from {item}, which {domain.item_plural} are reachable through {domain.path_edge} within {hops} hops?"
        gold, slots = cards[4].id, {"start": item, "hops": hops}
    else:
        question = f"Which {domain.item_plural} about {topic} can {team} read?"
        gold, slots = cards[5].id, {"topic": topic, "team": team}
    return {
        "question": question,
        "expected_op": gold,
        "slots": slots,
        "lang": "en",
        "family": f"{domain.name}/{gold}",
    }


def generate_examples(seed: int = 7, per_op: int = 8) -> list[dict]:
    """Generate examples for every domain; domains are assigned to one split each."""
    examples: list[dict] = []
    for domain in DOMAINS:
        split = (
            "train" if domain.name in TRAIN_DOMAINS
            else "dev" if domain.name in DEV_DOMAINS
            else "test"
        )
        context = _context(domain)
        rng = random.Random(f"{seed}:{domain.name}")
        for index in range(6):
            for _ in range(per_op):
                example = _positive(domain, index, rng)
                example["split"] = split
                example["domain"] = domain.name
                example["context"] = context.to_dict()
                examples.append(example)
        for question in OOS_QUESTIONS[:5]:
            examples.append({
                "question": question,
                "expected_op": "none-of-these",
                "slots": {},
                "lang": "en",
                "family": f"{domain.name}/oos",
                "split": split,
                "domain": domain.name,
                "context": context.to_dict(),
                "oos": True,
            })
    rng = random.Random(seed)
    rng.shuffle(examples)
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--per-op", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("data/examples.jsonl"))
    args = parser.parse_args()
    examples = generate_examples(args.seed, args.per_op)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {len(examples)} examples to {args.out}")


if __name__ == "__main__":
    main()
