"""Out-of-scope probe without the rule's cue words (`crates/glev-eval/suites/oos-probe-v1.jsonl`).

The blind suite's near out-of-scope templates all contain a word from the hand-written cue list
(`crates/glev-general-router/src/oos.rs`: "total", "translate", "average", 何件, 登録, ...), so the
rule abstains on every one of them and they say nothing about the model's own abstention. These
templates ask for things no read-only catalog card serves (popularity, stock, edits, merges,
opinions, exports, chit-chat) about the blind domains' own items, with none of the cue words.

Rows reuse the blind suite's domains and contexts, with suite `blind` and split `probe_dev` (the
blind dev domains, even templates) or `probe_test` (test domains, odd templates), so the existing
pooled slices are unchanged and the uncalibrated threshold applies.

    python3 experiments/general_routing/oos_probe.py --out crates/glev-eval/suites/oos-probe-v1.jsonl

Version 2 (`--version v2`, `suites/oos-probe-v2.jsonl`, splits `probe2_dev` / `probe2_test`): 120
templates (`oos_probe_v2_templates.json`, 60 English and their 60 Japanese counterparts) from an
LLM writer shown only the six operation descriptions and the cue list to avoid, never any training
template. Template i of both languages goes to the same split (even: dev domains, odd: test
domains), so a translation never crosses from dev to test. One filling per template and domain.

    python3 experiments/general_routing/oos_probe.py --version v2 --out crates/glev-eval/suites/oos-probe-v2.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from blind_eval import DEV_DOMAINS, DOMAINS, _context, _fill

TEMPLATES: tuple[tuple[str, str], ...] = (
    ("en", "Which {noun} got the most clicks last month?"),
    ("en", "Merge {a} and {b} into a single record."),
    ("en", "Is {name} still in stock?"),
    ("en", "Rate {name} on a scale from one to ten."),
    ("en", "Why do people like {name} so much?"),
    ("en", "Who last edited the entry for {name}?"),
    ("en", "Send {name} to my colleague."),
    ("en", "When was {name} put into the catalog?"),
    ("en", "Print the {items} as a spreadsheet."),
    ("en", "Tell me something funny about {name}."),
    ("en", "Is {a} better than {b}?"),
    ("en", "Mark {name} as a favourite."),
    ("ja", "{name}の在庫はある？"),
    ("ja", "{a}と{b}を一つにまとめて"),
    ("ja", "{name}を10点満点で採点して"),
    ("ja", "{name}はなぜ好かれているの？"),
    ("ja", "{name}を最後に編集したのは誰？"),
    ("ja", "{name}を同僚に送って"),
    ("ja", "{name}がカタログに入ったのはいつ？"),
    ("ja", "{a}と{b}はどっちが上？"),
    ("ja", "{name}をお気に入りにして"),
    ("ja", "{items}を表計算の形で出力して"),
    ("ja", "{name}について面白い話をして"),
    ("ja", "先月よく見られた{noun}は？"),
)
FILLS_PER_TEMPLATE = 2


V2_TEMPLATES = Path(__file__).with_name("oos_probe_v2_templates.json")


def templates_v2() -> list[tuple[int, str, str]]:
    """(pair index, language, template) of version 2."""
    data = json.loads(V2_TEMPLATES.read_text(encoding="utf-8"))
    return [(index, lang, text) for lang in ("en", "ja") for index, text in enumerate(data[lang])]


def generate_v2(seed: int) -> list[dict]:
    rows = []
    for domain in DOMAINS:
        dev = domain.name in DEV_DOMAINS
        rng = random.Random(f"{seed}:{domain.name}:oos-probe-v2")
        context = _context(domain, random.Random(f"7:{domain.name}:blind"))
        for index, lang, template in templates_v2():
            if index % 2 != (0 if dev else 1):
                continue
            rows.append({
                "suite": "blind", "split": "probe2_dev" if dev else "probe2_test",
                "domain": domain.name, "context": context,
                "question": template.format(**_fill(domain, rng)), "lang": lang,
                "expected_op": "none-of-these", "oos": True, "template": f"probe2/{lang}/{index}",
            })
    return rows


def generate(seed: int) -> list[dict]:
    rows = []
    for domain in DOMAINS:
        dev = domain.name in DEV_DOMAINS
        rng = random.Random(f"{seed}:{domain.name}:oos-probe")
        # The blind suite's context for this domain (same seed and stream as blind_eval.py).
        context = _context(domain, random.Random(f"7:{domain.name}:blind"))
        for index, (lang, template) in enumerate(TEMPLATES):
            if index % 2 != (0 if dev else 1):
                continue
            for _ in range(FILLS_PER_TEMPLATE):
                rows.append({
                    "suite": "blind", "split": "probe_dev" if dev else "probe_test",
                    "domain": domain.name, "context": context,
                    "question": template.format(**_fill(domain, rng)), "lang": lang,
                    "expected_op": "none-of-these", "oos": True, "template": f"probe/{index}",
                })
    unique: dict[tuple[str, str], dict] = {}
    for row in rows:
        unique.setdefault((row["domain"], row["question"]), row)
    return list(unique.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = generate(args.seed) if args.version == "v1" else generate_v2(args.seed)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
