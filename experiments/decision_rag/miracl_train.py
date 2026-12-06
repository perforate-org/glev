#!/usr/bin/env python3
"""Write MIRACL training queries with their judged passages, for training a MaxSim head on many
languages without building each language's index.

MIRACL's train split judges ~10 passages per query (positives and hard negatives drawn by the
annotation pool), and the Cohere/miracl-{lang}-queries-22-12 datasets carry those passages' text,
so no corpus is needed. (Those sets now answer 401; the 2026-12-06 run read
crystina-z/miracl_bm25_negative, same columns, negatives drawn from BM25's top 100.) Writes one JSON line per query:
{"lang", "qid", "query", "passages": [text], "gold": [0|1]}, passages as `run.Corpus.passage_text`
formats them ("(title) text"). Keeps up to `--per-lang` queries per language with at least one
positive and one negative, in a seeded random order. Needs `datasets`; runs where Hugging Face is
reachable (the Mac).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LANGS = "ar,bn,en,es,fa,fi,fr,hi,id,ja,ko,ru,sw,te,th,zh"


def passage_text(p: dict) -> str:
    return f"({p['title']}) {p['text']}" if p.get("title") else p["text"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--langs", default=LANGS)
    parser.add_argument("--per-lang", type=int, default=500)
    parser.add_argument("--max-negatives", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from datasets import load_dataset

    with args.out.open("w", encoding="utf-8") as f:
        for lang in args.langs.split(","):
            rows = load_dataset(f"Cohere/miracl-{lang}-queries-22-12", split="train")
            order = list(range(len(rows)))
            random.Random(f"{args.seed}-{lang}").shuffle(order)
            kept = 0
            for n in order:
                row = rows[n]
                pos, neg = row["positive_passages"], row["negative_passages"][: args.max_negatives]
                if not pos or not neg:
                    continue
                f.write(json.dumps({
                    "lang": lang, "qid": f"{lang}-{row['query_id']}", "query": row["query"],
                    "passages": [passage_text(p) for p in pos + neg], "gold": [1] * len(pos) + [0] * len(neg),
                }, ensure_ascii=False) + "\n")
                kept += 1
                if kept == args.per_lang:
                    break
            print(f"{lang}: {kept} queries (of {len(rows)})", flush=True)


if __name__ == "__main__":
    main()
