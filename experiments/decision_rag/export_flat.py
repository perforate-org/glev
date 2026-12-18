#!/usr/bin/env python3
"""Write the candidates `judge-flat` reads, one question per line, for a judge outside run.py.

For the same sampled questions as run.py (same --queries, --offset and --seed), each line is
`{"question", "passages": [{"id", "title" | null, "text"}, ...], "grades": {id: grade}}`:
the fused (RRF) top `--flat-candidates`, best first, with each passage's whole text and its
document's title (null when it has none; the reader cuts and formats them as run.py does), and
the grade of every relevant passage (above 0). Oleaph's judge reads this file
(`oleaph-judge`'s `parity` example) to check it orders the passages as run.py's judge-flat does.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--bm25", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--flat-candidates", type=int, default=50)
    parser.add_argument("--level", choices=["passage", "page"], default="passage")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.level == "page":
        sys.exit("--level page: the judge reads several passages per page; not exported yet")

    corpus = run.Corpus(args.data, args.emb)
    qrels = run.load_qrels(args.data / "qrels" / "test.tsv")
    judged = sorted(q for q, rel in qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)
    random.Random(args.seed).shuffle(judged)
    sample = judged[args.offset : args.offset + args.queries]
    # Only what Strategies.rrf reads of its arguments.
    strategies = run.Strategies(corpus, run.load_trec(args.bm25), None, argparse.Namespace(
        level=args.level, keep_fraction=None, keep_clusters=1, cluster_shortlist=None, prefilter=50))

    with args.out.open("w", encoding="utf-8") as out:
        for qid in sample:
            passages = []
            for i in strategies.rrf(qid)[: args.flat_candidates]:
                doc = corpus.doc(i)
                passages.append({"id": corpus.ids[i], "title": doc.get("title") or None, "text": doc["text"]})
            grades = {d: g for d, g in qrels[qid].items() if g > 0}
            out.write(json.dumps({"question": corpus.queries[qid], "passages": passages, "grades": grades},
                                 ensure_ascii=False) + "\n")
    print(f"{len(sample)} questions -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
