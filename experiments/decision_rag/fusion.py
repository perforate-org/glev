#!/usr/bin/env python3
"""Tune how BM25 and dense are fused, per dataset, before crediting any reranker.

Equal-weight RRF lost to dense alone on MIRACL-ja and -fr (`results-2026-12-05.md`), as the
fusion literature predicts when one side is much stronger (Bruch et al., TOIS 2023; "Fusion Tax",
arXiv 2610.30612). This script sweeps two fusions on the judged queries that `run.py` did not
evaluate, picks the best setting there, and scores it on the same 100 held-out queries:

- weighted RRF: dense contributes 1/(k+rank), BM25 contributes w/(k+rank), w in 0..1;
- convex combination (CC): alpha * dense + (1 - alpha) * BM25, each min-max normalised over its
  own top 100 for the query (a candidate missing from one list scores 0 there).

Both are cheap at query time (sorting ~200 numbers), so the result is the fair baseline a
student reranker or a judge must beat. Needs numpy only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as dr  # noqa: E402

DEPTH = 100
RRF_WEIGHTS = [round(0.1 * i, 1) for i in range(11)]
CC_ALPHAS = [round(0.5 + 0.05 * i, 2) for i in range(11)]


def load_trec_scores(path: Path) -> dict[str, list[tuple[str, float]]]:
    runs: dict[str, list[tuple[int, str, float]]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            q, _, d, rank, score, _ = line.split()
            runs.setdefault(q, []).append((int(rank), d, float(score)))
    return {q: [(d, s) for _, d, s in sorted(rows)] for q, rows in runs.items()}


def minmax(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    span = hi - lo or 1.0
    return {k: (v - lo) / span for k, v in scores.items()}


class Lists:
    """BM25 and dense top-100 for one query, as {unit: score}, where a unit is a passage or a page."""

    def __init__(self, runner: dr.Strategies, bm25_scores: dict[str, list[tuple[str, float]]]) -> None:
        self.r = runner
        self.c = runner.c
        self.bm25_scores = bm25_scores

    def unit(self, i: int) -> int:
        return int(self.c.page_of[i]) if self.r.page_level else i

    def get(self, qid: str) -> tuple[dict[int, float], dict[int, float], dict[int, int]]:
        """BM25 scores, dense scores and a stand-in passage per unit (for the ids to evaluate)."""
        _, q = self.r._query(qid)
        stand_in: dict[int, int] = {}
        bm25: dict[int, float] = {}
        passages = self.r.bm25(qid)[:DEPTH]
        raw = [s for d, s in self.bm25_scores.get(qid, []) if (self.c.page_index if self.r.page_level else self.c.index).get(d) is not None]
        for i, s in zip(passages, raw):
            u = self.unit(i)
            stand_in.setdefault(u, i)
            bm25.setdefault(u, s)
        dense: dict[int, float] = {}
        ids = self.r.dense(qid)[:DEPTH]
        cos = np.asarray(self.c.passage_vectors[np.array(ids)], dtype=np.float32) @ q if ids else []
        for i, s in zip(ids, cos):
            u = self.unit(i)
            stand_in.setdefault(u, i)
            dense.setdefault(u, float(s))
        return bm25, dense, stand_in


def weighted_rrf(bm25: dict[int, float], dense: dict[int, float], w: float, k: int = dr.RRF_K) -> list[int]:
    scores: dict[int, float] = {}
    for weight, ranking in ((1.0, sorted(dense, key=lambda u: -dense[u])), (w, sorted(bm25, key=lambda u: -bm25[u]))):
        for rank, u in enumerate(ranking):
            scores[u] = scores.get(u, 0.0) + weight / (k + rank + 1)
    return sorted(scores, key=lambda u: -scores[u])


def convex(bm25: dict[int, float], dense: dict[int, float], alpha: float) -> list[int]:
    b, d = minmax(bm25), minmax(dense)
    units = set(b) | set(d)
    scores = {u: alpha * d.get(u, 0.0) + (1 - alpha) * b.get(u, 0.0) for u in units}
    return sorted(scores, key=lambda u: -scores[u])


def methods() -> dict[str, callable]:
    out = {f"rrf w_bm25={w}": (lambda b, d, w=w: weighted_rrf(b, d, w)) for w in RRF_WEIGHTS}
    out.update({f"cc alpha={a}": (lambda b, d, a=a: convex(b, d, a)) for a in CC_ALPHAS})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--bm25", type=Path, required=True)
    parser.add_argument("--level", choices=["passage", "page"], default="passage")
    parser.add_argument("--test", type=int, default=100, help="held-out queries: the ones run.py evaluated")
    parser.add_argument("--train", type=int, default=0, help="cap on tuning queries (0 = all the rest)")
    parser.add_argument("--seed", type=int, default=20261205, help="run.py's query order")
    parser.add_argument("--out", type=Path, default=Path("fusion.json"))
    args = parser.parse_args()

    corpus = dr.Corpus(args.data, args.emb)
    qrels = dr.load_qrels(args.data / "qrels" / "test.tsv")
    judged = sorted(q for q, rel in qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)
    random.Random(args.seed).shuffle(judged)
    test, train = judged[: args.test], judged[args.test :]
    if args.train:
        train = train[: args.train]
    runner = dr.Strategies(corpus, dr.load_trec(args.bm25), None, argparse.Namespace(level=args.level, passages_per_page=1))
    lists = Lists(runner, load_trec_scores(args.bm25))
    fusions = methods()

    def score(qids: list[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {name: [] for name in ["dense", "bm25", *fusions]}
        for n, qid in enumerate(qids):
            bm25, dense, stand_in = lists.get(qid)
            ranked = {
                "dense": sorted(dense, key=lambda u: -dense[u]),
                "bm25": sorted(bm25, key=lambda u: -bm25[u]),
                **{name: f(bm25, dense) for name, f in fusions.items()},
            }
            for name, units in ranked.items():
                ids = [corpus.ids[stand_in[u]] for u in units]
                if runner.page_level:
                    ids = list(dict.fromkeys(d.split("#")[0] for d in ids))
                out[name].append(dr.metrics(ids, qrels[qid])["ndcg10"])
            if (n + 1) % 50 == 0:
                print(f"{n + 1}/{len(qids)}", file=sys.stderr)
        return out

    tuned = score(train)
    held = score(test)
    mean = lambda xs: sum(xs) / len(xs)
    best_rrf = max((n for n in fusions if n.startswith("rrf")), key=lambda n: mean(tuned[n]))
    best_cc = max((n for n in fusions if n.startswith("cc")), key=lambda n: mean(tuned[n]))

    print(f"tuning queries: {len(train)}, held-out queries: {len(test)} (seed {args.seed})\n")
    print("| fusion | nDCG@10 tuning | nDCG@10 held-out |")
    print("|---|---:|---:|")
    for name in ["bm25", "dense", *fusions]:
        mark = " (picked)" if name in (best_rrf, best_cc) else ""
        print(f"| {name}{mark} | {mean(tuned[name]):.3f} | {mean(held[name]):.3f} |")
    print()
    for name in (best_rrf, best_cc):
        for versus in ("dense", "rrf w_bm25=1.0"):
            d, lo, hi = dr.bootstrap(held[name], held[versus])
            print(f"held-out {name} vs {versus}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    args.out.write_text(json.dumps({
        "train": len(train), "test": len(test), "picked": [best_rrf, best_cc],
        "tuning": {k: mean(v) for k, v in tuned.items()}, "held_out": {k: mean(v) for k, v in held.items()},
    }, indent=1))


if __name__ == "__main__":
    main()
