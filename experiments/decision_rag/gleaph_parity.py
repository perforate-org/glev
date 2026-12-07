#!/usr/bin/env python3
"""Does Gleaph's SEARCH (hybrid) and SEARCH ... RERANK score MIRACL-ja the way the experiments did?

`make` writes a MIRACL-ja subset for the PocketIC harness (gleaph `adr0157_miracl_parity`): the
100 held-out questions of `maxsim_head.py` / `maxsim_beta.py` (same seed and split), every judged
passage of those questions, each question's dense and BM25 top `--per-list` over the full corpus
(so every question has hard negatives), and seeded random passages up to `--docs`. A passage's
body is `title: text`, the text its dense vector in `passages.npy` was embedded from.

`score` reads the harness's hits and scores, on exactly that subset:

- Python CC: dense top 50 by the cached bekko vectors (exact, over the subset), BM25 top 50 from the
  concorde run restricted to the subset (its scores are rank-derived, 101 - rank), each min-max
  normalised over its window, 0.7 / 0.3, top 50;
- Python RERANK: beta 0.5 over that top 50, MaxSim with the late-v1 head and 2-bit codec
  (`late-v1/`, Ward cap 128) on the body's bekko token vectors;
- Python RERANK over Gleaph's own hybrid top 50 and fused scores, to tell the first stage from
  the reranking when the two disagree;
- Gleaph: hybrid, hybrid + RERANK, vector alone, as the harness returned them.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fusion  # noqa: E402
import run as dr  # noqa: E402

LATE = Path(__file__).resolve().parent / "late-v1"
WINDOW = 50


def held_out(qrels: dict, corpus: dr.Corpus, test: int, seed: int) -> list[str]:
    judged = sorted(q for q, rel in qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)
    random.Random(seed).shuffle(judged)
    return judged[:test]


def body(corpus: dr.Corpus, i: int) -> str:
    doc = corpus.doc(i)
    return f"{doc['title']}: {doc['text']}" if doc.get("title") else doc["text"]


def make(args: argparse.Namespace) -> None:
    corpus = dr.Corpus(args.data, args.emb, passage_chars=10**9)
    qrels = dr.load_qrels(args.data / "qrels" / "test.tsv")
    qids = held_out(qrels, corpus, args.test, args.seed)
    runner = dr.Strategies(corpus, dr.load_trec(args.bm25), None, argparse.Namespace(level="passage", passages_per_page=1))
    chosen: set[int] = set()
    for q in qids:
        chosen.update(corpus.index[d] for d in qrels[q] if d in corpus.index)
        chosen.update(runner.dense(q)[: args.per_list])
        chosen.update(runner.bm25(q)[: args.per_list])
    core = len(chosen)
    rng = random.Random(args.seed)
    while len(chosen) < args.docs:
        chosen.add(rng.randrange(len(corpus.ids)))
    docs = sorted(chosen)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "set.jsonl").open("w", encoding="utf-8") as f:
        for q in qids:
            f.write(json.dumps({"query": q, "text": corpus.queries[q]}, ensure_ascii=False) + "\n")
        for i in docs:
            f.write(json.dumps({"doc": corpus.ids[i], "body": body(corpus, i)}, ensure_ascii=False) + "\n")
    print(f"{len(qids)} queries, {len(docs)} passages ({core} judged or in a top {args.per_list}, "
          f"{len(docs) - core} random) -> {args.out / 'set.jsonl'}")


class Late:
    """late-v1: projection, Ward cap and the 2-bit residual reconstruction, as export_late.py."""

    def __init__(self, model: str) -> None:
        import export_late as el
        import maxsim

        quant = json.loads((LATE / "quant.json").read_text())
        self.w = np.fromfile(LATE / "head.f32", dtype="<f4").reshape(quant["hidden"], quant["dims"])
        self.c = np.fromfile(LATE / "centroids.f32", dtype="<f4").reshape(quant["centroids"], quant["dims"])
        self.cutoffs, self.weights, self.cap = np.array(quant["cutoffs"]), np.array(quant["weights"]), quant["cap"]
        self.tokens = maxsim.Tokens(model, None, 512, False)
        self.ward = el.ward_cap

    def project(self, m: np.ndarray) -> np.ndarray:
        p = np.asarray(m, dtype=np.float32) @ self.w
        return p / np.linalg.norm(p, axis=1, keepdims=True)

    def doc(self, text: str) -> np.ndarray:
        (raw,) = self.tokens.encode([text])
        capped = self.ward(self.project(raw), self.cap)
        base = self.c[(capped @ self.c.T).argmax(axis=1)]
        recon = base + self.weights[np.digitize(capped - base, self.cutoffs)]
        return recon / np.linalg.norm(recon, axis=1, keepdims=True)

    def query(self, text: str) -> np.ndarray:
        (raw,) = self.tokens.encode([text])
        return self.project(raw)


def mix(cands: list[str], fused: list[float], sims: list[float], beta: float) -> list[str]:
    f = np.array(fused, dtype=np.float64)
    s = np.array(sims, dtype=np.float64)
    norm = lambda x: (x - x.min()) / ((x.max() - x.min()) or 1.0)
    score = beta * norm(s) + (1 - beta) * norm(f)
    return [cands[k] for k in np.argsort(-score, kind="stable")]


def score(args: argparse.Namespace) -> None:
    corpus = dr.Corpus(args.data, args.emb, passage_chars=10**9)
    qrels = dr.load_qrels(args.data / "qrels" / "test.tsv")
    rows = [json.loads(line) for line in (args.out / "set.jsonl").open(encoding="utf-8")]
    queries = {r["query"]: r["text"] for r in rows if "query" in r}
    docs = [r["doc"] for r in rows if "doc" in r]
    texts = {r["doc"]: r["body"] for r in rows if "doc" in r}
    rows_idx = np.array([corpus.index[d] for d in docs])
    vecs = np.asarray(corpus.passage_vectors[rows_idx], dtype=np.float32)
    in_set = set(docs)
    bm25 = fusion.load_trec_scores(args.bm25)
    hits: dict[str, dict[str, list]] = {}
    timing: dict[str, list[float]] = {}
    for line in (args.out / "gleaph.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        hits.setdefault(r["query"], {})[r["mode"]] = r["hits"]
        timing.setdefault(r["mode"], []).append(r["seconds"])

    late = Late(args.model)
    doc_cache: dict[str, np.ndarray] = {}

    def maxsim(q: np.ndarray, d: str) -> float:
        if d not in doc_cache:
            doc_cache[d] = late.doc(texts[d])
        return float((q @ doc_cache[d].T).max(axis=1).sum())

    ndcg = lambda ranked, q: dr.metrics(ranked[:10], qrels[q])["ndcg10"]
    per: dict[str, list[float]] = {}
    overlap: dict[str, list[float]] = {}
    add = lambda k, v: per.setdefault(k, []).append(v)
    for n, (q, text) in enumerate(queries.items()):
        qv = corpus.query_vectors[corpus.query_row[q]]
        cos = vecs @ qv
        top = np.argsort(-cos)[:WINDOW]
        dense = {docs[k]: float(cos[k]) for k in top}
        bm = {}
        for d, s in bm25.get(q, []):
            if d in in_set:
                bm[d] = s
                if len(bm) == WINDOW:
                    break
        b, dn = fusion.minmax(bm), fusion.minmax(dense)
        fused = {u: 0.7 * dn.get(u, 0.0) + 0.3 * b.get(u, 0.0) for u in set(b) | set(dn)}
        cc = sorted(fused, key=lambda u: -fused[u])[:WINDOW]
        qt = late.query(text)
        add("python cc", ndcg(cc, q))
        add("python dense", ndcg(sorted(dense, key=lambda u: -dense[u]), q))
        add("python rerank", ndcg(mix(cc, [fused[u] for u in cc], [maxsim(qt, d) for d in cc], 0.5), q))
        g = hits.get(q, {})
        for mode, key in (("hybrid", "gleaph cc"), ("rerank", "gleaph rerank"), ("vector", "gleaph dense")):
            if mode in g:
                add(key, ndcg([h[0] for h in g[mode]], q))
        if "hybrid" in g:
            gc = [h[0] for h in g["hybrid"]]
            add("python rerank over gleaph cc", ndcg(mix(gc, [h[1] for h in g["hybrid"]], [maxsim(qt, d) for d in gc], 0.5), q))
            overlap.setdefault("cc top 50", []).append(len(set(gc) & set(cc)) / WINDOW)
            overlap.setdefault("cc top 10", []).append(len(set(gc[:10]) & set(cc[:10])) / 10)
        if "vector" in g:
            gv = [h[0] for h in g["vector"]]
            overlap.setdefault("dense top 50", []).append(len(set(gv) & set(dense)) / WINDOW)
        if "rerank" in g and "hybrid" in g:
            gr = [h[0] for h in g["rerank"]]
            pr = mix(gc, [h[1] for h in g["hybrid"]], [maxsim(qt, d) for d in gc], 0.5)
            overlap.setdefault("rerank top 10 (same candidates)", []).append(len(set(gr[:10]) & set(pr[:10])) / 10)
        if (n + 1) % 25 == 0:
            print(f"scored {n + 1}/{len(queries)}", file=sys.stderr, flush=True)

    base = per["python cc"]
    print(f"nDCG@10 on the MIRACL-ja subset ({len(docs)} passages, {len(queries)} held-out questions)\n")
    print("| run | nDCG@10 | vs Python CC [95% CI] |\n|---|---:|---|")
    for k, v in per.items():
        if len(v) != len(base):
            print(f"| {k} | {np.mean(v):.3f} (n={len(v)}) | |")
            continue
        d, lo, hi = dr.bootstrap(v, base)
        print(f"| {k} | {np.mean(v):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    for a, b in (("gleaph rerank", "python rerank"), ("gleaph rerank", "python rerank over gleaph cc"),
                 ("python rerank over gleaph cc", "python rerank"), ("gleaph cc", "python cc")):
        if len(per.get(a, [])) == len(per.get(b, [])) == len(base):
            d, lo, hi = dr.bootstrap(per[a], per[b])
            print(f"\n- {a} vs {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]", end="")
    print()
    print("\n| overlap, Gleaph vs Python | mean |\n|---|---:|")
    for k, v in overlap.items():
        print(f"| {k} | {np.mean(v):.2f} |")
    print("\n| Gleaph gql_query wall time (PocketIC) | mean s | median s |\n|---|---:|---:|")
    for k, v in timing.items():
        print(f"| {k} | {np.mean(v):.3f} | {np.median(v):.3f} |")
    (args.out / "parity.json").write_text(json.dumps({"ndcg": {k: float(np.mean(v)) for k, v in per.items()}, "per_query": per,
                                                      "overlap": {k: float(np.mean(v)) for k, v in overlap.items()},
                                                      "seconds": {k: float(np.mean(v)) for k, v in timing.items()}}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["make", "score"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--bm25", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="target/bekko/model")
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--per-list", type=int, default=20)
    parser.add_argument("--docs", type=int, default=5000)
    args = parser.parse_args()
    (make if args.step == "make" else score)(args)


if __name__ == "__main__":
    main()
