#!/usr/bin/env python3
"""Run DecisionRAG-style navigation and its baselines on a page-complete dataset, and score them.

Strategies (`--strategies`, comma-separated):

- `bm25`: concorde-eval's run (`--bm25` TREC file, Gleaph's analyzer and BM25).
- `dense`: exhaustive cosine over the passage vectors.
- `rrf`: reciprocal-rank fusion of the two (k = 60, equal weights, as Gleaph's hybrid SEARCH).
- `dense-tree`: the tree walked with vectors only, no judge: clusters by centroid, pages by page
  vector, passages by passage vector. The shape Gleaph could run inside one query call.
- `judge-flat`: the judge reads the RRF top 50 in one context and scores each (`noul`), then
  reorders the top 20 with one `choice`. Isolates "read the candidates together" from the tree.
- `judge-tree`: the judge walks clusters -> pages -> passages, scoring up to `--per-request`
  candidates per context, keeping a fixed budget per level, then the same final `choice`.
- `judge-tree+rrf`: `judge-tree` with the RRF top 20 added to the passage level.

Each level's candidates are first cut to the best 50 by vector similarity, so a query costs a
handful of judge requests (the paper scored every child of the kept nodes, with many parallel
requests on a hosted model).

The judge is a decision model behind llama.cpp's `POST /v1/systemone`. Clef reads all the
questions of a request in one prompt and decides them jointly, which is the property the method
relies on; other models answer each question alone. Every request is cached by its body in
`--cache`, so reruns and shared levels cost nothing.

Writes per-query rows (`--out`.jsonl) and prints a Markdown table with Hit@1, R@10, nDCG@10,
judge requests and input tokens per query, and paired bootstrap 95% intervals against `--versus`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

RRF_K = 60
FINAL_TOP = 20
PASSAGE_CHARS = 160

CLUSTER_Q = "Is the answer to the user's question likely in a page on the topics of candidate [{n}]?"
CLUSTER_HEADINGS = {
    "titles": "Candidates (each is a group of pages, listed by title)",
    "lead": "Candidates (each is a group of pages, one per line: title, then how the page opens)",
}
PAGE_Q = "Is page [{n}] likely to contain the answer to the user's question?"
PASSAGE_Q = "Does passage [{n}] contain information that answers the user's question?"
FINAL_Q = "Which passage best answers the user's question?"


class Judge:
    """A cached client for a /v1/systemone endpoint."""

    def __init__(self, endpoint: str, model: str, cache: Path, timeout: float) -> None:
        self.endpoint = endpoint
        self.model = model
        self.timeout = timeout
        self.cache_path = cache
        self.cache: dict[str, dict] = {}
        if cache.exists():
            for line in cache.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row["response"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.out = cache.open("a", encoding="utf-8")
        self.requests = 0
        self.tokens = 0
        self.seconds = 0.0
        self.offline = False

    def ask(self, state: str, questions: dict) -> dict:
        body = {"model": self.model, "state": state, "questions": questions}
        key = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        response = self.cache.get(key)
        if response is None and self.offline:
            raise KeyError(key)
        if response is None:
            started = time.monotonic()
            request = urllib.request.Request(
                self.endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
            )
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as r:
                        response = json.load(r)
                    break
                except (urllib.error.URLError, TimeoutError) as error:
                    if attempt == 2:
                        raise
                    print(f"judge retry: {error}", file=sys.stderr)
                    time.sleep(2**attempt)
            response["seconds"] = time.monotonic() - started
            self.cache[key] = response
            self.out.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")
            self.out.flush()
        self.requests += 1
        self.tokens += response.get("usage", {}).get("input_tokens") or 0
        self.seconds += response.get("seconds", 0.0)
        return response["answers"]

    def score(self, query: str, heading: str, texts: list[str], template: str) -> list[float]:
        """P(yes) for each candidate, all candidates in one context."""
        lines = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts))
        state = f"User question: {query}\n\n{heading}:\n{lines}"
        questions = {f"c{i + 1}": {"type": "noul", "instructions": template.format(n=i + 1)} for i in range(len(texts))}
        answers = self.ask(state, questions)
        return [float(answers[f"c{i + 1}"]["noul"]) for i in range(len(texts))]

    def choose(self, query: str, texts: list[str]) -> list[float]:
        lines = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts))
        state = f"User question: {query}\n\nPassages:\n{lines}"
        criteria = {str(i + 1): None for i in range(len(texts))}
        answers = self.ask(state, {"best": {"type": "choice", "instructions": FINAL_Q, "criteria": criteria}})
        probabilities = answers["best"]["probabilities"]
        return [float(probabilities[str(i + 1)]) for i in range(len(texts))]


def chunks(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


class Corpus:
    def __init__(self, data: Path, emb: Path, passage_chars: int = PASSAGE_CHARS, clusters: str = "clusters") -> None:
        self.passage_chars = passage_chars
        # 1.4M passages: keep ids and byte offsets, read a passage's text only when the judge needs it.
        self.corpus = (data / "corpus.jsonl").open("rb")
        self.ids: list[str] = []
        offsets = []
        offset = 0
        for line in self.corpus:
            offsets.append(offset)
            offset += len(line)
            start = line.index(b'"_id": "') + 8
            self.ids.append(line[start : line.index(b'"', start)].decode())
        self.offsets = np.array(offsets, dtype=np.int64)
        self.index = {d: i for i, d in enumerate(self.ids)}
        self.pages = [json.loads(line) for line in (emb / "pages.jsonl").open(encoding="utf-8")]
        self.page_of = np.zeros(len(self.ids), dtype=np.int64)
        for p, page in enumerate(self.pages):
            self.page_of[page["start"] : page["end"]] = p
        self.page_index = {page["page"]: p for p, page in enumerate(self.pages)}
        self.clusters = [json.loads(line) for line in (emb / f"{clusters}.jsonl").open(encoding="utf-8")]
        self.passage_vectors = np.load(emb / "passages.npy", mmap_mode="r")  # float16, read in blocks
        self.page_vectors = np.load(emb / "pages.npy").astype(np.float32)
        self.centroids = np.load(emb / f"{clusters}.npy").astype(np.float32)
        queries = [json.loads(line) for line in (emb / "queries.jsonl").open(encoding="utf-8")]
        self.query_vectors = np.load(emb / "queries.npy").astype(np.float32)
        self.query_row = {q["_id"]: i for i, q in enumerate(queries)}
        self.queries = {q["_id"]: q["text"] for q in queries}

    def doc(self, i: int) -> dict:
        self.corpus.seek(int(self.offsets[i]))
        return json.loads(self.corpus.readline())

    def passage_text(self, i: int) -> str:
        doc = self.doc(i)
        text = doc["text"][: self.passage_chars]
        return f"({doc['title']}) {text}" if doc.get("title") else text


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as f:
        next(f)
        for line in f:
            q, d, g = line.rstrip("\n").split("\t")
            qrels.setdefault(q, {})[d] = int(g)
    return qrels


def load_trec(path: Path) -> dict[str, list[str]]:
    runs: dict[str, list[tuple[int, str]]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            q, _, d, rank, _, _ = line.split()
            runs.setdefault(q, []).append((int(rank), d))
    return {q: [d for _, d in sorted(rows)] for q, rows in runs.items()}


def rrf(*rankings: list[int], k: int = RRF_K) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: -scores[i])


def top(scores: np.ndarray, k: int) -> list[int]:
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part])].tolist()


class Strategies:
    def __init__(self, corpus: Corpus, bm25: dict[str, list[str]], judge: Judge | None, args: argparse.Namespace) -> None:
        self.c = corpus
        self.bm25_run = bm25
        self.judge = judge
        self.args = args
        self._dense: dict[str, list[int]] = {}
        self.page_level = args.level == "page"
        # The width of the first level: a share of all clusters (the paper keeps ~15%) or a count.
        total = len(corpus.clusters)
        self.keep_clusters = (
            max(1, math.ceil(args.keep_fraction * total)) if args.keep_fraction is not None else args.keep_clusters
        )
        self.cluster_shortlist = min(total, max(args.cluster_shortlist or args.prefilter, self.keep_clusters))
        self.gold_pages: set[int] = set()
        self.trace: dict[str, bool] = {}

    def bm25(self, qid: str) -> list[int]:
        if self.page_level:
            # Documents were ranked whole; stand each page in by its passage closest to the query.
            _, q = self._query(qid)
            out = []
            for d in self.bm25_run.get(qid, []):
                p = self.c.page_index.get(d)
                if p is None:
                    continue
                start, end = self.c.pages[p]["start"], self.c.pages[p]["end"]
                sims = np.asarray(self.c.passage_vectors[start:end], dtype=np.float32) @ q
                out.append(start + int(np.argmax(sims)))
            return out
        return [self.c.index[d] for d in self.bm25_run.get(qid, []) if d in self.c.index]

    def dense(self, qid: str) -> list[int]:
        q = self.c.query_vectors[self.c.query_row[qid]]
        if qid not in self._dense:
            v = self.c.passage_vectors
            scores = np.concatenate([np.asarray(v[s : s + 100000], dtype=np.float32) @ q for s in range(0, len(v), 100000)])
            if self.page_level:
                seen: set[int] = set()
                ranked = []
                for i in top(scores, 2000):
                    p = int(self.c.page_of[i])
                    if p not in seen:
                        seen.add(p)
                        ranked.append(i)
                self._dense[qid] = ranked[:100]
            else:
                self._dense[qid] = top(scores, 100)
        return self._dense[qid]

    def rrf(self, qid: str) -> list[int]:
        if self.page_level:
            # Fuse pages, not passages: a page's BM25 and dense stand-ins may be different passages.
            stand_in: dict[int, int] = {}
            rankings = []
            for ranking in (self.bm25(qid), self.dense(qid)):
                pages = []
                for i in ranking:
                    p = int(self.c.page_of[i])
                    stand_in.setdefault(p, i)
                    pages.append(p)
                rankings.append(pages)
            return [stand_in[p] for p in rrf(*rankings)][:100]
        return rrf(self.bm25(qid), self.dense(qid))[:100]

    def _query(self, qid: str) -> tuple[str, np.ndarray]:
        self._current_q = self.c.query_vectors[self.c.query_row[qid]]
        return self.c.queries[qid], self._current_q

    def _text(self, i: int) -> str:
        """What the judge reads for candidate passage i.

        With `--level page --passages-per-page N`, a candidate stands for its whole page, so the
        judge reads the page's N passages closest to the query (in page order), like the snippets
        a search returns for a long document.
        """
        n = self.args.passages_per_page
        if not self.page_level or n <= 1:
            return self.c.passage_text(i)
        page = self.c.pages[int(self.c.page_of[i])]
        start, end = page["start"], page["end"]
        sims = np.asarray(self.c.passage_vectors[start:end], dtype=np.float32) @ self._current_q
        best = sorted(np.argsort(-sims)[:n].tolist())
        docs = [self.c.doc(start + j) for j in best]
        title = docs[0].get("title", "")
        body = " … ".join(d["text"][: self.c.passage_chars] for d in docs)
        return f"({title}) {body}" if title else body

    def _cluster_pages(self, clusters: list[int]) -> list[int]:
        return [p for c in clusters for p in self.c.clusters[c]["pages"]]

    def dense_tree(self, qid: str) -> list[int]:
        _, q = self._query(qid)
        clusters = top(self.c.centroids @ q, self.keep_clusters)
        pages = self._cluster_pages(clusters)
        self.trace = {"in_clusters": bool(self.gold_pages & set(pages))}
        pages = [pages[i] for i in top(self.c.page_vectors[pages] @ q, self.args.keep_pages)]
        self.trace["in_pages"] = bool(self.gold_pages & set(pages))
        passages = [i for p in pages for i in range(self.c.pages[p]["start"], self.c.pages[p]["end"])]
        sims = np.asarray(self.c.passage_vectors[np.array(passages)], dtype=np.float32) @ q
        return [passages[i] for i in np.argsort(-sims)]

    def _final(self, query: str, ranked: list[int]) -> list[int]:
        head = ranked[:FINAL_TOP]
        if len(head) < 2:
            return ranked
        probabilities = self.judge.choose(query, [self._text(i) for i in head])
        order = sorted(range(len(head)), key=lambda i: -probabilities[i])
        return [head[i] for i in order] + ranked[FINAL_TOP:]

    def _judge_passages(self, query: str, passages: list[int]) -> dict[int, float]:
        scores: dict[int, float] = {}
        for group in chunks(passages, self.args.per_request_passages):
            for i, p in zip(group, self.judge.score(query, "Passages", [self._text(i) for i in group], PASSAGE_Q)):
                scores[i] = p
        return scores

    def judge_flat(self, qid: str) -> list[int]:
        query, _ = self._query(qid)
        head = self.rrf(qid)[: self.args.flat_candidates]
        scores = self._judge_passages(query, head)
        return self._final(query, sorted(head, key=lambda i: -scores[i]))

    def _walk(self, qid: str, extra: list[int]) -> list[int]:
        query, q = self._query(qid)
        # Level 1: clusters.
        shortlist = top(self.c.centroids @ q, self.cluster_shortlist)
        self.trace = {"in_cluster_shortlist": bool(self.gold_pages & set(self._cluster_pages(shortlist)))}
        probs = []
        for group in chunks(shortlist, self.args.per_request):
            probs += self.judge.score(query, CLUSTER_HEADINGS[self.c.clusters[0].get("describe", "titles")],
                                      [self.c.clusters[c]["text"] for c in group], CLUSTER_Q)
        clusters = [shortlist[i] for i in sorted(range(len(shortlist)), key=lambda i: -probs[i])[: self.keep_clusters]]
        # Level 2: pages of the kept clusters.
        pages = self._cluster_pages(clusters)
        self.trace["in_clusters"] = bool(self.gold_pages & set(pages))
        pages = [pages[i] for i in top(self.c.page_vectors[pages] @ q, self.args.prefilter)]
        self.trace["in_page_shortlist"] = bool(self.gold_pages & set(pages))
        probs = []
        for group in chunks(pages, self.args.per_request):
            probs += self.judge.score(query, "Pages", [self.c.pages[p]["text"] for p in group], PAGE_Q)
        page_p = {p: pr for p, pr in zip(pages, probs)}
        kept = sorted(pages, key=lambda p: -page_p[p])[: self.args.keep_pages]
        self.trace["in_pages"] = bool(self.gold_pages & set(kept))
        # Level 3: passages of the kept pages, more of them for the best pages.
        passages: list[int] = []
        for rank, p in enumerate(kept):
            cap = self.args.passages_top if rank < 3 else self.args.passages_rest
            start, end = self.c.pages[p]["start"], self.c.pages[p]["end"]
            passages += list(range(start, min(end, start + cap)))
        seen = set(passages)
        passages += [i for i in extra if i not in seen]
        scores = self._judge_passages(query, passages)
        final = {i: s * page_p.get(int(self.c.page_of[i]), self.args.unjudged_page) for i, s in scores.items()}
        return self._final(query, sorted(final, key=lambda i: -final[i]))

    def judge_tree(self, qid: str) -> list[int]:
        return self._walk(qid, [])

    def judge_tree_rrf(self, qid: str) -> list[int]:
        return self._walk(qid, self.rrf(qid)[:FINAL_TOP])


STRATEGIES = {
    "bm25": Strategies.bm25,
    "dense": Strategies.dense,
    "rrf": Strategies.rrf,
    "dense-tree": Strategies.dense_tree,
    "judge-flat": Strategies.judge_flat,
    "judge-tree": Strategies.judge_tree,
    "judge-tree+rrf": Strategies.judge_tree_rrf,
}


def metrics(ranked: list[str], relevant: dict[str, int]) -> dict[str, float]:
    positives = {d for d, g in relevant.items() if g > 0}
    top10 = ranked[:10]
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(top10))
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:10]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return {
        "hit1": float(bool(ranked) and ranked[0] in positives),
        "r10": len(positives & set(top10)) / len(positives),
        "ndcg10": dcg / idcg if idcg else 0.0,
        "page_hit1": 0.0,
    }


def bootstrap(a: list[float], b: list[float], seed: int = 7, rounds: int = 10000) -> tuple[float, float, float]:
    diffs = np.array(a) - np.array(b)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(diffs), size=(rounds, len(diffs)))
    means = diffs[samples].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--bm25", type=Path, required=True)
    parser.add_argument("--strategies", default="bm25,dense,rrf,dense-tree")
    parser.add_argument("--queries", type=int, default=200, help="sampled queries with a positive judgement")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/systemone")
    parser.add_argument("--model", default="clef")
    parser.add_argument("--cache", type=Path, default=Path("judge-cache.jsonl"))
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--prefilter", type=int, default=50)
    parser.add_argument("--per-request", type=int, default=50)
    parser.add_argument("--per-request-passages", type=int, default=25)
    parser.add_argument("--keep-clusters", type=int, default=8)
    parser.add_argument("--keep-fraction", type=float, default=None,
                        help="keep this share of all clusters instead of --keep-clusters (0.15 = 15%%, the paper's width)")
    parser.add_argument("--cluster-shortlist", type=int, default=None,
                        help="clusters the judge reads (dense top); default --prefilter, raised to the kept count")
    parser.add_argument("--clusters-name", default="clusters", help="hierarchy.py --name to read")
    parser.add_argument("--keep-pages", type=int, default=10)
    parser.add_argument("--passages-top", type=int, default=12)
    parser.add_argument("--passages-rest", type=int, default=4)
    parser.add_argument("--flat-candidates", type=int, default=50)
    parser.add_argument("--unjudged-page", type=float, default=0.5)
    parser.add_argument("--versus", default="rrf")
    parser.add_argument("--passage-chars", type=int, default=PASSAGE_CHARS, help="passage text the judge reads")
    parser.add_argument("--passages-per-page", type=int, default=1,
                        help="with --level page: passages of a page the judge reads (closest to the query)")
    parser.add_argument("--level", choices=["passage", "page"], default="passage",
                        help="what the qrels judge: passages (MIRACL) or whole pages (MLDR)")
    parser.add_argument("--out", type=Path, default=Path("rows.jsonl"))
    args = parser.parse_args()

    corpus = Corpus(args.data, args.emb, args.passage_chars, args.clusters_name)
    qrels = load_qrels(args.data / "qrels" / "test.tsv")
    judged = sorted(q for q, rel in qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)
    random.Random(args.seed).shuffle(judged)
    sample = judged[args.offset : args.offset + args.queries]
    names = args.strategies.split(",")
    judge = Judge(args.endpoint, args.model, args.cache, args.timeout) if any(n.startswith("judge") for n in names) else None
    runner = Strategies(corpus, load_trec(args.bm25), judge, args)

    results: dict[str, list[dict]] = {n: [] for n in names}
    with args.out.open("w", encoding="utf-8") as out:
        for n, qid in enumerate(sample):
            runner.gold_pages = {
                corpus.page_index[d.split("#")[0]] for d, g in qrels[qid].items() if g > 0 and d.split("#")[0] in corpus.page_index
            }
            for name in names:
                before = (judge.requests, judge.tokens, judge.seconds) if judge else (0, 0, 0.0)
                runner.trace = {}
                ranked = [corpus.ids[i] for i in STRATEGIES[name](runner, qid)]
                positives_pages = {d.split("#")[0] for d, g in qrels[qid].items() if g > 0}
                if runner.page_level:
                    pages_ranked = list(dict.fromkeys(d.split("#")[0] for d in ranked))
                    m = metrics(pages_ranked, qrels[qid])
                    ranked = pages_ranked
                else:
                    m = metrics(ranked, qrels[qid])
                m["page_hit1"] = float(bool(ranked) and ranked[0].split("#")[0] in positives_pages)
                m.update({f"trace_{k}": float(v) for k, v in runner.trace.items()})
                if judge:
                    m["requests"] = judge.requests - before[0]
                    m["tokens"] = judge.tokens - before[1]
                    m["seconds"] = judge.seconds - before[2]
                results[name].append(m)
                out.write(json.dumps({"query": qid, "strategy": name, **m, "top10": ranked[:10]}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{n + 1}/{len(sample)}", file=sys.stderr)

    print(f"queries: {len(sample)} (offset {args.offset}, seed {args.seed})\n")
    print("| strategy | Hit@1 | page Hit@1 | R@10 | nDCG@10 | judge requests/q | input tokens/q | judge s/q |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in names:
        rows = results[name]
        mean = lambda k: sum(r.get(k, 0) for r in rows) / len(rows)
        print(f"| {name} | {mean('hit1'):.3f} | {mean('page_hit1'):.3f} | {mean('r10'):.3f} | {mean('ndcg10'):.3f} "
              f"| {mean('requests'):.1f} | {mean('tokens'):.0f} | {mean('seconds'):.1f} |")
    traced = [n for n in names if any(k.startswith("trace_") for k in results[n][0])]
    if traced:
        print("\nWhere the tree keeps a relevant page (share of queries):\n")
        keys = ["in_cluster_shortlist", "in_clusters", "in_page_shortlist", "in_pages"]
        print("| strategy | " + " | ".join(keys) + " |")
        print("|---|" + "---:|" * len(keys))
        for name in traced:
            rows = results[name]
            cells = [f"{sum(r[f'trace_{k}'] for r in rows) / len(rows):.3f}" if f"trace_{k}" in rows[0] else "" for k in keys]
            print(f"| {name} | " + " | ".join(cells) + " |")
    if args.versus in results:
        print(f"\nPaired bootstrap vs {args.versus} (mean diff [95% CI]):\n")
        print("| strategy | Hit@1 | nDCG@10 |")
        print("|---|---|---|")
        for name in names:
            if name == args.versus:
                continue
            cells = []
            for k in ("hit1", "ndcg10"):
                d, lo, hi = bootstrap([r[k] for r in results[name]], [r[k] for r in results[args.versus]])
                cells.append(f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"| {name} | {' | '.join(cells)} |")


if __name__ == "__main__":
    main()
