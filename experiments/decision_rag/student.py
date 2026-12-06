#!/usr/bin/env python3
"""A small reranker that reads the hybrid top 50 together from vectors only: could Gleaph run it?

The joint judge (`run.py`'s judge-flat) reads ~50 candidate texts in one context, far beyond a
Gleaph query's instruction budget. This model keeps the "read them together" part but works on
what Gleaph already has at query time: the bekko vector of the query and of each candidate
passage (computed at indexing), plus the BM25 / dense / RRF ranks. A two-layer set transformer
over the 50 candidates scores each one, so the candidates are compared with each other, as the
judge does, at a cost of tens of millions of instructions instead of tens of billions.

Train it on the judged queries that `run.py` did not evaluate and score it on the same held-out
queries (same seed and order), so its numbers sit next to the judge's. Labels:

- `--labels qrels` (default): MIRACL's human judgements, free.
- `--labels judge --cache judge-cache.jsonl`: the judge's P(yes) per candidate (distillation),
  where the cache holds judge-flat requests for the training queries.

Needs numpy and torch. Prints a table and the instruction estimate per query.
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

CANDIDATES = 50
SCALARS = 6
TEXT_SCALARS = 5


def features(runner: dr.Strategies, qid: str, pool: tuple[str, float] = ("rrf", 0.0), lists=None,
             text: bool = False) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Candidate passage indices, their vectors and scalar features for one query.

    `pool` picks the top 50: ("rrf", _) is equal-weight RRF, ("cc", alpha) the tuned convex
    combination from `fusion.py`. With `text`, add features Gleaph also has at query time:
    BM25's own score (min-max over the query's top 100, not only its rank), the dense score
    normalised the same way, the fused score, how many candidates share the candidate's page,
    and whether it is its page's first candidate.
    """
    _, q = runner._query(qid)
    bm25 = runner.bm25(qid)
    dense = runner.dense(qid)
    if pool[0] == "cc" or text:
        b_raw, d_raw, stand_in = lists.get(qid)
        b_norm, d_norm = fusion.minmax(b_raw), fusion.minmax(d_raw)
    if pool[0] == "cc":
        fused = [stand_in[u] for u in fusion.convex(b_raw, d_raw, pool[1])][:CANDIDATES]
    else:
        fused = runner.rrf(qid)[:CANDIDATES]
    bm25_rank = {i: r for r, i in enumerate(bm25)}
    dense_rank = {i: r for r, i in enumerate(dense)}
    vectors = np.asarray(runner.c.passage_vectors[np.array(fused)], dtype=np.float32)
    cos = vectors @ q
    scalars = np.zeros((len(fused), SCALARS), dtype=np.float32)
    for k, i in enumerate(fused):
        scalars[k] = [
            cos[k],
            1.0 / (60 + k + 1),
            60.0 / (60 + bm25_rank[i] + 1) if i in bm25_rank else 0.0,
            60.0 / (60 + dense_rank[i] + 1) if i in dense_rank else 0.0,
            float(i in bm25_rank),
            float(i in dense_rank),
        ]
    if not text:
        return fused, vectors, scalars
    units = [lists.unit(i) for i in fused]
    pages = [int(runner.c.page_of[i]) for i in fused]
    seen: set[int] = set()
    extra = np.zeros((len(fused), TEXT_SCALARS), dtype=np.float32)
    alpha = pool[1] if pool[0] == "cc" else 0.7
    for k, (u, p) in enumerate(zip(units, pages)):
        b, d = b_norm.get(u, 0.0), d_norm.get(u, 0.0)
        extra[k] = [b, d, alpha * d + (1 - alpha) * b, pages.count(p) / len(fused), float(p not in seen)]
        seen.add(p)
    return fused, vectors, np.concatenate([scalars, extra], axis=1)


def build(args: argparse.Namespace):
    import torch

    corpus = dr.Corpus(args.data, args.emb)
    qrels = dr.load_qrels(args.data / "qrels" / "test.tsv")
    judged = sorted(q for q, rel in qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)
    random.Random(args.seed).shuffle(judged)
    test, train = judged[: args.test], judged[args.test :]
    run_args = argparse.Namespace(level="page" if args.level == "page" else "passage", passages_per_page=1)
    runner = dr.Strategies(corpus, dr.load_trec(args.bm25), None, run_args)
    lists = fusion.Lists(runner, fusion.load_trec_scores(args.bm25))
    pool = ("cc", args.alpha) if args.pool == "cc" else ("rrf", 0.0)

    judge_cache = {}
    if args.labels == "judge":
        judge_cache = dr.Judge("http://unused", args.model, args.cache, 1.0)
        judge_cache.offline = True

    def rows(qids: list[str]):
        out = []
        for qid in qids:
            fused, vectors, scalars = features(runner, qid, pool, lists, args.text_features)
            query_vector = runner.c.query_vectors[runner.c.query_row[qid]]
            ids = [corpus.ids[i] for i in fused]
            if args.level == "page":
                gold = [float(qrels[qid].get(d.split("#")[0], 0) > 0) for d in ids]
            else:
                gold = [float(qrels[qid].get(d, 0) > 0) for d in ids]
            target = gold
            if args.labels == "judge":
                query = corpus.queries[qid]
                try:
                    target = []
                    for group in dr.chunks(fused, args.per_request_passages):
                        target += judge_cache.score(query, "Passages", [corpus.passage_text(i) for i in group], dr.PASSAGE_Q)
                except KeyError:
                    continue
            out.append({
                "qid": qid, "ids": ids,
                "x": torch.tensor(np.concatenate([vectors * query_vector, vectors, scalars], axis=1)),
                "target": torch.tensor(target, dtype=torch.float32),
            })
        return out

    return rows(train), rows(test), qrels, runner, corpus


def make_model(dim: int, layers: int, heads: int):
    import torch
    from torch import nn

    class SetReranker(nn.Module):
        def __init__(self, inputs: int):
            super().__init__()
            self.inp = nn.Linear(inputs, dim)
            layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.1, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers)
            self.out = nn.Linear(dim, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out(self.encoder(self.inp(x))).squeeze(-1)

    return SetReranker


def instructions(inputs: int, dim: int, layers: int, n: int = CANDIDATES) -> int:
    """Multiply-adds per query, times 1.4 instructions per MAC (glev-infer's INT8 kernels)."""
    macs = n * inputs * dim + n * dim
    per_layer = 4 * n * dim * dim + 2 * n * n * dim + 2 * n * dim * 2 * dim
    return int(1.4 * (macs + layers * per_layer))


def fit(train: list[dict], args: argparse.Namespace, seed: int):
    """Trains one set reranker on `train` (listwise cross-entropy), keeping the best dev loss."""
    import torch

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = train[:]
    rng.shuffle(rows)
    dev, fit_rows = rows[: max(1, len(rows) // 10)], rows[max(1, len(rows) // 10) :]
    model = make_model(args.dim, args.layers, args.heads)(train[0]["x"].shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    def loss_of(batch):
        total = 0.0
        for r in batch:
            logits = model(r["x"].unsqueeze(0))[0]
            target = r["target"] / r["target"].sum()
            total = total - (target * torch.log_softmax(logits, 0)).sum()
        return total / len(batch)

    best, best_state = float("inf"), None
    for _ in range(args.epochs):
        model.train()
        rng.shuffle(fit_rows)
        for start in range(0, len(fit_rows), 16):
            optimizer.zero_grad()
            loss = loss_of(fit_rows[start : start + 16])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            dev_loss = float(loss_of(dev))
        if dev_loss < best:
            best, best_state = dev_loss, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def score(model, rows: list[dict], qrels: dict, level: str) -> tuple[list[dict], list[dict]]:
    """Metrics of the model's order and of the pool's own order, per test query."""
    import torch

    model.eval()
    ours, base = [], []
    with torch.no_grad():
        for r in rows:
            scores = model(r["x"].unsqueeze(0))[0].numpy()
            order = [r["ids"][i] for i in np.argsort(-scores)]
            pool = r["ids"]
            if level == "page":
                order = list(dict.fromkeys(d.split("#")[0] for d in order))
                pool = list(dict.fromkeys(d.split("#")[0] for d in pool))
            ours.append(dr.metrics(order, qrels[r["qid"]]))
            base.append(dr.metrics(pool, qrels[r["qid"]]))
    return ours, base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--bm25", type=Path, required=True)
    parser.add_argument("--level", choices=["passage", "page"], default="passage")
    parser.add_argument("--test", type=int, default=100, help="held-out queries: the ones run.py evaluated")
    parser.add_argument("--seed", type=int, default=20261205, help="run.py's query order")
    parser.add_argument("--labels", choices=["qrels", "judge"], default="qrels")
    parser.add_argument("--cache", type=Path, default=Path("judge-cache.jsonl"))
    parser.add_argument("--model", default="clef")
    parser.add_argument("--per-request-passages", type=int, default=25)
    parser.add_argument("--pool", choices=["rrf", "cc"], default="rrf", help="which fusion's top 50 to rerank")
    parser.add_argument("--alpha", type=float, default=0.7, help="dense weight of the convex combination (fusion.py)")
    parser.add_argument("--text-features", action="store_true", help="add BM25/dense scores and same-page features")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--train-seeds", default="1,2,3")
    parser.add_argument("--out", type=Path, default=Path("student.jsonl"))
    args = parser.parse_args()

    train, test, qrels, _, _ = build(args)
    train = [r for r in train if r["target"].sum() > 0]
    print(f"train queries with a positive candidate: {len(train)}, test queries: {len(test)}", file=sys.stderr)
    if len(train) < 10:
        raise SystemExit("too few training queries with a relevant candidate in the top 50")
    inputs = test[0]["x"].shape[1]

    results = []
    for seed in (int(s) for s in args.train_seeds.split(",")):
        model = fit(train, args, seed)
        ours, base = score(model, test, qrels, args.level)
        results.append((seed, ours, base))

    _, _, base = results[0]
    mean = lambda rows, k: sum(r[k] for r in rows) / len(rows)
    print(f"labels: {args.labels}, train queries: {len(train)}, test queries: {len(test)}\n")
    print("| ranking | Hit@1 | R@10 | nDCG@10 |")
    print("|---|---:|---:|---:|")
    print(f"| {args.pool} (top 50) | {mean(base, 'hit1'):.3f} | {mean(base, 'r10'):.3f} | {mean(base, 'ndcg10'):.3f} |")
    for seed, ours, _ in results:
        print(f"| student seed {seed} | {mean(ours, 'hit1'):.3f} | {mean(ours, 'r10'):.3f} | {mean(ours, 'ndcg10'):.3f} |")
    pooled = [m for _, ours, _ in results for m in ours]
    print(f"| student mean | {mean(pooled, 'hit1'):.3f} | {mean(pooled, 'r10'):.3f} | {mean(pooled, 'ndcg10'):.3f} |")
    d, lo, hi = dr.bootstrap([r["ndcg10"] for r in results[0][1]], [r["ndcg10"] for r in base])
    print(f"\nnDCG@10 vs {args.pool} pool (seed {results[0][0]}): {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"instructions per query (set model only, n={CANDIDATES}): ~{instructions(inputs, args.dim, args.layers) / 1e6:.0f}M")
    with args.out.open("w") as f:
        for seed, ours, _ in results:
            for r, m in zip(test, ours):
                f.write(json.dumps({"seed": seed, "query": r["qid"], **m}) + "\n")


if __name__ == "__main__":
    main()
