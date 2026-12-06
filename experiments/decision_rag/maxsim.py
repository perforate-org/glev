#!/usr/bin/env python3
"""Late interaction over the fused top 50: does matching query tokens to passage tokens add
what one vector per passage cannot?

The set reranker (`student.py`) reads one bekko vector per candidate and stops at +0.01-0.03 over
the tuned fusion; the judge, which reads the text, gains +0.12 on MIRACL-ja. Late interaction
(ColBERT's MaxSim) keeps one vector per token: indexing stores the passage's token vectors, and a
query scores a candidate by summing, over its own tokens, the best cosine with any passage token.
Gleaph can afford that at query time for 50 candidates (query tokens x passage tokens x 384
multiply-adds each).

This measures it with bekko's last hidden states as they are, untrained (no ColBERT head):

- `cc`: the tuned fusion's top 50 in its own order (the baseline, `fusion.py`);
- `maxsim`: the same 50 reordered by MaxSim alone;
- `cc+maxsim`: beta * MaxSim + (1 - beta) * fused score, both min-max normalised over the 50,
  beta picked on the tuning queries.

At page level (MLDR) a page's MaxSim is the best of its passages' (up to `--page-passages`).
Prints held-out nDCG@10, bootstrap intervals, the mean token counts and the multiply-adds per
query. Needs numpy, torch and sentence-transformers; runs where the model is (the Mac).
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
BETAS = [round(0.1 * i, 1) for i in range(11)]


class Tokens:
    """bekko token vectors (L2-normalised per token), cached per text."""

    def __init__(self, model_path: str, device: str | None, max_seq: int, skip_special: bool) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_path, device=device)
        self.model.max_seq_length = max_seq
        self.skip_special = skip_special
        self.cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> list[np.ndarray]:
        todo = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if todo:
            out = self.model.encode(todo, output_value="token_embeddings", batch_size=16,
                                    show_progress_bar=False, convert_to_numpy=False)
            for text, tokens in zip(todo, out):
                m = tokens.float().cpu().numpy()
                if self.skip_special and len(m) > 2:
                    m = m[1:-1]
                m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
                self.cache[text] = m.astype(np.float16)
        return [self.cache[t] for t in texts]


def maxsim(query: np.ndarray, doc: np.ndarray) -> float:
    return float((query.astype(np.float32) @ doc.astype(np.float32).T).max(axis=1).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--bm25", type=Path, required=True)
    parser.add_argument("--model", required=True, help="bekko sentence-transformers dir")
    parser.add_argument("--level", choices=["passage", "page"], default="passage")
    parser.add_argument("--alpha", type=float, default=0.7, help="fusion weight of dense (ADR 0153)")
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--train", type=int, default=200, help="tuning queries for beta")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--page-passages", type=int, default=16)
    parser.add_argument("--skip-special", action="store_true", help="drop [CLS]/[SEP] token vectors")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=Path("maxsim.json"))
    args = parser.parse_args()

    corpus = dr.Corpus(args.data, args.emb, passage_chars=10**9)
    qrels = dr.load_qrels(args.data / "qrels" / "test.tsv")
    judged = sorted(q for q, rel in qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)
    random.Random(args.seed).shuffle(judged)
    test, train = judged[: args.test], judged[args.test :][: args.train]
    runner = dr.Strategies(corpus, dr.load_trec(args.bm25), None, argparse.Namespace(level=args.level, passages_per_page=1))
    lists = fusion.Lists(runner, fusion.load_trec_scores(args.bm25))
    tokens = Tokens(args.model, args.device, args.max_seq, args.skip_special)
    stats = {"query_tokens": [], "passage_tokens": [], "macs": []}

    def passages_of(unit: int, stand_in: int) -> list[int]:
        if not runner.page_level:
            return [stand_in]
        page = corpus.pages[unit]
        return list(range(page["start"], min(page["end"], page["start"] + args.page_passages)))

    def per_query(qid: str) -> tuple[list[str], np.ndarray, np.ndarray]:
        bm25, dense, stand_in = lists.get(qid)
        b, d = fusion.minmax(bm25), fusion.minmax(dense)
        fused = {u: args.alpha * d.get(u, 0.0) + (1 - args.alpha) * b.get(u, 0.0) for u in set(b) | set(d)}
        units = sorted(fused, key=lambda u: -fused[u])[:CANDIDATES]
        (q,) = tokens.encode([corpus.queries[qid]])
        sims = []
        macs = 0
        for u in units:
            ps = passages_of(u, stand_in[u])
            docs = tokens.encode([corpus.passage_text(i) for i in ps])
            sims.append(max(maxsim(q, m) for m in docs))
            macs += sum(len(q) * len(m) * q.shape[1] for m in docs)
            stats["passage_tokens"] += [len(m) for m in docs]
        stats["query_tokens"].append(len(q))
        stats["macs"].append(macs)
        ids = [corpus.ids[stand_in[u]] for u in units]
        if runner.page_level:
            ids = [i.split("#")[0] for i in ids]
        return ids, np.array([fused[u] for u in units]), np.array(sims)

    def norm(x: np.ndarray) -> np.ndarray:
        span = x.max() - x.min()
        return (x - x.min()) / span if span > 0 else np.zeros_like(x)

    def evaluate(qids: list[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {"cc": [], "maxsim": [], **{f"beta={b}": [] for b in BETAS}}
        for n, qid in enumerate(qids):
            ids, fused, sims = per_query(qid)
            ndcg = lambda order: dr.metrics([ids[k] for k in order], qrels[qid])["ndcg10"]
            out["cc"].append(ndcg(range(len(ids))))
            out["maxsim"].append(ndcg(np.argsort(-sims, kind="stable")))
            f, s = norm(fused), norm(sims)
            for beta in BETAS:
                out[f"beta={beta}"].append(ndcg(np.argsort(-(beta * s + (1 - beta) * f), kind="stable")))
            if (n + 1) % 25 == 0:
                print(f"{n + 1}/{len(qids)}", file=sys.stderr, flush=True)
        return out

    tuned = evaluate(train)
    held = evaluate(test)
    mean = lambda xs: sum(xs) / len(xs)
    best = max((f"beta={b}" for b in BETAS), key=lambda n: mean(tuned[n]))

    print(f"tuning queries: {len(train)}, held-out: {len(test)}, level {args.level}, alpha {args.alpha}, "
          f"skip_special {args.skip_special}\n")
    print("| top 50 ordered by | nDCG@10 tuning | nDCG@10 held-out |")
    print("|---|---:|---:|")
    for name in ["cc", "maxsim", *(f"beta={b}" for b in BETAS)]:
        mark = " (picked)" if name == best else ""
        print(f"| {name}{mark} | {mean(tuned[name]):.3f} | {mean(held[name]):.3f} |")
    print()
    for name in ("maxsim", best):
        d, lo, hi = dr.bootstrap(held[name], held["cc"])
        print(f"held-out {name} vs cc: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    qt, pt, macs = (float(np.mean(stats[k])) for k in ("query_tokens", "passage_tokens", "macs"))
    print(f"\nmean tokens: query {qt:.1f}, passage {pt:.1f}; multiply-adds per query {macs / 1e6:.1f}M; "
          f"int8 token store per passage {pt * 384 / 1024:.1f} KiB (384-d)")
    args.out.write_text(json.dumps({
        "train": len(train), "test": len(test), "picked": best, "level": args.level,
        "tuning": {k: mean(v) for k, v in tuned.items()}, "held_out": {k: mean(v) for k, v in held.items()},
        "query_tokens": qt, "passage_tokens": pt, "macs_per_query": macs,
    }, indent=1))


if __name__ == "__main__":
    main()
