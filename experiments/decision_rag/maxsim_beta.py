#!/usr/bin/env python3
"""Default beta for RERANK with the trained multilingual MaxSim head, and the cost of int8.

Gleaph's RERANK mixes MaxSim into the fused score: beta * MaxSim + (1 - beta) * cc, both min-max
normalised over the CC top 50. `maxsim.py` found the untrained 384-d MaxSim best at beta 0 on
MLDR-en pages, and `maxsim_multi.py` trained one 64-d head on 16 languages. This trains that head
again (`maxsim_multi.py`'s "all" variant: same rows, seed and epochs) and sweeps beta on:

- MIRACL-ja and -fr, passage level, `maxsim_head.py`'s held-out 100 and tuning 200 (cached tokens);
- MLDR-en, page level: a page's MaxSim is the best over its first `--page-passages` passages of
  up to 512 tokens, as in `maxsim.py` (bekko encodes them here, nothing is cached).

Each is scored twice: passage token vectors in float, and quantised to int8 per vector the way
the canister stores them (symmetric, scale = max|x| / 127, dequantised as q * scale, no
renormalisation), the query side staying float. Needs numpy, torch and sentence-transformers.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fusion  # noqa: E402
import maxsim  # noqa: E402
import maxsim_head as mh  # noqa: E402
import maxsim_multi  # noqa: E402
import run as dr  # noqa: E402

BETAS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
MODES = ("float", "int8")


def int8(m: np.ndarray) -> np.ndarray:
    scale = np.abs(m).max(axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1.0
    return np.clip(np.rint(m / scale), -127, 127) * scale


def rank(ids: list[str], fused: np.ndarray, sims: np.ndarray, qrels: dict) -> dict[str, float]:
    ndcg = lambda order: dr.metrics([ids[k] for k in order], qrels)["ndcg10"]
    out = {"cc": ndcg(range(len(ids))), "maxsim": ndcg(np.argsort(-sims, kind="stable"))}
    f, s = mh._minmax(fused), mh._minmax(sims)
    for b in BETAS:
        out[f"beta={b}"] = ndcg(np.argsort(-(b * s + (1 - b) * f), kind="stable"))
    return out


def eval_miracl(s: mh.Dataset, project) -> dict:
    res = {}
    for split, qids in (("tuning", s.tune), ("held-out", s.test)):
        per = {m: [] for m in MODES}
        for qid in qids:
            q = project(s.vectors[("q", qid)])
            docs = [project(s.vectors[("p", i)]) for i in s.cands[qid]]
            ids = [s.ids[i] for i in s.cands[qid]]
            for m in MODES:
                sims = np.array([float((q @ (int8(d) if m == "int8" else d).T).max(axis=1).sum()) for d in docs])
                per[m].append(rank(ids, s.fused[qid], sims, s.qrels[qid]))
        res[split] = per
    return res


def eval_mldr(spec: str, project, tokens: maxsim.Tokens, args: argparse.Namespace) -> tuple[dict, dict]:
    data, emb, bm25 = (Path(x) for x in spec.split(","))
    corpus = dr.Corpus(data, emb, passage_chars=10**9)
    qrels = dr.load_qrels(data / "qrels" / "test.tsv")
    judged = sorted(q for q, rel in qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)
    random.Random(args.seed).shuffle(judged)
    splits = (("held-out", judged[: args.test]), ("tuning", judged[args.test :][: args.tune]))
    runner = dr.Strategies(corpus, dr.load_trec(bm25), None, argparse.Namespace(level="page", passages_per_page=1))
    lists = fusion.Lists(runner, fusion.load_trec_scores(bm25))
    stats = {"query_tokens": [], "passage_tokens": [], "passages_per_page": [], "macs": []}
    res = {}
    t0 = time.time()
    for split, qids in splits:
        per = {m: [] for m in MODES}
        for n, qid in enumerate(qids):
            b_raw, d_raw, stand_in = lists.get(qid)
            b, d = fusion.minmax(b_raw), fusion.minmax(d_raw)
            fused = {u: 0.7 * d.get(u, 0.0) + 0.3 * b.get(u, 0.0) for u in set(b) | set(d)}
            units = sorted(fused, key=lambda u: -fused[u])[: mh.CANDIDATES]
            (qraw,) = tokens.encode([corpus.queries[qid]])
            q = project(qraw)
            sims = {m: [] for m in MODES}
            macs = 0
            for u in units:
                page = corpus.pages[u]
                ps = range(page["start"], min(page["end"], page["start"] + args.page_passages))
                docs = [project(x) for x in tokens.encode([corpus.passage_text(i) for i in ps])]
                for m in MODES:
                    sims[m].append(max(float((q @ (int8(x) if m == "int8" else x).T).max(axis=1).sum()) for x in docs))
                macs += sum(len(q) * len(x) * q.shape[1] for x in docs)
                if split == "held-out":
                    stats["passage_tokens"] += [len(x) for x in docs]
                    stats["passages_per_page"].append(len(docs))
            tokens.cache.clear()
            if split == "held-out":
                stats["query_tokens"].append(len(q))
                stats["macs"].append(macs)
            ids = [corpus.ids[stand_in[u]].split("#")[0] for u in units]
            for m in MODES:
                per[m].append(rank(ids, np.array([fused[u] for u in units]), np.array(sims[m]), qrels[qid]))
            if (n + 1) % 25 == 0:
                print(f"mldr {split}: {n + 1}/{len(qids)} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
        res[split] = per
    return res, {k: float(np.mean(v)) for k, v in stats.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", action="append", required=True, help="MIRACL eval set: name=data,emb,bm25,alpha")
    parser.add_argument("--mldr", required=True, help="data,emb,bm25 of MLDR-en pages")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--page-passages", type=int, default=16)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--tune", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--dims", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("maxsim_beta.json"))
    args = parser.parse_args()

    t0 = time.time()
    sets = {spec.split("=", 1)[0]: mh.Dataset(spec.split("=", 1)[0], spec.split("=", 1)[1], args, None) for spec in args.set}
    rows = maxsim_multi.load_train(args.train_jsonl, args.cache / "train", None)
    project = maxsim_multi.train(rows, args.dims, args, args.train_seed)  # the "all" head: every language
    del rows
    results = {name: eval_miracl(s, project) for name, s in sets.items()}
    print(f"MIRACL done ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    tokens = maxsim.Tokens(args.model, args.device, args.max_seq, False)
    results["mldr-en"], stats = eval_mldr(args.mldr, project, tokens, args)

    mean = lambda xs: float(np.mean(xs))
    cols = ["cc", *(f"beta={b}" for b in BETAS)]
    print(f"nDCG@10, {args.dims}-d head trained on 16 languages (maxsim_multi 'all'); CC (0.7 dense / 0.3 BM25) top 50; "
          f"held-out {args.test} queries, beta picked on {args.tune} tuning queries\n")
    print("| dataset | vectors | " + " | ".join(c.replace("beta=", "β ") for c in cols) + " | picked β (tuning) | picked vs cc |")
    print("|---|---|" + "---:|" * len(cols) + "---|---|")
    summary = {}
    for name, res in results.items():
        for m in MODES:
            held, tuned = res["held-out"][m], res["tuning"][m]
            vals = {c: mean([r[c] for r in held]) for c in cols}
            best = max((f"beta={b}" for b in BETAS), key=lambda c: mean([r[c] for r in tuned]))
            d, lo, hi = dr.bootstrap([r[best] for r in held], [r["cc"] for r in held])
            print(f"| {name} | {m} | " + " | ".join(f"{vals[c]:.3f}" for c in cols) + f" | {best[5:]} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
            summary[f"{name}/{m}"] = {"held_out": vals, "picked": best, "delta": [d, lo, hi],
                                      "tuning": {c: mean([r[c] for r in tuned]) for c in cols}}
    print()
    for name, res in results.items():
        held = res["held-out"]
        for b in (0.3, 0.5):
            c = f"beta={b}"
            d, lo, hi = dr.bootstrap([r[c] for r in held["int8"]], [r[c] for r in held["float"]])
            print(f"- int8 vs float, {name}, β {b}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"\nMLDR-en pages (held-out): mean tokens per query {stats['query_tokens']:.1f}, per passage {stats['passage_tokens']:.1f}, "
          f"passages per page {stats['passages_per_page']:.1f}; multiply-adds per query {stats['macs'] / 1e6:.1f}M "
          f"({args.dims}-d); int8 store per passage {stats['passage_tokens'] * args.dims / 1024:.1f} KiB + scales")
    print(f"wall {time.time() - t0:.0f}s")
    args.out.write_text(json.dumps({"results": summary, "mldr_stats": stats}, indent=1))


if __name__ == "__main__":
    main()
