#!/usr/bin/env python3
"""RERANK with the trained 64-d MaxSim head: which passage of a long page to score, and how far
the stored token vectors can be compressed.

The 16-language head (`maxsim_multi.py`'s "all") helps passages (MIRACL ja/fr) but hurts long
MLDR-en pages when a page's MaxSim is the best over all its passages (`maxsim_beta.py`). This:

1. scores an MLDR page by its passage(s) the dense stage matched best (top 1 or top 2 by the
   bekko passage-vector cosine) instead of all of them, and sweeps beta;
2. compresses the passage token vectors (the query stays float):
   - a cap of T vectors per passage: a longer passage is reduced by Ward hierarchical clustering
     to T mean vectors, renormalised (Clavie et al. 2024's token pooling);
   - storage: float, int8 per vector (scale = max|x| / 127), ColBERTv2-style residual (nearest of
     256 or 1024 k-means centroids trained on the training split's tokens, plus 2 bits per
     dimension from residual quartiles), or 1-bit signs.

Held-out queries only (the first `--test` judged ones, as in `maxsim_head.py`). CC (0.7 dense /
0.3 BM25) top 50; score = beta * MaxSim + (1 - beta) * cc, min-max over the 50. Needs numpy,
scipy, torch and sentence-transformers.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fusion  # noqa: E402
import maxsim  # noqa: E402
import maxsim_head as mh  # noqa: E402
import maxsim_multi  # noqa: E402
import run as dr  # noqa: E402

STEP1_BETAS = [0.0, 0.2, 0.3, 0.5, 0.6, 0.8]
STEP2_BETAS = [0.5, 0.6]
CAPS = [32, 64, 128, 0]  # 0 = uncapped


def normalise(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def cap(m: np.ndarray, t: int) -> np.ndarray:
    if t <= 0 or len(m) <= t:
        return m
    labels = fcluster(linkage(m, method="ward"), t, criterion="maxclust")
    return normalise(np.stack([m[labels == k].mean(axis=0) for k in np.unique(labels)]))


class Residual:
    """ColBERTv2's compression: nearest centroid id plus `bits` per dimension of the residual."""

    def __init__(self, sample: np.ndarray, k: int, bits: int = 2, iters: int = 10, seed: int = 1) -> None:
        rng = np.random.default_rng(seed)
        c = sample[rng.choice(len(sample), k, replace=False)].copy()
        for _ in range(iters):
            assign = np.concatenate([(sample[s : s + 65536] @ c.T).argmax(axis=1) for s in range(0, len(sample), 65536)])
            sums = np.zeros_like(c)
            np.add.at(sums, assign, sample)
            empty = np.bincount(assign, minlength=k) == 0
            sums[empty] = c[empty]
            c = normalise(sums)
        self.c = c
        r = (sample - c[assign]).ravel()
        n = 2**bits
        self.cutoffs = np.quantile(r, [i / n for i in range(1, n)])
        self.weights = np.quantile(r, [(i + 0.5) / n for i in range(n)])
        self.k, self.bits = k, bits

    def __call__(self, m: np.ndarray) -> np.ndarray:
        ids = (m @ self.c.T).argmax(axis=1)
        base = self.c[ids]
        return normalise(base + self.weights[np.digitize(m - base, self.cutoffs)])

    def bytes_per_vector(self, dims: int) -> float:
        return dims * self.bits / 8 + (1 if self.k <= 256 else 2)


def int8(m: np.ndarray) -> np.ndarray:
    scale = np.abs(m).max(axis=1, keepdims=True) / 127.0
    scale[scale == 0] = 1.0
    return np.clip(np.rint(m / scale), -127, 127) * scale


def sign(m: np.ndarray) -> np.ndarray:
    return np.where(m >= 0, 1.0, -1.0) / np.sqrt(m.shape[1])


def ndcgs(ids: list[str], fused: np.ndarray, sims: np.ndarray, qrels: dict, betas: list[float]) -> dict[str, float]:
    ndcg = lambda order: dr.metrics([ids[k] for k in order], qrels)["ndcg10"]
    out = {"cc": ndcg(range(len(ids)))}
    f, s = mh._minmax(fused), mh._minmax(sims)
    for b in betas:
        out[f"beta={b}"] = ndcg(np.argsort(-(b * s + (1 - b) * f), kind="stable"))
    return out


def head_weight(args: argparse.Namespace) -> np.ndarray:
    path = args.cache / f"head-all-{args.dims}.npy"
    if path.exists():
        return np.load(path)
    rows = maxsim_multi.load_train(args.train_jsonl, args.cache / "train", None)
    project = maxsim_multi.train(rows, args.dims, args, args.train_seed)
    (weight,) = [c.cell_contents for c in project.__closure__ if isinstance(c.cell_contents, np.ndarray)]
    np.save(path, weight)
    return weight


def mldr_queries(spec: str, project, args: argparse.Namespace) -> list[dict]:
    """Per held-out MLDR query: the CC top 50 pages and, for each page, its token vectors (after
    the head) for its passages in dense order (top 2), plus the first 16 for the all-passages rule."""
    data, emb, bm25 = (Path(x) for x in spec.split(","))
    corpus = dr.Corpus(data, emb, passage_chars=10**9)
    qrels = dr.load_qrels(data / "qrels" / "test.tsv")
    judged = sorted(q for q, rel in qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)
    random.Random(args.seed).shuffle(judged)
    runner = dr.Strategies(corpus, dr.load_trec(bm25), None, argparse.Namespace(level="page", passages_per_page=1))
    lists = fusion.Lists(runner, fusion.load_trec_scores(bm25))
    tokens = maxsim.Tokens(args.model, args.device, args.max_seq, False)
    out = []
    t0 = time.time()
    for n, qid in enumerate(judged[: args.test]):
        b_raw, d_raw, stand_in = lists.get(qid)
        b, d = fusion.minmax(b_raw), fusion.minmax(d_raw)
        fused = {u: 0.7 * d.get(u, 0.0) + 0.3 * b.get(u, 0.0) for u in set(b) | set(d)}
        units = sorted(fused, key=lambda u: -fused[u])[: mh.CANDIDATES]
        _, qv = runner._query(qid)
        (qraw,) = tokens.encode([corpus.queries[qid]])
        pages = []
        for u in units:
            page = corpus.pages[u]
            cos = np.asarray(corpus.passage_vectors[page["start"] : page["end"]], dtype=np.float32) @ qv
            order = [page["start"] + int(k) for k in np.argsort(-cos)[:2]]
            texts = [corpus.passage_text(i) for i in order]
            pages.append([project(x) for x in tokens.encode(texts)])
        tokens.cache.clear()
        out.append({"qid": qid, "q": project(qraw), "pages": pages, "fused": np.array([fused[u] for u in units]),
                    "ids": [corpus.ids[stand_in[u]].split("#")[0] for u in units], "qrels": qrels[qid]})
        if (n + 1) % 25 == 0:
            print(f"mldr: {n + 1}/{args.test} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", action="append", required=True, help="MIRACL eval set: name=data,emb,bm25,alpha")
    parser.add_argument("--mldr", required=True, help="data,emb,bm25 of MLDR-en pages")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--tune", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--dims", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-seed", type=int, default=1)
    parser.add_argument("--centroid-sample", type=int, default=262144)
    parser.add_argument("--out", type=Path, default=Path("maxsim_compress.json"))
    args = parser.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:.0f}s] {s}", file=sys.stderr, flush=True)

    weight = head_weight(args)
    project = lambda m: normalise(np.asarray(m, dtype=np.float32) @ weight)
    log("head ready")

    # ColBERTv2-style centroids from the training split's passage tokens (not the eval sets).
    offsets = np.load(args.cache / "train" / "offsets.npy")
    flat = np.memmap(args.cache / "train" / "tokens.f16", dtype=np.float16, mode="r", shape=(int(offsets[-1]), 384))
    rng = np.random.default_rng(1)
    pick = np.sort(rng.choice(len(flat), args.centroid_sample, replace=False))
    sample = project(flat[pick])
    residuals = {k: Residual(sample, k) for k in (256, 1024)}
    del sample
    log("centroids ready")
    storages = {"float": (lambda m: m, 2 * args.dims), "int8": (int8, args.dims + 2),
                **{f"2-bit, {k} centroids": (r, r.bytes_per_vector(args.dims)) for k, r in residuals.items()},
                "1-bit": (sign, args.dims / 8)}

    # Per query: (query vectors, [candidate token matrices], fused, ids, qrels); MLDR has two passage rules.
    evalsets: dict[str, list] = {}
    before: dict[str, float] = {}
    for spec in args.set:
        name, rest = spec.split("=", 1)
        s = mh.Dataset(name, rest, args, None)
        evalsets[name] = [(project(s.vectors[("q", q)]), [project(s.vectors[("p", i)]) for i in s.cands[q]],
                           s.fused[q], [s.ids[i] for i in s.cands[q]], s.qrels[q]) for q in s.test]
        before[name] = float(np.mean([len(m) for e in evalsets[name] for m in e[1]]))
    mldr = mldr_queries(args.mldr, project, args)
    log("MLDR encoded")
    for rule, k in (("mldr top-1 passage", 1), ("mldr top-2 passages", 2)):
        # A page's candidate matrix is its top-k passages' tokens; MaxSim per passage, max over them,
        # is kept by scoring each passage separately below.
        evalsets[rule] = [(e["q"], [p[:k] for p in e["pages"]], e["fused"], e["ids"], e["qrels"]) for e in mldr]
    before["mldr (top-1 passage)"] = float(np.mean([len(p[0]) for e in mldr for p in e["pages"]]))

    def score(q: np.ndarray, cand, store=lambda m: m, t: int = 0) -> float:
        if isinstance(cand, list):  # MLDR page: max over its passages
            return max(float((q @ store(cap(m, t)).T).max(axis=1).sum()) for m in cand)
        return float((q @ store(cap(cand, t)).T).max(axis=1).sum())

    lines = []
    # Step 1: which MLDR passages to score.
    lines += ["## Step 1: MLDR-en pages, which passage to score (float, uncapped)", "",
              "| rule | cc | " + " | ".join(f"β {b}" for b in STEP1_BETAS) + " | tokens scored / page | multiply-adds / query |",
              "|---|---:|" + "---:|" * len(STEP1_BETAS) + "---:|---:|"]
    step1 = {}
    for rule in ("mldr top-1 passage", "mldr top-2 passages"):
        per, toks, macs = [], [], []
        for q, cands, fused, ids, qrels in evalsets[rule]:
            sims = np.array([score(q, c) for c in cands])
            per.append(ndcgs(ids, fused, sims, qrels, STEP1_BETAS))
            toks += [sum(len(m) for m in c) for c in cands]
            macs.append(sum(len(q) * len(m) * args.dims for c in cands for m in c))
        vals = {k: float(np.mean([r[k] for r in per])) for k in per[0]}
        step1[rule] = vals
        lines.append(f"| {rule} | {vals['cc']:.3f} | " + " | ".join(f"{vals[f'beta={b}']:.3f}" for b in STEP1_BETAS)
                     + f" | {np.mean(toks):.0f} | {np.mean(macs) / 1e6:.1f}M |")
        for b in (0.3, 0.5):
            d, lo, hi = dr.bootstrap([r[f"beta={b}"] for r in per], [r["cc"] for r in per])
            lines.append(f"|  ↳ β {b} vs cc | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |" + " |" * (len(STEP1_BETAS) + 2))
    log("step 1 done")
    print("\n".join(lines), flush=True)

    # Step 2: compression grid.
    lines = ["", "## Step 2: token cap x storage, held-out nDCG@10 at β 0.5 / 0.6", "",
             "mean tokens per passage before capping: " + ", ".join(f"{k} {v:.1f}" for k, v in before.items()), "",
             "| set | cap | storage | β 0.5 | β 0.6 | vectors / passage | bytes / passage |", "|---|---|---|---:|---:|---:|---:|"]
    step2 = []
    for name in [*(spec.split("=", 1)[0] for spec in args.set), "mldr top-1 passage", "mldr top-2 passages"]:
        for t in CAPS:
            capped = [(q, [([cap(m, t) for m in c] if isinstance(c, list) else cap(c, t)) for c in cands], fused, ids, qrels)
                      for q, cands, fused, ids, qrels in evalsets[name]]
            nvec = float(np.mean([len(m) for e in capped for c in e[1] for m in (c if isinstance(c, list) else [c])]))
            for sname, (store, bpv) in storages.items():
                per = []
                for q, cands, fused, ids, qrels in capped:
                    sims = np.array([score(q, c, store) for c in cands])
                    per.append(ndcgs(ids, fused, sims, qrels, STEP2_BETAS))
                v5, v6 = (float(np.mean([r[f"beta={b}"] for r in per])) for b in STEP2_BETAS)
                cc = float(np.mean([r["cc"] for r in per]))
                lines.append(f"| {name} | {t or 'none'} | {sname} | {v5:.3f} | {v6:.3f} | {nvec:.1f} | {nvec * bpv:,.0f} |")
                step2.append({"set": name, "cap": t, "storage": sname, "beta0.5": v5, "beta0.6": v6, "cc": cc,
                              "vectors": nvec, "bytes": nvec * bpv})
            log(f"step 2: {name} cap {t} done")
    lines.append("")
    lines.append("cc: " + ", ".join(f"{name} {np.mean([r['cc'] for r in step2 if r['set'] == name]):.3f}" for name in dict.fromkeys(r["set"] for r in step2)))
    lines.append(f"\nwall {time.time() - t0:.0f}s")
    print("\n".join(lines), flush=True)
    args.out.write_text(json.dumps({"step1": step1, "step2": step2, "tokens_before_cap": before}, indent=1))


if __name__ == "__main__":
    main()
