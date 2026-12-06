#!/usr/bin/env python3
"""Late interaction with a trained projection and fewer vectors per passage: how much of
`maxsim.py`'s gain survives a storage budget Gleaph can keep?

Untrained MaxSim over bekko's 384-d token vectors lifted the fused top 50 on MIRACL-ja by +0.063
nDCG@10, but stores ~124 tokens x 384 bytes = ~46 KiB per passage. Here bekko stays frozen and:

- a linear head (384 -> `--dims`, ColBERT's projection) is trained on the training queries of every
  `--set` together, with a listwise loss over each query's fused top 50 (MIRACL's judgements);
- a passage keeps all its token vectors, or `--keep` k-means centroids of them (ColBERTv2-style
  pooling: k vectors per passage, chosen without learning).

Queries are split as in `maxsim.py`: the first `--test` judged queries (seed order) are held out,
the next `--tune` pick beta (MaxSim mixed with the fused score), the rest train the head. Token
vectors are cached under `--cache` so reruns skip bekko. Passage level only. Needs numpy, torch
and sentence-transformers.

Each dataset is `name=data,emb,bm25,alpha`.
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
import maxsim  # noqa: E402
import run as dr  # noqa: E402

CANDIDATES = 50


class Dataset:
    """One dataset's splits, fused top 50 per query and cached raw token vectors."""

    def __init__(self, name: str, spec: str, args: argparse.Namespace, tokens: maxsim.Tokens | None) -> None:
        data, emb, bm25, alpha = spec.split(",")
        self.name, self.alpha = name, float(alpha)
        corpus = dr.Corpus(Path(data), Path(emb), passage_chars=10**9)
        self.qrels = dr.load_qrels(Path(data) / "qrels" / "test.tsv")
        judged = sorted(q for q, rel in self.qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)
        random.Random(args.seed).shuffle(judged)
        self.test = judged[: args.test]
        self.tune = judged[args.test : args.test + args.tune]
        self.train = judged[args.test + args.tune :]
        runner = dr.Strategies(corpus, dr.load_trec(Path(bm25)), None, argparse.Namespace(level="passage", passages_per_page=1))
        lists = fusion.Lists(runner, fusion.load_trec_scores(Path(bm25)))
        self.cands: dict[str, list[int]] = {}
        self.fused: dict[str, np.ndarray] = {}
        for qid in judged:
            b_raw, d_raw, stand_in = lists.get(qid)
            b, d = fusion.minmax(b_raw), fusion.minmax(d_raw)
            scores = {u: self.alpha * d.get(u, 0.0) + (1 - self.alpha) * b.get(u, 0.0) for u in set(b) | set(d)}
            units = sorted(scores, key=lambda u: -scores[u])[:CANDIDATES]
            self.cands[qid] = [stand_in[u] for u in units]
            self.fused[qid] = np.array([scores[u] for u in units], dtype=np.float32)
        self.ids = corpus.ids
        self.vectors = self._cache(args.cache / name, corpus, judged, tokens)

    def _cache(self, path: Path, corpus: dr.Corpus, qids: list[str], tokens: maxsim.Tokens | None) -> dict:
        """{("q", qid) | ("p", passage): float16 [tokens, 384]}, kept as one array plus offsets."""
        keys = [("q", q) for q in qids] + sorted({("p", i) for q in qids for i in self.cands[q]})
        index = path / "index.json"
        if index.exists():
            stored = [tuple(k) for k in json.loads(index.read_text())]
            if set(keys) <= set(stored):
                return self._load(path, stored)
        if tokens is None:
            raise SystemExit(f"{path}: cache missing; pass --model to encode")
        texts = [corpus.queries[k[1]] if k[0] == "q" else corpus.passage_text(k[1]) for k in keys]
        path.mkdir(parents=True, exist_ok=True)
        lengths = []
        # Stream to disk: the token vectors of ~40k passages do not fit next to bekko in 16 GB.
        with (path / "tokens.f16").open("wb") as f:
            for start in range(0, len(texts), 512):
                for m in tokens.encode(texts[start : start + 512]):
                    f.write(np.ascontiguousarray(m, dtype=np.float16).tobytes())
                    lengths.append(len(m))
                tokens.cache.clear()
                print(f"{self.name}: encoded {min(start + 512, len(texts))}/{len(texts)}", file=sys.stderr, flush=True)
        offsets = np.cumsum([0] + lengths)
        np.save(path / "offsets.npy", offsets)
        index.write_text(json.dumps(keys))
        return self._load(path, keys)

    @staticmethod
    def _load(path: Path, keys: list[tuple]) -> dict:
        offsets = np.load(path / "offsets.npy")
        flat = np.memmap(path / "tokens.f16", dtype=np.float16, mode="r", shape=(int(offsets[-1]), 384))
        return {k: flat[offsets[n] : offsets[n + 1]] for n, k in enumerate(keys)}

    def gold(self, qid: str) -> np.ndarray:
        return np.array([float(self.qrels[qid].get(self.ids[i], 0) > 0) for i in self.cands[qid]], dtype=np.float32)


def train_head(sets: list[Dataset], dims: int, args: argparse.Namespace, seed: int):
    import torch

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = [(s, q) for s in sets for q in s.train if s.gold(q).sum() > 0]
    head = torch.nn.Linear(384, dims, bias=False)
    torch.nn.init.orthogonal_(head.weight)
    log_scale = torch.nn.Parameter(torch.tensor(2.0))
    opt = torch.optim.Adam([*head.parameters(), log_scale], lr=args.lr)

    def project(m: np.ndarray) -> torch.Tensor:
        x = head(torch.from_numpy(np.asarray(m, dtype=np.float32)))
        return torch.nn.functional.normalize(x, dim=-1)

    for epoch in range(args.epochs):
        rng.shuffle(rows)
        total = 0.0
        for s, qid in rows:
            q = project(s.vectors[("q", qid)])
            scores = torch.stack([(q @ project(s.vectors[("p", i)]).T).max(dim=1).values.sum() for i in s.cands[qid]])
            target = torch.from_numpy(s.gold(qid))
            logp = torch.log_softmax(scores * log_scale.exp() / len(q), dim=0)
            loss = -(logp * target).sum() / target.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"dims {dims} seed {seed} epoch {epoch + 1}: loss {total / len(rows):.4f} ({len(rows)} queries)",
              file=sys.stderr, flush=True)
    weight = head.weight.detach().numpy().T.copy()
    return lambda m: _normalise(np.asarray(m, dtype=np.float32) @ weight)


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def pool(m: np.ndarray, keep: int, iterations: int = 10) -> np.ndarray:
    """`keep` spherical k-means centroids of a passage's token vectors (all of them if fewer)."""
    if keep <= 0 or len(m) <= keep:
        return m
    centroids = m[np.linspace(0, len(m) - 1, keep).astype(int)].copy()
    for _ in range(iterations):
        assign = (m @ centroids.T).argmax(axis=1)
        for c in range(keep):
            members = m[assign == c]
            if len(members):
                centroids[c] = members.sum(axis=0)
        centroids = _normalise(centroids)
    return centroids


def evaluate(s: Dataset, project, keep: int) -> tuple[dict[str, list[float]], dict[str, list[float]], float]:
    def run(qids: list[str]) -> tuple[dict[str, list[float]], list[int]]:
        out: dict[str, list[float]] = {"cc": [], "maxsim": [], **{f"beta={b}": [] for b in maxsim.BETAS}}
        kept = []
        for qid in qids:
            q = project(s.vectors[("q", qid)])
            sims = []
            for i in s.cands[qid]:
                d = pool(project(s.vectors[("p", i)]), keep)
                kept.append(len(d))
                sims.append(float((q @ d.T).max(axis=1).sum()))
            sims = np.array(sims)
            ids = [s.ids[i] for i in s.cands[qid]]
            ndcg = lambda order: dr.metrics([ids[k] for k in order], s.qrels[qid])["ndcg10"]
            out["cc"].append(ndcg(range(len(ids))))
            out["maxsim"].append(ndcg(np.argsort(-sims, kind="stable")))
            f, m = _minmax(s.fused[qid]), _minmax(sims)
            for beta in maxsim.BETAS:
                out[f"beta={beta}"].append(ndcg(np.argsort(-(beta * m + (1 - beta) * f), kind="stable")))
        return out, kept

    tuned, _ = run(s.tune)
    held, kept = run(s.test)
    return tuned, held, float(np.mean(kept))


def _minmax(x: np.ndarray) -> np.ndarray:
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", action="append", required=True, help="name=data,emb,bm25,alpha")
    parser.add_argument("--train", required=True, help="comma-separated dataset names to train the head on")
    parser.add_argument("--model", help="bekko sentence-transformers dir (not needed with a full cache)")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--tune", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--dims", default="0,32,64,128", help="0 = untrained 384-d (maxsim.py)")
    parser.add_argument("--keep", default="0,32,16,8", help="vectors kept per passage; 0 = all tokens")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("maxsim_head.json"))
    args = parser.parse_args()

    tokens = maxsim.Tokens(args.model, args.device, args.max_seq, False) if args.model else None
    sets = {}
    for spec in args.set:
        name, rest = spec.split("=", 1)
        sets[name] = Dataset(name, rest, args, tokens)
        s = sets[name]
        print(f"{name}: train {len(s.train)}, tune {len(s.tune)}, test {len(s.test)}", file=sys.stderr, flush=True)
    del tokens

    train_sets = [sets[n] for n in args.train.split(",")]
    mean = lambda xs: sum(xs) / len(xs)
    results = []
    print(f"head trained on {args.train}; held-out nDCG@10, beta picked on tuning queries\n")
    print("| dataset | dims | vectors / passage | cc | MaxSim | cc + MaxSim (beta) | vs cc | int8 bytes / passage | multiply-adds / query |")
    print("|---|---:|---:|---:|---:|---|---|---:|---:|")
    for dims in (int(d) for d in args.dims.split(",")):
        project = _normalise if dims == 0 else train_head(train_sets, dims, args, args.train_seed)
        width = 384 if dims == 0 else dims
        for keep in (int(k) for k in args.keep.split(",")):
            for s in sets.values():
                tuned, held, kept = evaluate(s, project, keep)
                best = max((f"beta={b}" for b in maxsim.BETAS), key=lambda n: mean(tuned[n]))
                d, lo, hi = dr.bootstrap(held[best], held["cc"])
                q_tokens = mean([len(s.vectors[("q", q)]) for q in s.test])
                macs = q_tokens * kept * width * CANDIDATES
                print(f"| {s.name} | {width} | {kept:.1f} | {mean(held['cc']):.3f} | {mean(held['maxsim']):.3f} | "
                      f"{mean(held[best]):.3f} ({best[5:]}) | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                      f"{kept * width:.0f} | {macs / 1e6:.1f}M |", flush=True)
                results.append({"dataset": s.name, "dims": width, "keep": keep, "vectors": kept,
                                "cc": mean(held["cc"]), "maxsim": mean(held["maxsim"]), "picked": best,
                                "mixed": mean(held[best]), "delta": [d, lo, hi]})
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
