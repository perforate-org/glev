#!/usr/bin/env python3
"""A light GraphRAG without an LLM, measured on STaRK: text search for seeds, then the graph.

Gleaph stores a typed graph already, so unlike GraphRAG nothing here extracts entities or writes
summaries with an LLM. Every node's text (`get_doc_info(add_rel=False)`, so the relations stay out
of the text) is searched by BM25 and bekko-a8m, the two lists are fused by a convex combination
(alpha * dense + (1 - alpha) * BM25, each min-max normalised over its top 100, as Gleaph's default
fusion), and then:

- `cc+ppr`: the cc top `--seeds` nodes of any type seed a Personalized PageRank over every SKB edge
  made undirected (restart `--restart`, `--iters` power iterations, seeds weighted by their cc
  score); final score = minmax(cc) + gamma * minmax(PPR) over the candidates, gamma picked on val.
  Every node's text is searched for the seeds (an author or a field of study can match the query in
  STaRK-MAG), while the ranking itself is over the candidates (papers in MAG, everything in Prime).
- `linear`: a linear scorer over the union of the cc and PPR top 100, with structural features
  (seed or not, edges to seeds by edge type, two-hop reach, degree, node type) on top of the BM25,
  dense, cc and PPR scores. Trained on the train split (listwise softmax), L2 picked on val.

Reports STaRK's metrics (Hit@1, Hit@5, Recall@20, MRR) on the synthetic test split and the
human-generated set, ranking over the SKB's candidate ids. MRR is over each method's top 100.

QA rows are read from STaRK's CSV and split files directly (the stark-qa loader `eval`s answer
lists); the SKB comes from `stark_qa.load_skb`. Needs stark-qa, bm25s, scipy, torch and
sentence-transformers.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

DEPTH = 100
GAMMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0]
BETAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = x.min(), x.max()
    return (x - lo) / ((hi - lo) or 1.0)


def load_qa(qa_dir: Path, name: str) -> tuple[dict, dict[str, list[int]]]:
    """{qid: (query, answers)} for the synthetic and human sets, and the split -> qids map."""
    rows = {}
    for file, tag in (("stark_qa.csv", ""), ("stark_qa_human_generated_eval.csv", "h")):
        with (qa_dir / f"{name}-{file}").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows[f"{tag}{r['id']}"] = (r["query"], [int(a) for a in ast.literal_eval(r["answer_ids"])])
    splits = {s: [l.strip() for l in (qa_dir / f"{name}-{s}.index").open() if l.strip()] for s in ("train", "val", "test")}
    splits["human"] = [q for q in rows if q.startswith("h")]
    return rows, splits


class Index:
    """Text of every node (BM25 and bekko), the undirected graph, and which nodes are candidates."""

    def __init__(self, skb, args: argparse.Namespace) -> None:
        self.n = skb.num_nodes()
        cache = args.cache
        cache.mkdir(parents=True, exist_ok=True)
        self.candidates = np.zeros(self.n, dtype=bool)
        self.candidates[np.array(skb.candidate_ids)] = True
        self.cand_ids = np.flatnonzero(self.candidates)
        docs_path = cache / "docs-all.jsonl"
        if not docs_path.exists():
            with docs_path.open("w", encoding="utf-8") as f:
                for i in range(self.n):
                    f.write(json.dumps(skb.get_doc_info(i, add_rel=False, compact=False), ensure_ascii=False) + "\n")
            log(f"wrote {self.n} docs")

        import bm25s

        docs = [json.loads(l) for l in docs_path.open(encoding="utf-8")]
        self.bm25 = bm25s.BM25()
        self.bm25.index(bm25s.tokenize(docs, stopwords="en", show_progress=False), show_progress=False)
        log("bm25 indexed")

        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(args.model, device=args.device)
        self.model.max_seq_length = args.max_seq
        emb = cache / f"emb-all-{args.max_seq}.npy"
        if not emb.exists():
            out = np.lib.format.open_memmap(emb.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16, shape=(self.n, 384))
            for start in range(0, self.n, 10000):
                block = self.model.encode(docs[start : start + 10000], batch_size=args.batch, normalize_embeddings=True,
                                          show_progress_bar=False, convert_to_numpy=True)
                out[start : start + len(block)] = block.astype(np.float16)
                log(f"embedded {start + len(block)}/{self.n}")
            out.flush()
            del out
            emb.with_suffix(".tmp.npy").rename(emb)
        del docs
        self.vectors = np.load(emb)  # float16; scored in float32 chunks

        src, dst = (np.asarray(t).astype(np.int32) for t in skb.edge_index)
        types = np.asarray(skb.edge_types).astype(np.int8)
        both_src, both_dst = np.concatenate([src, dst]), np.concatenate([dst, src])
        both_t = np.concatenate([types, types])
        del src, dst
        self.n_types = int(types.max()) + 1
        ones = np.ones(len(both_src), dtype=np.float32)
        self.adj = sp.csr_matrix((ones, (both_src, both_dst)), shape=(self.n, self.n))
        self.adj_by_type = []
        for t in range(self.n_types):
            m = both_t == t
            self.adj_by_type.append(sp.csr_matrix((ones[m], (both_src[m], both_dst[m])), shape=(self.n, self.n)))
        del both_src, both_dst, both_t, ones
        self.degree = np.asarray(self.adj.sum(axis=1)).ravel()
        self.inv_degree = np.where(self.degree > 0, 1.0 / np.maximum(self.degree, 1), 0.0).astype(np.float32)
        self.gpu_adj = None
        if str(args.device).startswith("cuda"):
            import torch

            a = torch.sparse_csr_tensor(torch.from_numpy(self.adj.indptr.astype(np.int64)),
                                        torch.from_numpy(self.adj.indices.astype(np.int64)),
                                        torch.from_numpy(self.adj.data), size=(self.n, self.n)).to(args.device)
            self.gpu_adj = (a, torch.from_numpy(self.inv_degree).to(args.device))
        self.node_types = np.asarray(skb.node_types)
        self.n_node_types = int(self.node_types.max()) + 1
        log(f"graph: {self.n} nodes, {self.adj.nnz} directed entries, {self.n_types} edge types, "
            f"{len(self.cand_ids)} candidates")

    def dense_top(self, q: np.ndarray, chunk: int = 131072) -> tuple[list, list]:
        """Per query, the top DEPTH (ids, cosines) over all nodes and over candidates."""
        best_all = [(np.empty(0, np.int64), np.empty(0, np.float32))] * len(q)
        best_cand = list(best_all)
        merge = lambda old, ids, s: (lambda i, v: (i[np.argsort(-v)[:DEPTH]], np.sort(v)[::-1][:DEPTH]))(
            np.concatenate([old[0], ids]), np.concatenate([old[1], s]))
        for start in range(0, self.n, chunk):
            sims = np.asarray(self.vectors[start : start + chunk], dtype=np.float32) @ q.T
            cand = self.candidates[start : start + chunk]
            for k in range(len(q)):
                col = sims[:, k]
                top = np.argpartition(-col, min(DEPTH, len(col) - 1))[:DEPTH]
                best_all[k] = merge(best_all[k], top + start, col[top])
                if cand.all():
                    best_cand[k] = best_all[k]
                elif cand.any():
                    ci = np.flatnonzero(cand)
                    cv = col[ci]
                    top = np.argpartition(-cv, min(DEPTH, len(cv) - 1))[:DEPTH]
                    best_cand[k] = merge(best_cand[k], ci[top] + start, cv[top])
        return best_all, best_cand


def fuse(b_ids: np.ndarray, b_s: np.ndarray, d_ids: np.ndarray, d_s: np.ndarray, alpha: float):
    b = dict(zip(b_ids.tolist(), minmax(b_s.astype(np.float32)).tolist()))
    d = dict(zip(d_ids.tolist(), minmax(d_s.astype(np.float32)).tolist()))
    cc = {u: alpha * d.get(u, 0.0) + (1 - alpha) * b.get(u, 0.0) for u in set(b) | set(d)}
    ids = np.array(sorted(cc, key=lambda u: -cc[u])[:DEPTH])
    return b, d, cc, ids


def first_stage(ix: Index, queries: list[str], alpha: float) -> list[dict]:
    """Per query: BM25 / dense / cc top-100 over the candidates (the ranking), and the cc top over
    every node (the PPR seeds; the same list when every node is a candidate)."""
    import bm25s

    out = []
    tokens = bm25s.tokenize(queries, stopwords="en", show_progress=False)
    docs, scores = ix.bm25.retrieve(tokens, k=DEPTH * 10, show_progress=False, n_threads=8)
    q = ix.model.encode(queries, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    dense_all, dense_cand = ix.dense_top(q.astype(np.float32))
    for k in range(len(queries)):
        keep = ix.candidates[docs[k]]
        b_ids, b_s = docs[k][keep][:DEPTH], scores[k][keep][:DEPTH]
        d_ids, d_s = dense_cand[k]
        b, d, cc, cc_ids = fuse(b_ids, b_s, d_ids, d_s, alpha)
        _, _, cc_all, seed_ids = fuse(docs[k][:DEPTH], scores[k][:DEPTH], *dense_all[k], alpha)
        out.append({"bm25": b_ids, "dense": d_ids, "cc": cc_ids, "b": b, "d": d, "ccmap": cc,
                    "seeds": seed_ids, "seed_s": np.array([cc_all[u] for u in seed_ids], dtype=np.float32)})
    return out


def ppr(ix: Index, firsts: list[dict], args: argparse.Namespace, scope: str = "full") -> tuple[np.ndarray, np.ndarray]:
    """PPR vectors (nodes x queries) seeded by each query's cc top `--seeds` over all nodes,
    weighted by cc, and which nodes are one hop from a seed. The graph is undirected, so
    P^T r = A D^-1 r. Runs on the GPU when `--device` is cuda."""
    seeds = np.zeros((ix.n, len(firsts)), dtype=np.float32)
    for k, f in enumerate(firsts):
        ids, s = f["seeds"][: args.seeds], f["seed_s"][: args.seeds]
        w = s + 1e-6
        seeds[ids, k] = w / w.sum()
    if scope == "local":
        return local_ppr(ix, seeds, args)
    if scope.startswith("push:"):
        return push_ppr(ix, seeds, args, scope)
    if ix.gpu_adj is not None:
        import torch

        a, inv = ix.gpu_adj
        sd = torch.from_numpy(seeds).to(a.device)
        r = sd.clone()
        for _ in range(args.iters):
            r = (1 - args.restart) * (a @ (inv[:, None] * r)) + args.restart * sd
        reach1 = (a @ (sd > 0).float()) > 0
        return r.cpu().numpy(), reach1.cpu().numpy()
    r = seeds.copy()
    for _ in range(args.iters):
        r = (1 - args.restart) * (ix.adj @ (ix.inv_degree[:, None] * r)) + args.restart * seeds
    return r, (ix.adj @ (seeds > 0).astype(np.float32)) > 0


LOCAL_STATS: dict[str, list[tuple[int, int]]] = {}  # scope -> (nodes, directed edge entries) per query


def local_ppr(ix: Index, seeds: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """PPR restricted to the nodes within `--local-hops` of each query's seeds, `--local-iters`
    iterations, global degrees: mass that would step outside the subgraph is dropped. This is the
    walk a single query call can afford, unlike one over the whole graph. Computed for a batch of
    queries at once by masking the full-graph iteration, which gives the same vector as iterating
    on each extracted subgraph. Subgraph sizes are logged as the cost a query would pay."""
    if ix.gpu_adj is not None:
        import torch

        a, inv = ix.gpu_adj
        sd = torch.from_numpy(seeds).to(a.device)
        step = lambda x: a @ x
        fl = lambda m: m.float()
        to_np = lambda x: x.cpu().numpy()
    else:
        sd, inv = seeds, ix.inv_degree
        step = lambda x: ix.adj @ x
        fl = lambda m: m.astype(np.float32)
        to_np = lambda x: x
    mask = sd > 0
    frontier = mask
    reach1 = None
    for hop in range(args.local_hops):
        frontier = step(fl(frontier)) > 0
        if hop == 0:
            reach1 = frontier
        mask = mask | frontier
    m = fl(mask)
    r = sd.clone() if ix.gpu_adj is not None else sd.copy()
    for _ in range(args.local_iters):
        r = m * ((1 - args.restart) * step(inv[:, None] * r) + args.restart * sd)
    nodes = to_np(m.sum(0))
    entries = to_np((step(m) * m).sum(0))
    LOCAL_STATS.setdefault("local", []).extend(zip(nodes.astype(int).tolist(), entries.astype(int).tolist()))
    return to_np(r), to_np(reach1)


def push_ppr(ix: Index, seeds: np.ndarray, args: argparse.Namespace, scope: str) -> tuple[np.ndarray, np.ndarray]:
    """Forward-push approximate PPR (Andersen, Chung and Lang 2006) with threshold eps = the number
    after "push:": a node pushes while its residual exceeds eps times its degree. The work per query
    is bounded by about 1 / (eps * restart) edge visits whatever the graph's size. Rounds are
    synchronous (every active node pushes at once) and run for a batch of queries together on the
    full matrix; the cost logged per query is what a push over the stored adjacency would pay:
    the nodes it touches and the sum of the degrees of the nodes it pushes from."""
    eps = float(scope.split(":", 1)[1])
    gpu = ix.gpu_adj is not None
    if gpu:
        import torch

        a, inv = ix.gpu_adj
        res = torch.from_numpy(seeds).to(a.device)
        deg = torch.from_numpy(ix.degree.astype(np.float32)).to(a.device)
        step = lambda x: a @ x
        zeros = torch.zeros_like
        to_np = lambda x: x.cpu().numpy()
    else:
        res, inv, deg = seeds.copy(), ix.inv_degree, ix.degree.astype(np.float32)
        step = lambda x: ix.adj @ x
        zeros = np.zeros_like
        to_np = lambda x: x
    pr = zeros(res)
    touched = res > 0
    work = zeros(res[0])
    thresh = eps * deg[:, None]
    for _ in range(args.push_rounds):
        active = (res > thresh) & (deg[:, None] > 0)
        if not bool(active.any()):
            break
        act = active.float() if gpu else active.astype(np.float32)
        out = res * act
        work = work + (deg[:, None] * act).sum(0)
        pr = pr + args.restart * out
        spread = (1 - args.restart) * step(inv[:, None] * out)
        res = res - out + spread
        touched = touched | (spread > 0)
    seed_on = (torch.from_numpy(seeds).to(a.device) > 0).float() if gpu else (seeds > 0).astype(np.float32)
    reach1 = step(seed_on) > 0
    nodes = to_np(touched.sum(0))
    LOCAL_STATS.setdefault(scope, []).extend(zip(nodes.astype(int).tolist(), to_np(work).astype(int).tolist()))
    return to_np(pr), to_np(reach1)


def metrics(ranked: np.ndarray, gold: list[int]) -> dict[str, float]:
    g = set(gold)
    hits = [int(u) in g for u in ranked[:DEPTH]]
    first = next((k for k, h in enumerate(hits) if h), None)
    return {"hit@1": float(any(hits[:1])), "hit@5": float(any(hits[:5])),
            "recall@20": sum(hits[:20]) / len(g), "mrr": 0.0 if first is None else 1.0 / (first + 1)}


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def compact(ix: Index, f: dict, p: np.ndarray, reach1: np.ndarray) -> dict:
    """Keeps what later steps need of one query's PPR vector: the union of the cc and PPR top 100,
    with whether each is one hop from a seed."""
    pv = np.where(ix.candidates, p, 0.0)
    ptop = np.argpartition(-pv, DEPTH)[:DEPTH]
    units = np.union1d(f["cc"], ptop)
    return {"units": units, "cc": np.array([f["ccmap"].get(int(u), 0.0) for u in units], dtype=np.float32), "p": pv[units],
            "adj": reach1[units].astype(np.float32)}


def mixed(c: dict, gamma: float, beta: float = 0.0) -> np.ndarray:
    """Untrained formula: minmax(cc) + gamma * minmax(PPR) + beta * [one hop from a seed]."""
    score = minmax(c["cc"]) + gamma * minmax(c["p"]) + beta * c["adj"]
    return c["units"][np.argsort(-score)][:DEPTH]


def features(ix: Index, f: dict, c: dict, seeds_n: int, reach1: np.ndarray) -> np.ndarray:
    """Features of the candidates `c["units"]` for the linear scorer."""
    units = c["units"]
    seeds = f["seeds"][:seeds_n]
    s = np.zeros(ix.n, dtype=np.float32)
    s[seeds] = 1.0
    hop1_t = np.stack([ix.adj_by_type[t][units] @ s for t in range(ix.n_types)], axis=1)
    hop1 = ix.adj[units] @ s
    hop2 = (ix.adj[units] @ reach1.astype(np.float32)) > 0
    is_seed = s[units]
    nt = np.eye(ix.n_node_types, dtype=np.float32)[ix.node_types[units]]
    cols = [np.array([f["b"].get(int(u), 0.0) for u in units]), np.array([f["d"].get(int(u), 0.0) for u in units]),
            minmax(c["cc"]), minmax(c["p"]),
            is_seed, np.log1p(hop1), (hop1 > 0).astype(np.float32), hop2.astype(np.float32),
            np.log1p(ix.degree[units]) / 10]
    return np.concatenate([np.stack(cols, axis=1).astype(np.float32), np.log1p(hop1_t).astype(np.float32), nt], axis=1)


def bootstrap(a: list[float], b: list[float], n: int = 2000, seed: int = 1) -> tuple[float, float, float]:
    d = np.asarray(a) - np.asarray(b)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def train_linear(data: list[tuple[np.ndarray, np.ndarray]], l2: float, epochs: int, seed: int = 1):
    import torch

    torch.manual_seed(seed)
    dim = data[0][0].shape[1]
    w = torch.zeros(dim, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for k in rng.permutation(len(data)):
            x, y = data[k]
            if y.sum() == 0:
                continue
            logp = torch.log_softmax(torch.from_numpy(x) @ w, dim=0)
            t = torch.from_numpy(y)
            loss = -(logp * t).sum() / t.sum() + l2 * (w ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return w.detach().numpy()


def tune_curve(scope: str, comp: dict, gold: dict, cc_test: list[float], best_g: float, best_b: float,
               draws: int, sizes: tuple[int, ...] = (5, 10, 20, 50, 100, 200, 500)) -> list[str]:
    """How many labelled queries tuning gamma and beta needs: draw n val queries at random, pick
    the grid point with the best MRR on them (ties go to the smaller gamma, then beta), and score
    that choice on test. Also scores a few untuned presets."""
    grid = [(g, b) for g in GAMMAS for b in BETAS]
    val = np.array([[metrics(mixed(c, g, b), gd)["mrr"] for c, gd in zip(comp["val"], gold["val"])] for g, b in grid])
    test = np.array([np.mean([metrics(mixed(c, g, b), gd)["mrr"] for c, gd in zip(comp["test"], gold["test"])]) for g, b in grid])
    cc = float(np.mean(cc_test))
    best = test[grid.index((best_g, best_b))]
    out = [f"{scope}: tuning gamma/beta from n labelled val queries ({draws} draws), test MRR; cc {100 * cc:.2f}, "
           f"tuned on all {val.shape[1]} val {100 * best:.2f}, best on test {100 * test.max():.2f}",
           "", "| labelled queries | mean | p10 | p90 | draws below cc | most picked (gamma, beta) |", "|---:|---:|---:|---:|---:|---|"]
    rng = np.random.default_rng(7)
    for n in sizes:
        if n > val.shape[1]:
            continue
        picks = [int(np.argmax(val[:, rng.choice(val.shape[1], n, replace=False)].mean(axis=1))) for _ in range(draws)]
        got = test[picks]
        common = max(set(picks), key=picks.count)
        out.append(f"| {n} | {100 * got.mean():.2f} | {100 * np.percentile(got, 10):.2f} | {100 * np.percentile(got, 90):.2f} | "
                   f"{100 * np.mean(got < cc):.0f}% | {grid[common]} ({100 * picks.count(common) / draws:.0f}%) |")
    out += ["", "| preset (gamma, beta) | test MRR |", "|---|---:|"]
    for g, b in ((0.0, 0.0), (0.0, 0.3), (0.2, 0.3), (0.5, 0.3), (1.0, 0.3), (1.0, 0.5), (2.0, 0.5), (5.0, 0.5)):
        out.append(f"| ({g}, {b}) | {100 * test[grid.index((g, b))]:.2f} |")
    return out


def partial_report(args: argparse.Namespace, firsts: dict, comp_all: dict, gold: dict) -> None:
    """Untrained results as soon as val, test and human are done, so a run cut short by a time
    limit still leaves them: cc, cc+ppr and the fixed formula with gamma/beta picked on val."""
    lines = ["| method | set | Hit@1 | Hit@5 | Recall@20 | MRR |", "|---|---|---:|---:|---:|---:|"]
    cc_per = {s: [metrics(f["cc"], g)["mrr"] for f, g in zip(firsts[s], gold[s])] for s in ("test", "human")}
    rows: dict[str, dict] = {"cc": {s: mean_metrics([metrics(f["cc"], g) for f, g in zip(firsts[s], gold[s])]) for s in ("test", "human")}}
    deltas = []
    for scope, comp in comp_all.items():
        for b_grid, label in ((([0.0]), "cc+ppr"), (BETAS, "fixed")):
            grid = {(g, b): mean_metrics([metrics(mixed(c, g, b), gd) for c, gd in zip(comp["val"], gold["val"])])["mrr"]
                    for g in GAMMAS for b in b_grid}
            g, b = max(grid, key=lambda k: grid[k])
            key = f"{scope}: {label} (gamma {g}, beta {b})"
            rows[key] = {}
            for s in ("test", "human"):
                per = [metrics(mixed(c, g, b), gd) for c, gd in zip(comp[s], gold[s])]
                rows[key][s] = mean_metrics(per)
                d, lo, hi = bootstrap([r["mrr"] for r in per], cc_per[s])
                deltas.append(f"- {key}, {s}: {100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")
    for key, by in rows.items():
        for s in ("test", "human"):
            m = by[s]
            lines.append(f"| {key} | {s} | {100 * m['hit@1']:.2f} | {100 * m['hit@5']:.2f} | {100 * m['recall@20']:.2f} | {100 * m['mrr']:.2f} |")
    lines += ["", "MRR vs cc, paired bootstrap:", ""] + deltas
    for scope, stats in LOCAL_STATS.items():
        st = np.array(stats)
        lines.append(f"\n{scope} per query (val, test, human): nodes median {np.median(st[:, 0]):.0f}, p90 {np.percentile(st[:, 0], 90):.0f}; "
                     f"edge entries median {np.median(st[:, 1]):.0f}, p90 {np.percentile(st[:, 1], 90):.0f}")
    Path(str(args.out) + ".partial.md").write_text("\n".join(lines) + "\n")
    log("wrote partial report")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="prime")
    parser.add_argument("--skb-root", type=Path, required=True)
    parser.add_argument("--qa-dir", type=Path, required=True, help="dir with {name}-stark_qa.csv, -human csv, -{split}.index")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--max-seq", type=int, default=512)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--restart", type=float, default=0.15)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--ppr-scope", nargs="+", default=["full"], help="full, local, or push:<eps>")
    parser.add_argument("--push-rounds", type=int, default=100)
    parser.add_argument("--local-hops", type=int, default=2)
    parser.add_argument("--local-iters", type=int, default=5)
    parser.add_argument("--query-batch", type=int, default=256, help="queries per PPR batch (memory: nodes x batch floats)")
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--tune-curve", action="store_true", help="report how many labelled queries tuning gamma/beta needs")
    parser.add_argument("--tune-draws", type=int, default=300)
    parser.add_argument("--subsets", nargs="+", default=["text+graph+type", "text+graph", "text+type", "text+generic"])
    parser.add_argument("--save-generic", type=Path, help="write the text+generic weights here (with --linear)")
    parser.add_argument("--apply-generic", type=Path, nargs="*", default=[], help="also score with text+generic weights from these files")
    parser.add_argument("--max-train", type=int, default=3000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    t0 = time.time()

    import types

    if "tdc.resource" not in sys.modules:  # stark-qa imports PrimeKG only to build from raw data, which we never do
        try:
            import tdc.resource  # noqa: F401
        except ImportError:
            stub = types.ModuleType("tdc.resource")
            stub.PrimeKG = None
            sys.modules["tdc.resource"] = stub
    from stark_qa import load_skb

    skb = load_skb(args.name, root=str(args.skb_root), download_processed=True)
    rows, splits = load_qa(args.qa_dir, args.name)
    ix = Index(skb, args)
    log(f"index ready in {time.time() - t0:.0f}s")

    needed = ["val", "test", "human"] + (["train"] if args.linear else [])
    if args.linear and len(splits["train"]) > args.max_train:
        splits["train"] = list(np.random.default_rng(1).choice(splits["train"], args.max_train, replace=False))
    firsts: dict[str, list] = {}
    comp_all = {scope: {} for scope in args.ppr_scope}
    feats_all = {scope: {} for scope in args.ppr_scope}
    for split in needed:
        qids = splits[split]
        firsts[split] = []
        for scope in args.ppr_scope:
            comp_all[scope][split], feats_all[scope][split] = [], []
        for start in range(0, len(qids), args.query_batch):
            batch = qids[start : start + args.query_batch]
            fs = first_stage(ix, [rows[q][0] for q in batch], args.alpha)
            for scope in args.ppr_scope:
                p, reach1 = ppr(ix, fs, args, scope)
                for k, f in enumerate(fs):
                    c = compact(ix, f, p[:, k], reach1[:, k])
                    if args.linear:
                        feats_all[scope][split].append(features(ix, f, c, args.seeds, reach1[:, k]))
                    comp_all[scope][split].append(c)
                del p, reach1
            for f in fs:
                for key in ("b", "d", "ccmap", "seed_s"):
                    del f[key]
                firsts[split].append(f)
            log(f"{split}: {start + len(batch)}/{len(qids)}")
        log(f"{split}: {len(qids)} queries first stage + PPR")
        if args.out and split == "human":
            partial_report(args, firsts, comp_all, {s: [rows[q][1] for q in splits[s]] for s in ("val", "test", "human")})

    gold = {s: [rows[q][1] for q in splits[s]] for s in needed}
    results: dict[str, dict[str, dict[str, float]]] = {}
    for name in ("bm25", "dense", "cc"):
        results[name] = {s: mean_metrics([metrics(f[name], g) for f, g in zip(firsts[s], gold[s])]) for s in ("val", "test", "human")}
    deltas: dict[tuple[str, str], tuple[float, float, float]] = {}
    val_mrr_all: dict[str, dict[float, float]] = {}
    tune_lines: list[str] = []
    for scope in args.ppr_scope:
        comp, feats = comp_all[scope], feats_all[scope]
        val_mrr_all[scope] = val_mrr = {g: mean_metrics([metrics(mixed(c, g), gd) for c, gd in zip(comp["val"], gold["val"])])["mrr"]
                   for g in GAMMAS}
        gamma = max(GAMMAS, key=lambda g: val_mrr[g])
        log(f"{scope}: val MRR by gamma: " + ", ".join(f"{g}: {v:.4f}" for g, v in val_mrr.items()))
        results[f"{scope}: cc+ppr (gamma {gamma})"] = {s: mean_metrics([metrics(mixed(c, gamma), g) for c, g in zip(comp[s], gold[s])])
                                              for s in ("val", "test", "human")}

        grid = {(g, b): mean_metrics([metrics(mixed(c, g, b), gd) for c, gd in zip(comp["val"], gold["val"])])["mrr"]
                for g in GAMMAS for b in BETAS}
        gamma2, beta = max(grid, key=lambda gb: grid[gb])
        log(f"{scope}: fixed formula: best on val gamma {gamma2}, beta {beta}, MRR {grid[(gamma2, beta)]:.4f}")
        fixed_key = f"{scope}: fixed: cc + {gamma2}*ppr + {beta}*adjacent"
        results[fixed_key] = {s: mean_metrics([metrics(mixed(c, gamma2, beta), g) for c, g in zip(comp[s], gold[s])])
                              for s in ("val", "test", "human")}
        cc_per = {s: [metrics(f["cc"], g)["mrr"] for f, g in zip(firsts[s], gold[s])] for s in ("test", "human")}
        if args.tune_curve:
            tune_lines.extend(tune_curve(scope, comp, gold, cc_per["test"], gamma2, beta, args.tune_draws))
        for s in ("test", "human"):
            deltas[(f"{scope}: cc+ppr (gamma {gamma})", s)] = bootstrap([metrics(mixed(c, gamma), g)["mrr"] for c, g in zip(comp[s], gold[s])], cc_per[s])
            deltas[(fixed_key, s)] = bootstrap([metrics(mixed(c, gamma2, beta), g)["mrr"] for c, g in zip(comp[s], gold[s])], cc_per[s])
        if args.linear:
            data = {s: [(c["units"], x, np.isin(c["units"], g).astype(np.float32)) for c, x, g in zip(comp[s], feats[s], gold[s])]
                    for s in needed}
            mu = np.concatenate([x for _, x, _ in data["train"]]).mean(axis=0)
            sd = np.concatenate([x for _, x, _ in data["train"]]).std(axis=0) + 1e-6
            names = ["bm25", "dense", "cc", "ppr", "seed", "log hop1", "hop1>0", "hop2", "log degree"] + \
                    [f"edge {t}" for t in range(ix.n_types)] + [f"type {t}" for t in range(ix.n_node_types)]
            text = [0, 1, 2]
            graph = list(range(3, 9 + ix.n_types))
            types = list(range(9 + ix.n_types, len(names)))
            generic = [3, 4, 5, 6, 7, 8]  # ppr, seed, log hop1, hop1>0, hop2, log degree: no edge or node types
            subsets = {"text+graph+type": text + graph + types, "text+graph": text + graph, "text+type": text + types,
                       "text+generic": text + generic}
            cc_test = {s: [metrics(f["cc"], g)["mrr"] for f, g in zip(firsts[s], gold[s])] for s in ("test", "human")}
            subsets = {k: v for k, v in subsets.items() if k in args.subsets}
            for label, cols in subsets.items():
                norm = lambda x, cols=cols: ((x - mu) / sd)[:, cols]
                best = None
                for l2 in (0.0, 1e-4, 1e-3):
                    for epochs in (1, 3):
                        w = train_linear([(norm(x), y) for _, x, y in data["train"]], l2, epochs)
                        m = mean_metrics([metrics(u[np.argsort(-(norm(x) @ w))], g) for (u, x, _), g in zip(data["val"], gold["val"])])["mrr"]
                        log(f"{scope}: linear {label} l2 {l2} epochs {epochs}: val MRR {m:.4f}")
                        if best is None or m > best[0]:
                            best = (m, l2, epochs, w)
                _, l2, epochs, w = best
                key = f"{scope}: linear {label} (l2 {l2}, {epochs} ep)"
                results[key] = {}
                for s in ("val", "test", "human"):
                    per = [metrics(u[np.argsort(-(norm(x) @ w))], g) for (u, x, _), g in zip(data[s], gold[s])]
                    results[key][s] = mean_metrics(per)
                    if s in cc_test:
                        deltas[(key, s)] = bootstrap([r["mrr"] for r in per], cc_test[s])
                log(f"{scope}: weights {label}: " + ", ".join(f"{names[c]} {v:+.2f}" for c, v in zip(cols, w)))
                if label == "text+generic":
                    generic_w = {names[c]: float(v) for c, v in zip(cols, w)}
            # cross-graph: generic weights trained on another graph, features standardized with this graph's own train stats
            gcols = text + generic
            if args.save_generic:
                Path(str(args.save_generic).format(scope=scope)).write_text(json.dumps({"graph": args.name, "weights": generic_w}, indent=1))
            for path in args.apply_generic:
                path = Path(str(path).format(scope=scope))
                if not path.exists():
                    log(f"{scope}: no {path}, skipping")
                    continue
                other = json.loads(path.read_text())
                w = np.array([other["weights"][names[c]] for c in gcols], dtype=np.float32)
                key = f"{scope}: linear text+generic, weights from {other['graph']}"
                results[key] = {}
                for s in ("val", "test", "human"):
                    per = [metrics(u[np.argsort(-(((x - mu) / sd)[:, gcols] @ w))], g) for (u, x, _), g in zip(data[s], gold[s])]
                    results[key][s] = mean_metrics(per)
                    if s in cc_test:
                        deltas[(key, s)] = bootstrap([r["mrr"] for r in per], cc_test[s])

    print(f"STaRK-{args.name}: {ix.n} nodes, {int(ix.candidates.sum())} candidates; alpha {args.alpha}, seeds {args.seeds}, "
          f"restart {args.restart}, iters {args.iters} (full), {args.local_iters} (local, {args.local_hops} hops)" + "; queries " + ", ".join(f"{s} {len(splits[s])}" for s in needed))
    print()
    print("| method | set | Hit@1 | Hit@5 | Recall@20 | MRR |")
    print("|---|---|---:|---:|---:|---:|")
    for name, by_set in results.items():
        for s in ("test", "human", "val"):
            m = by_set[s]
            print(f"| {name} | {s} | {100 * m['hit@1']:.2f} | {100 * m['hit@5']:.2f} | {100 * m['recall@20']:.2f} | {100 * m['mrr']:.2f} |")
    for scope, stats in LOCAL_STATS.items():
        st = np.array(stats)
        what = f"{args.local_hops} hops, {args.local_iters} iterations: subgraph" if scope == "local" else "touched"
        print(f"\n{scope} ({what}) per query: nodes median {np.median(st[:, 0]):.0f}, p90 {np.percentile(st[:, 0], 90):.0f}, "
              f"max {st[:, 0].max():.0f}; edge entries median {np.median(st[:, 1]):.0f}, p90 {np.percentile(st[:, 1], 90):.0f}, "
              f"max {st[:, 1].max():.0f}; whole graph {ix.n} nodes, {int(ix.adj.data.sum())} edge entries with multiplicity")
    if tune_lines:
        print("\n" + "\n".join(tune_lines))
    if deltas:
        print("\nMRR vs cc, paired bootstrap (mean diff [95% CI]):\n")
        for (key, s), (d, lo, hi) in deltas.items():
            print(f"- {key}, {s}: {100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")
    for scope, vm in val_mrr_all.items():
        print(f"\n{scope}: val MRR by gamma: " + ", ".join(f"{g}: {100 * v:.2f}" for g, v in vm.items()))
    print(f"wall {time.time() - t0:.0f}s")
    if args.out:
        args.out.write_text(json.dumps({"results": results, "val_mrr_by_gamma": val_mrr_all}, indent=1))


if __name__ == "__main__":
    main()
