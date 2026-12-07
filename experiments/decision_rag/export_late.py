#!/usr/bin/env python3
"""Export RERANK's late-interaction artifacts for the Rust side (`late-v1/`).

Writes, from the cached 16-language 64-d head (`maxsim_compress.py`'s `head-all-64.npy`) and the
ColBERTv2-style residual codec rebuilt exactly as `maxsim_compress.Residual(sample, 1024)`:

- `head.f32`: 384 x 64 row-major little-endian f32 W; projected = normalize(x @ W), where x is
  bekko's L2-normalised final token vector (specials kept, as `maxsim.Tokens` gives them);
- `centroids.f32`: 1024 x 64 row-major little-endian f32, and `quant.json` (cutoffs, weights);
- `fixture.json`: three query/document pairs (ja, fr, en) with token ids, projected vectors, the
  Ward-capped document vectors, their residual codes and the MaxSim score, for parity tests.

`--check` also scores MIRACL ja and fr held-out at beta 0.5 with the rebuilt codec (uncapped), to
confirm it is the one behind results-2026-12-06.md (2-bit, 1024 centroids: ja 0.662, fr 0.549).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import maxsim  # noqa: E402
import maxsim_compress as mc  # noqa: E402
import maxsim_head as mh  # noqa: E402
import run as dr  # noqa: E402

CAP = 128


def ward_cap(m: np.ndarray, t: int) -> np.ndarray:
    """Ward clustering to t clusters; cluster means renormalised, ordered by smallest member index."""
    if len(m) <= t:
        return m
    labels = fcluster(linkage(m, method="ward"), t, criterion="maxclust")
    order = sorted(np.unique(labels), key=lambda k: int(np.flatnonzero(labels == k)[0]))
    return mc.normalise(np.stack([m[labels == k].mean(axis=0) for k in order]))


def r6(x) -> list:
    return np.round(np.asarray(x, dtype=np.float64), 6).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True, help="maxsim-cache (head-all-64.npy, train/)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--set", action="append", default=[], help="MIRACL set for --check and fixtures: name=data,emb,bm25,alpha")
    parser.add_argument("--mldr", required=True, help="data,emb,bm25 of MLDR-en pages (en fixture)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--tune", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--centroid-sample", type=int, default=262144)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    weight = np.load(args.cache / "head-all-64.npy").astype(np.float32)
    assert weight.shape == (384, 64), weight.shape
    project = lambda m: mc.normalise(np.asarray(m, dtype=np.float32) @ weight)
    weight.astype("<f4").tofile(args.out / "head.f32")

    # The same sample and seeds as maxsim_compress.main.
    offsets = np.load(args.cache / "train" / "offsets.npy")
    flat = np.memmap(args.cache / "train" / "tokens.f16", dtype=np.float16, mode="r", shape=(int(offsets[-1]), 384))
    rng = np.random.default_rng(1)
    pick = np.sort(rng.choice(len(flat), args.centroid_sample, replace=False))
    sample = project(flat[pick])
    res = mc.Residual(sample, 1024)
    del sample
    res.c.astype("<f4").tofile(args.out / "centroids.f32")
    (args.out / "quant.json").write_text(json.dumps({
        "dims": 64, "centroids": 1024, "bits": 2, "cap": CAP, "hidden": 384,
        "cutoffs": [float(x) for x in res.cutoffs], "weights": [float(x) for x in res.weights],
    }, indent=1))
    print("wrote head, centroids, quant", file=sys.stderr, flush=True)

    sets = {spec.split("=", 1)[0]: mh.Dataset(spec.split("=", 1)[0], spec.split("=", 1)[1], args, None) for spec in args.set}
    if args.check:
        for name, s in sets.items():
            per = []
            for q in s.test:
                qv = project(s.vectors[("q", q)])
                sims = np.array([float((qv @ res(project(s.vectors[("p", i)])).T).max(axis=1).sum()) for i in s.cands[q]])
                per.append(mc.ndcgs([s.ids[i] for i in s.cands[q]], s.fused[q], sims, s.qrels[q], [0.5])["beta=0.5"])
            print(f"check {name}: 2-bit/1024 uncapped, held-out nDCG@10 at beta 0.5 = {np.mean(per):.3f}", flush=True)

    # Fixtures: for ja and fr, the first held-out query and its first judged-relevant candidate,
    # preferring a passage longer than CAP tokens; for en, an MLDR query and its best dense passage.
    tokens = maxsim.Tokens(args.model, None, 512, False)
    tok = tokens.model.tokenizer
    pairs = []
    for name, s in sets.items():
        corpus = dr.Corpus(Path(args.set[list(sets).index(name)].split("=", 1)[1].split(",")[0]),
                           Path(args.set[list(sets).index(name)].split("=", 1)[1].split(",")[1]), passage_chars=10**9)
        chosen = None
        for q in s.test:
            for i, g in zip(s.cands[q], s.gold(q)):
                if g > 0 and (chosen is None or (len(s.vectors[("p", i)]) > CAP and len(s.vectors[("p", chosen[1])]) <= CAP)):
                    chosen = (q, i)
            if chosen and len(s.vectors[("p", chosen[1])]) > CAP:
                break
        q, i = chosen
        pairs.append((name, corpus.queries[q], corpus.passage_text(i)))
    data, emb, bm25 = (Path(x) for x in args.mldr.split(","))
    corpus = dr.Corpus(data, emb, passage_chars=10**9)
    qrels = dr.load_qrels(data / "qrels" / "test.tsv")
    qid = sorted(q for q, rel in qrels.items() if any(g > 0 for g in rel.values()) and q in corpus.query_row)[0]
    gold_page = next(d for d, g in qrels[qid].items() if g > 0)
    page = corpus.pages[corpus.page_index[gold_page]]
    qv = corpus.query_vectors[corpus.query_row[qid]]
    cos = np.asarray(corpus.passage_vectors[page["start"] : page["end"]], dtype=np.float32) @ qv
    pairs.append(("en", corpus.queries[qid], corpus.passage_text(page["start"] + int(np.argmax(cos)))))

    out = {"model": "hotchpotch/bekko-embedding-v1-a8m@c721113d59a1d91b447450324f51c4b3332c924a", "max_seq": 512,
           "note": "vectors rounded to 6 decimals; scores computed in float32 from unrounded vectors", "pairs": []}
    for lang, qtext, dtext in pairs:
        qraw, draw = tokens.encode([qtext, dtext])
        qp, dp = project(qraw), project(draw)
        capped = ward_cap(dp, CAP)
        ids = (capped @ res.c.T).argmax(axis=1)
        base = res.c[ids]
        buckets = np.digitize(capped - base, res.cutoffs)
        recon = mc.normalise(base + res.weights[buckets])
        enc = lambda t: tok(t, truncation=True, max_length=512)["input_ids"]
        qids_, dids_ = enc(qtext), enc(dtext)
        assert len(qids_) == len(qp) and len(dids_) == len(dp), (len(qids_), len(qp), len(dids_), len(dp))
        out["pairs"].append({
            "lang": lang, "query": qtext, "doc": dtext,
            "query_token_ids": qids_, "doc_token_ids": dids_,
            "query_vectors": r6(qp), "doc_vectors": r6(dp), "doc_tokens": len(dp),
            "capped": len(dp) > CAP, "doc_vectors_capped": r6(capped) if len(dp) > CAP else None,
            "centroid_ids": ids.tolist(), "buckets": buckets.astype(int).tolist(),
            "maxsim_float_uncapped": float((qp @ dp.T).max(axis=1).sum()),
            "maxsim_float_capped": float((qp @ capped.T).max(axis=1).sum()),
            "maxsim_residual": float((qp @ recon.T).max(axis=1).sum()),
        })
        print(f"fixture {lang}: query {len(qp)} tokens, doc {len(dp)} tokens -> {len(capped)}", file=sys.stderr, flush=True)
    (args.out / "fixture.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
