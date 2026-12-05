#!/usr/bin/env python3
"""Retrieval quality of glev-infer's Rust embedding path against the FP32 sentence-transformers model.

    python3 embedding_retrieval_eval.py --concorde-scripts CONCORDE/crates/eval/scripts \
        --model-dir MODEL_DIR --tokenizer TOKENIZER.json --pack PACK --embed-bin EMBED_TEXTS \
        --work WORK_DIR [--out results.tsv] DATASET_DIR...

For each BEIR-layout dataset (concorde's hybrid_eval.load_dataset: corpus order, judged test
queries), embeds documents and queries twice: with the FP32 model through sentence-transformers
(no prompts, as embed_eval uses for bekko; batched by length to bound memory) and with the Rust path (the `embed_texts` example
over a glev pack). Ranks the top 100 by cosine exactly like embed_eval.dense_run and reports
nDCG@10 / Recall@100 / MRR@10 (hybrid_eval.mean_quality) for FP32 queries and documents, Rust
queries over FP32 documents (in-canister query embedding against an offline-built index), and
Rust for both. Also reports the cosine between the two paths' vectors. Embeddings are cached in
WORK_DIR.

Needs numpy and sentence-transformers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def encode_budgeted(model, texts, path, budget):
    """FP32 sentence-transformers embeddings of `texts`, L2-normalized, written to `path` (.npy).

    Texts go in length-sorted batches whose attention size (batch x tokens^2) stays under
    `budget`, so a few multi-thousand-token documents cannot exhaust memory (a fixed batch of 32
    at 3,500 tokens needs ~10 GB of attention scores). Rows are streamed into a memory-mapped file.
    """
    import numpy as np

    tokenizer = model.tokenizer
    lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=True)["input_ids"]]
    order = sorted(range(len(texts)), key=lambda index: lengths[index])
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(texts), model.get_sentence_embedding_dimension()))
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and end - start < 32 and (end - start + 1) * lengths[order[end]] ** 2 <= budget:
            end += 1
        batch = order[start:end]
        vectors = model.encode([texts[i] for i in batch], batch_size=len(batch), convert_to_numpy=True, show_progress_bar=False)
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        out[batch] = vectors.astype(np.float32)
        start = end
    out.flush()
    del out


def rank(queries, corpus, qids, doc_ids, depth):
    """embed_eval.dense_run's ranking, over precomputed vectors."""
    import numpy as np

    run = {}
    for start in range(0, len(qids), 256):
        scores = queries[start : start + 256] @ corpus.T
        top = np.argpartition(-scores, min(depth, scores.shape[1] - 1), axis=1)[:, :depth]
        for row, qid in enumerate(qids[start : start + 256]):
            order = top[row][np.argsort(-scores[row, top[row]], kind="stable")]
            run[qid] = [doc_ids[index] for index in order]
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--concorde-scripts", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--embed-bin", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cpu", help="torch device for the FP32 model (cpu, mps, cuda)")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--skip-fp32", action="store_true",
        help="embed with the Rust path only (compare with FP32 numbers measured elsewhere)",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for torch and the Rust embedder")
    parser.add_argument(
        "--attention-budget", type=int, default=20_000_000,
        help="max batch x tokens^2 per FP32 encode call (bounds attention memory)",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.concorde_scripts))
    import numpy as np
    from hybrid_eval import DEPTH, load_dataset, mean_quality

    model = None
    header = ["dataset", "queries", "documents", "ndcg@10", "recall@100", "mrr@10"]
    print("\t".join(header), flush=True)
    rows = []
    for directory in args.datasets:
        documents, judged = load_dataset(directory, args.split)
        qids = list(judged)
        doc_ids = [doc_id for doc_id, _ in documents]
        work = args.work / directory.name
        work.mkdir(parents=True, exist_ok=True)
        vectors = {}
        for kind, texts in (("queries", [judged[q][0] for q in qids]), ("docs", [t for _, t in documents])):
            fp32_path = work / f"fp32.{kind}.npy"
            if not fp32_path.exists() and not args.skip_fp32:
                if model is None:
                    import torch

                    torch.set_num_threads(args.threads)
                    from sentence_transformers import SentenceTransformer

                    # Transformers 5 loads the checkpoint's own dtype (bfloat16) unless told
                    # otherwise; the baseline is FP32, like the parity reference.
                    model = SentenceTransformer(
                        str(args.model_dir), device=args.device, model_kwargs={"dtype": torch.float32}
                    )
                partial = fp32_path.with_suffix(".partial.npy")
                encode_budgeted(model, texts, partial, args.attention_budget)
                partial.rename(fp32_path)
            rust_path = work / f"rust-{args.pack.stem}.{kind}.npy"
            if not rust_path.exists():
                texts_path = work / f"{kind}.jsonl"
                with open(texts_path, "w", encoding="utf-8") as out:
                    for text in texts:
                        out.write(json.dumps(text, ensure_ascii=False) + "\n")
                subprocess.run(
                    [str(args.embed_bin), str(args.tokenizer), str(args.pack), str(texts_path), str(rust_path)],
                    check=True,
                    env={**os.environ, "EMBED_THREADS": str(args.threads)},
                )
            vectors[("rust", kind)] = np.load(rust_path)
            if not fp32_path.exists():
                continue
            vectors[("fp32", kind)] = np.load(fp32_path)
            cosines = np.sum(vectors[("fp32", kind)] * vectors[("rust", kind)], axis=1)
            print(
                f"# {directory.name} {kind}: cosine(rust, fp32) min {cosines.min():.4f} "
                f"mean {cosines.mean():.5f} p1 {np.percentile(cosines, 1):.4f}",
                flush=True,
            )
        for query_side, doc_side in (("fp32", "fp32"), ("rust", "fp32"), ("rust", "rust")):
            if (query_side, "queries") not in vectors or (doc_side, "docs") not in vectors:
                continue
            run = rank(vectors[(query_side, "queries")], vectors[(doc_side, "docs")], qids, doc_ids, DEPTH)
            quality = mean_quality(run, judged)
            row = [directory.name, query_side, doc_side, *(round(value, 4) for value in quality)]
            print("\t".join(map(str, row)), flush=True)
            rows.append(row)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, delimiter="\t")
            writer.writerow(header)
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
