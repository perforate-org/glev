#!/usr/bin/env python3
"""Embed the passages, pages and queries of a page-complete dataset (build_pages.py output).

Writes float16, L2-normalised matrices next to the dataset under `--out`:

- `passages.npy`: one row per corpus.jsonl line, in file order.
- `pages.npy` + `pages.jsonl`: one row per page; the page text is its title plus the start of its
  first passage, the same text the judge reads as the page's description (`page_text`).
- `queries.npy` + `queries.jsonl`: one row per query.

Needs `sentence-transformers` and `numpy`; runs where the model is (the Mac: the cloud
containers cannot reach Hugging Face). bekko takes no prefixes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LEAD_CHARS = 80


def page_text(title: str, first_passage: str) -> str:
    """The description of a page: its title and the start of its first passage."""
    lead = first_passage[:LEAD_CHARS]
    return f"{title}: {lead}" if title else lead


def passage_text(doc: dict) -> str:
    return f"{doc['title']}: {doc['text']}" if doc.get("title") else doc["text"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True, help="sentence-transformers model dir or name")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-seq", type=int, default=256)
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = args.max_seq
    args.out.mkdir(parents=True, exist_ok=True)

    def encode(texts: list[str], name: str) -> None:
        """Encodes in blocks into a float16 file, so memory stays flat on large corpora."""
        dims = model.get_sentence_embedding_dimension()
        out = np.lib.format.open_memmap(args.out / f"{name}.npy", mode="w+", dtype=np.float16, shape=(len(texts), dims))
        for start in range(0, len(texts), 20000):
            block = model.encode(texts[start : start + 20000], batch_size=args.batch, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True)
            out[start : start + len(block)] = block.astype(np.float16)
            print(f"{name}: {start + len(block)}/{len(texts)}", flush=True)
        out.flush()
        del out

    passages: list[str] = []
    pages: list[dict] = []
    for index, line in enumerate((args.data / "corpus.jsonl").open(encoding="utf-8")):
        doc = json.loads(line)
        passages.append(passage_text(doc))
        page = doc["_id"].split("#", 1)[0]
        if not pages or pages[-1]["page"] != page:
            pages.append({"page": page, "title": doc.get("title", ""), "start": index, "end": index + 1,
                          "text": page_text(doc.get("title", ""), doc["text"])})
        else:
            pages[-1]["end"] = index + 1
    with (args.out / "pages.jsonl").open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(page, ensure_ascii=False) + "\n")

    queries = [json.loads(line) for line in (args.data / "queries.jsonl").open(encoding="utf-8")]
    with (args.out / "queries.jsonl").open("w", encoding="utf-8") as f:
        for query in queries:
            f.write(json.dumps({"_id": query["_id"], "text": query["text"]}, ensure_ascii=False) + "\n")

    encode([q["text"] for q in queries], "queries")
    encode([p["text"] for p in pages], "pages")
    encode(passages, "passages")


if __name__ == "__main__":
    main()
