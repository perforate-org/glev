#!/usr/bin/env python3
"""Complete the pages of a MIRACL evaluation subset so a page -> passage hierarchy is honest.

concorde's MIRACL subsets (`concorde-eval` datasets, `fetch_datasets.py`) keep every judged
passage plus random others, so most pages there have one passage and the pages with many passages
are the judged ones. Navigating such a tree would leak the judgements. This script keeps the same
pages and queries but restores every passage of each page from the full MIRACL corpus shards, so
every page is whole whether it was judged or not.

Reads the subset directory (corpus.jsonl, queries.jsonl, qrels/test.tsv) and the cached corpus
shards (`*miracl-corpus-v1.0-LANG_docs-N.jsonl.gz`), writes the same BEIR layout to `--out` with
passages ordered by page, then by passage number.

`--split` handles corpora of whole documents judged as a whole (MLDR): each document becomes a
page, cut into passages at paragraph breaks (at least `--min-chars`, at most `--max-chars`), ids
`DOC#k`. The qrels keep the document ids, so run.py scores them with `--level page`. Standard
library only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path


def page_of(docid: str) -> str:
    return docid.split("#", 1)[0]


def passage_number(docid: str) -> int:
    _, _, number = docid.partition("#")
    return int(number) if number.isdigit() else 0


def split_document(text: str, min_chars: int, max_chars: int) -> list[str]:
    """Paragraph-sized passages: short paragraphs are joined, long ones cut."""
    out: list[str] = []
    current = ""
    for paragraph in (p.strip() for p in text.split("\n")):
        if not paragraph:
            continue
        while len(paragraph) > max_chars:
            if current:
                out.append(current)
                current = ""
            out.append(paragraph[:max_chars])
            paragraph = paragraph[max_chars:]
        current = f"{current}\n{paragraph}" if current else paragraph
        if len(current) >= min_chars:
            out.append(current)
            current = ""
    if current:
        out.append(current)
    return out


def split_corpus(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    pages = passages = 0
    with (args.subset / "corpus.jsonl").open(encoding="utf-8") as f, (args.out / "corpus.jsonl").open("w", encoding="utf-8") as out:
        for line in f:
            doc = json.loads(line)
            text = doc["text"]
            title = doc.get("title", "")
            first, _, _ = text.partition("\n")
            if not title and len(first.strip()) <= 100:
                title = first.strip()
            for k, passage in enumerate(split_document(text, args.min_chars, args.max_chars)):
                out.write(json.dumps({"_id": f"{doc['_id']}#{k}", "title": title, "text": passage}, ensure_ascii=False) + "\n")
                passages += 1
            pages += 1
    shutil.copy(args.subset / "queries.jsonl", args.out / "queries.jsonl")
    (args.out / "qrels").mkdir(exist_ok=True)
    shutil.copy(args.subset / "qrels" / "test.tsv", args.out / "qrels" / "test.tsv")
    meta = {"source": str(args.subset), "split": True, "pages": pages, "passages": passages,
            "min_chars": args.min_chars, "max_chars": args.max_chars}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", type=Path, required=True, help="concorde eval dataset dir, e.g. target/eval-datasets/miracl-ja")
    parser.add_argument("--shards", type=Path, help="directory holding the cached corpus shards")
    parser.add_argument("--lang")
    parser.add_argument("--split", action="store_true", help="split whole documents (MLDR) instead")
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.split:
        split_corpus(args)
        return
    if args.shards is None or args.lang is None:
        parser.error("--shards and --lang are required without --split")

    pages: set[str] = set()
    with (args.subset / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            pages.add(page_of(json.loads(line)["_id"]))

    shard_paths = sorted(
        args.shards.glob(f"*miracl-corpus-v1.0-{args.lang}_docs-*.jsonl.gz"),
        key=lambda p: int(p.name.rsplit("-", 1)[1].split(".")[0]),
    )
    if not shard_paths:
        raise SystemExit(f"no shards for {args.lang} in {args.shards}")

    kept: dict[str, list[tuple[int, dict]]] = {}
    for path in shard_paths:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                page = page_of(doc["docid"])
                if page in pages:
                    kept.setdefault(page, []).append(
                        (passage_number(doc["docid"]), {"_id": doc["docid"], "title": doc.get("title", ""), "text": doc["text"]})
                    )

    args.out.mkdir(parents=True, exist_ok=True)
    passages = 0
    with (args.out / "corpus.jsonl").open("w", encoding="utf-8") as out:
        for page in sorted(kept, key=lambda p: (len(p), p)):
            for _, doc in sorted(kept[page], key=lambda item: item[0]):
                out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                passages += 1
    shutil.copy(args.subset / "queries.jsonl", args.out / "queries.jsonl")
    (args.out / "qrels").mkdir(exist_ok=True)
    shutil.copy(args.subset / "qrels" / "test.tsv", args.out / "qrels" / "test.tsv")
    meta = {
        "source": str(args.subset),
        "lang": args.lang,
        "pages": len(kept),
        "pages_in_subset": len(pages),
        "passages": passages,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
