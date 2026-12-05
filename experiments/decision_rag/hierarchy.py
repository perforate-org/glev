#!/usr/bin/env python3
"""Group pages into clusters: the top level of the navigation tree.

Spherical k-means over the page vectors (embed.py), like the paper's k-means over Wikipedia page
titles and first sentences, and like the partitions of Gleaph's vector index (ADR 0078). A
cluster's description is the titles of the pages nearest its centroid, so no language model
writes it and a database could build it on its own.

Writes `clusters.npy` (float32 centroids) and `clusters.jsonl` (member page indices and the
description) under `--emb`. Needs numpy only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def kmeans(x: np.ndarray, k: int, iterations: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centroids = x[rng.choice(len(x), size=k, replace=False)].copy()
    assign = np.zeros(len(x), dtype=np.int64)
    for _ in range(iterations):
        for start in range(0, len(x), 8192):
            assign[start : start + 8192] = np.argmax(x[start : start + 8192] @ centroids.T, axis=1)
        sums = np.zeros_like(centroids)
        np.add.at(sums, assign, x)
        counts = np.bincount(assign, minlength=k)
        empty = counts == 0
        if empty.any():
            sums[empty] = x[rng.choice(len(x), size=int(empty.sum()), replace=False)]
        centroids = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-9)
    return centroids, assign


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--emb", type=Path, required=True, help="embed.py output dir")
    parser.add_argument("--clusters", type=int, default=800)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--titles", type=int, default=8, help="titles in a cluster description")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    pages = [json.loads(line) for line in (args.emb / "pages.jsonl").open(encoding="utf-8")]
    x = np.load(args.emb / "pages.npy").astype(np.float32)
    centroids, assign = kmeans(x, args.clusters, args.iterations, args.seed)
    np.save(args.emb / "clusters.npy", centroids.astype(np.float32))
    with (args.emb / "clusters.jsonl").open("w", encoding="utf-8") as f:
        for c in range(args.clusters):
            members = np.flatnonzero(assign == c)
            if len(members) == 0:
                f.write(json.dumps({"cluster": c, "pages": [], "text": ""}) + "\n")
                continue
            order = members[np.argsort(-(x[members] @ centroids[c]))]
            titles = []
            for i in order:
                title = pages[i]["title"] or pages[i]["text"][:20]
                if title not in titles:
                    titles.append(title)
                if len(titles) == args.titles:
                    break
            f.write(json.dumps({"cluster": c, "pages": order.tolist(), "text": "; ".join(titles)}, ensure_ascii=False) + "\n")
    sizes = np.bincount(assign, minlength=args.clusters)
    print(json.dumps({"clusters": args.clusters, "pages": len(pages), "size_min": int(sizes.min()),
                      "size_median": float(np.median(sizes)), "size_max": int(sizes.max())}))


if __name__ == "__main__":
    main()
