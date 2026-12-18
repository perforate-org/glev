# DecisionRAG prototype (offline)

A first, offline measurement of DecisionRAG (arXiv 2610.35868: a decision model walks a
hierarchy, judging the candidates of each level together in one context) on data Gleaph and
Oleaph search. Nothing here ships; the numbers decide what Gleaph (inside one query call) and
Oleaph (with a stronger model) should build.

The question is split in two, because Gleaph cannot afford one of the two parts:

- **Reading candidates together** needs a cross-encoder over ~50 candidates per level. bekko-a8m
  costs about 3.2 billion instructions per layer at 512 tokens, so this does not fit the 5
  billion budget of a composite query. `judge-flat` measures it without a tree.
- **Walking the tree** can be done with vectors alone (precomputed cluster, page and passage
  vectors and one query embedding). `dense-tree` measures it without a judge.

`judge-tree` and `judge-tree+rrf` do both, the latter with the hybrid (RRF) top 20 mixed into
the passage level as the paper does with dense candidates.

## Data

MIRACL-ja from concorde's evaluation sets. concorde keeps every judged passage plus random others,
so most pages there have one passage and the many-passage pages are the judged ones; a tree over
that would leak the judgements. `build_pages.py` keeps the same pages and queries and restores
every passage of each page from the full corpus shards.

Tree: clusters (spherical k-means over page vectors, described by the titles nearest the
centroid; the same shape as the partitions of Gleaph's vector index) -> pages (title and the
start of the first passage) -> passages.

## Run (on the Mac: the judge and the embedding model need Hugging Face)

```sh
D=target/decision_rag
python3 -I experiments/decision_rag/build_pages.py --lang ja \
  --subset ../concorde/target/eval-datasets/miracl-ja \
  --shards ../concorde/target/eval-datasets/.cache --out $D/data/miracl-ja-pages
python3 experiments/decision_rag/embed.py --data $D/data/miracl-ja-pages \
  --model target/bekko/model --device mps --out $D/emb/miracl-ja-pages
python3 experiments/decision_rag/hierarchy.py --emb $D/emb/miracl-ja-pages --clusters 800
# BM25 with Gleaph's default analyzer (top 100 per query), from the concorde checkout:
cargo run --release -p concorde-eval -- --scoring rank-bm25 --analyzer words --language ja \
  --trec ../glev/$D/bm25 ../glev/$D/data/miracl-ja-pages
# The judge (Clef reads all questions of a request jointly; the prompt must fit -ub):
llama-server -hf <clef gguf> --port 8080 -c 16384 -b 16384 -ub 16384
python3 experiments/decision_rag/run.py --data $D/data/miracl-ja-pages --emb $D/emb/miracl-ja-pages \
  --bm25 "$D/bm25/miracl-ja-pages.concorde_words_rank-bm25(k1=1.2,b=0.75).trec" \
  --strategies bm25,dense,rrf,dense-tree,judge-flat,judge-tree,judge-tree+rrf \
  --queries 200 --cache $D/judge-cache.jsonl --out $D/rows.jsonl
```

`run.py` caches every judge request by its body, so an interrupted run resumes and strategies
that share a level do not pay for it twice (the per-query request counts still include cached
requests, so they show the real cost). Metrics: Hit@1, page Hit@1, R@10 and nDCG@10 over MIRACL's
graded judgements, judge requests, input tokens and seconds per query, and paired bootstrap 95%
intervals against `--versus` (RRF by default).

## E1: the tree's width and its descriptions (Oleaph)

The first runs kept 8 of 800 clusters (1%); the paper keeps about 15% and loses accuracy below 5%,
and our cluster descriptions were bare titles where the paper's are titles and first sentences.
E1 asks whether the tree beats judge-flat once those match, across widths × descriptions:

```sh
python3 experiments/decision_rag/hierarchy.py --emb $D/emb/miracl-ja-pages --clusters 800 \
  --describe lead --name clusters-lead           # titles stay in clusters.*
for name in clusters clusters-lead; do for w in 0.01 0.05 0.15 0.30; do
  python3 experiments/decision_rag/run.py ... --clusters-name $name --keep-fraction $w \
    --cluster-shortlist 300 --strategies rrf,judge-flat,judge-tree,judge-tree+rrf \
    --versus judge-flat --out $D/e1-$name-$w.jsonl
done; done
```

`--keep-fraction` keeps that share of all clusters; `--cluster-shortlist` is how many clusters
(dense top) the judge reads, at least the kept count. The tree passes if it beats judge-flat by
the paired bootstrap with at most 10 judge requests per query. A small trial (`--queries 30`)
on the Mac comes first, the full runs on a rented GPU after.

Result (`results-2026-12-17-e1.md`): no width or description passes. Width helps the tree
(titles 0.309 → 0.537 nDCG@10 from 1% to 30%) but it stays well below judge-flat (0.725);
judge-tree+rrf comes within 0.02–0.035 without ever beating it, at about 4× the requests.

## Parity with Oleaph's judge

Oleaph runs judge-flat in Rust (`oleaph-judge`). `export_flat.py` writes, for run.py's sampled
questions, the exact candidates judge-flat reads (the RRF top 50 with titles and whole texts)
and the relevant grades, one question per line; Oleaph's `parity` example judges them and
prints nDCG@10 before and after:

```sh
python3 experiments/decision_rag/export_flat.py --data $D/data/miracl-ja-pages \
  --emb $D/emb/miracl-ja-pages --bm25 "$D/bm25/miracl-ja-pages.concorde_words_rank-bm25(k1=1.2,b=0.75).trec" \
  --out $D/parity/miracl-ja-200.jsonl
# in an oleaph checkout:
cargo run --release -p oleaph-judge --example parity -- 127.0.0.1:8080 clef $D/parity/miracl-ja-200.jsonl
```

Result (`results-2026-12-18-parity.md`): 0.725 on MIRACL-ja's 200 questions, as run.py, once
Oleaph writes the questions in their numeric order (Clef's answers move with that order).

## Other datasets

MIRACL in another language: the same commands with `--lang fr` and the `miracl-fr` subset.

MLDR (whole Wikipedia articles judged as a whole): split each article into passages and score
pages, not passages. BM25 runs on the unsplit subset, so it ranks whole documents as Gleaph does.

```sh
python3 -I experiments/decision_rag/build_pages.py --split \
  --subset ../concorde/target/eval-datasets/mldr-en --out $D/data/mldr-en-pages
# embed.py and hierarchy.py as above
cargo run --release -p concorde-eval -- --scoring rank-bm25 --analyzer words --language en \
  --trec ../glev/$D/bm25 ../concorde/target/eval-datasets/mldr-en
python3 experiments/decision_rag/run.py --level page --passage-chars 300 ...
```

`run.py` also reports, for the tree strategies, the share of queries whose relevant page is still
present after each level (cluster shortlist, kept clusters, page shortlist, kept pages).
