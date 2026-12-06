# STaRK-Prime: text search + graph, no LLM (2026-12-06)

Command (Mac, MPS, bekko-a8m 512 tokens):

```
python experiments/graph_rag/stark_ppr.py --name prime --skb-root target/stark/skb --qa-dir target/stark/qa --model target/bekko/model --device mps --cache target/stark/cache-prime --linear
```

Wall time 766 s (doc export, BM25 and embedding cached from an earlier run; embedding all 129,375 nodes took about 3.5 min). Linear scorer trained on 3,000 random train queries.

STaRK-prime: 129375 nodes, 129375 candidates; alpha 0.7, seeds 20, restart 0.15, iters 20; queries val 2241, test 2801, human 98, train 3000

| method | set | Hit@1 | Hit@5 | Recall@20 | MRR |
|---|---|---:|---:|---:|---:|
| bm25 | test | 12.75 | 27.92 | 31.25 | 19.83 |
| bm25 | human | 22.45 | 41.84 | 42.32 | 30.37 |
| bm25 | val | 13.21 | 27.18 | 31.34 | 19.94 |
| dense | test | 11.92 | 27.70 | 31.07 | 19.22 |
| dense | human | 19.39 | 31.63 | 32.41 | 25.34 |
| dense | val | 10.93 | 26.19 | 30.79 | 18.30 |
| cc | test | 13.17 | 30.49 | 34.29 | 21.29 |
| cc | human | 22.45 | 34.69 | 40.02 | 28.82 |
| cc | val | 12.54 | 29.59 | 34.82 | 20.86 |
| cc+ppr (gamma 0.5) | test | 11.82 | 31.92 | 36.76 | 21.22 |
| cc+ppr (gamma 0.5) | human | 21.43 | 34.69 | 40.13 | 28.62 |
| cc+ppr (gamma 0.5) | val | 12.36 | 30.48 | 36.49 | 21.07 |
| linear text+graph+type (l2 0.0001, 1 ep) | test | 16.07 | 40.74 | 47.46 | 27.20 |
| linear text+graph+type (l2 0.0001, 1 ep) | human | 21.43 | 42.86 | 46.84 | 31.93 |
| linear text+graph+type (l2 0.0001, 1 ep) | val | 15.89 | 39.00 | 46.10 | 26.40 |
| linear text+graph (l2 0.0, 1 ep) | test | 15.85 | 38.70 | 44.72 | 26.45 |
| linear text+graph (l2 0.0, 1 ep) | human | 21.43 | 41.84 | 44.38 | 31.07 |
| linear text+graph (l2 0.0, 1 ep) | val | 15.35 | 36.81 | 43.36 | 25.39 |
| linear text+type (l2 0.0, 3 ep) | test | 13.82 | 32.56 | 37.43 | 22.54 |
| linear text+type (l2 0.0, 3 ep) | human | 26.53 | 39.80 | 42.93 | 32.81 |
| linear text+type (l2 0.0, 3 ep) | val | 14.41 | 32.71 | 38.02 | 22.99 |

MRR vs cc, paired bootstrap (mean diff [95% CI]):

- linear text+graph+type (l2 0.0001, 1 ep), test: +5.90 [+4.80, +6.98]
- linear text+graph+type (l2 0.0001, 1 ep), human: +3.11 [-0.76, +7.43]
- linear text+graph (l2 0.0, 1 ep), test: +5.16 [+4.12, +6.18]
- linear text+graph (l2 0.0, 1 ep), human: +2.24 [-1.82, +6.62]
- linear text+type (l2 0.0, 3 ep), test: +1.25 [+0.60, +1.86]
- linear text+type (l2 0.0, 3 ep), human: +3.99 [+1.38, +7.08]

val MRR by gamma: 0.0: 20.86, 0.05: 20.88, 0.1: 20.81, 0.2: 21.02, 0.3: 21.07, 0.5: 21.07, 0.7: 20.81, 1.0: 20.59, 1.5: 20.56, 2.0: 20.41

## STaRK paper baselines on Prime (arXiv 2404.13207 v3, Tables 6 and 7)

| method | set | Hit@1 | Hit@5 | Recall@20 | MRR |
|---|---|---:|---:|---:|---:|
| BM25 | test | 12.75 | 27.92 | 31.25 | 19.84 |
| ada-002 | test | 12.63 | 31.49 | 36.00 | 21.41 |
| multi-ada-002 | test | 15.10 | 33.56 | 38.05 | 23.49 |
| GritLM-7b | test | 15.57 | 33.42 | 39.09 | 24.11 |
| QAGNN (roberta) | test | 8.85 | 21.35 | 29.63 | 14.73 |
| GPT4 reranker (10% of test) | test | 18.28 | 37.28 | 34.05 | 26.55 |
| BM25 | human | 22.45 | 41.84 | 42.32 | 30.37 |
| multi-ada-002 | human | 24.49 | 39.80 | 47.21 | 32.98 |
| GritLM-7b | human | 25.51 | 41.84 | 48.10 | 34.28 |
| Claude3 reranker | human | 28.57 | 46.94 | 41.61 | 36.32 |

## Notes

- Our MRR is over each method's top 100 (STaRK's ranks every candidate); the difference only
  affects queries whose first answer ranks below 100.
- The synthetic STaRK queries were generated from relational templates (an answer node and its
  neighbours), so features that look at a node's edges to the text-matched seeds fit how they were
  made; the 98 human-written queries are the fairer check, and there the graph features' gain is
  not significant.
- The linear scorer trains noisily (Adam, lr 0.05, per-query steps): 3 epochs scored below 1 on
  val for the feature sets with graph features. Not tuned further.
