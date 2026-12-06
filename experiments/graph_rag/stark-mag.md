# STaRK-MAG: text search + graph, no LLM (2026-12-06)

Run once on a Thunder A6000 (8 vCPU, 64 GB), bekko-a8m on CUDA, 512 tokens:

```
python experiments/graph_rag/stark_ppr.py --name mag --skb-root skb --qa-dir qa --model model --device cuda --batch 128 --query-batch 256 --cache cache-mag --linear
```

Script wall time 2,271 s (docs for all 1,872,968 nodes about 4 min, embedding about 13 min, then the four query sets). Instance up 11:30-12:13 UTC (about 42 min, about $0.30). Linear scorer trained on 3,000 random train queries. The candidates are the 700,244 papers; the PPR seeds come from every node's text (authors, institutions, fields of study as well).

STaRK-mag: 1872968 nodes, 700244 candidates; alpha 0.7, seeds 20, restart 0.15, iters 20; queries val 2665, test 2665, human 84, train 3000

| method | set | Hit@1 | Hit@5 | Recall@20 | MRR |
|---|---|---:|---:|---:|---:|
| bm25 | test | 25.63 | 44.20 | 44.45 | 34.35 |
| bm25 | human | 33.33 | 39.29 | 32.27 | 36.87 |
| bm25 | val | 24.80 | 43.60 | 43.35 | 33.66 |
| dense | test | 23.94 | 44.99 | 44.91 | 33.75 |
| dense | human | 16.67 | 30.95 | 24.65 | 23.14 |
| dense | val | 24.02 | 44.20 | 44.49 | 33.58 |
| cc | test | 28.52 | 49.46 | 48.99 | 38.39 |
| cc | human | 25.00 | 38.10 | 29.93 | 30.18 |
| cc | val | 27.77 | 49.19 | 47.73 | 37.71 |
| cc+ppr (gamma 5.0) | test | 33.02 | 56.62 | 61.34 | 44.38 |
| cc+ppr (gamma 5.0) | human | 32.14 | 48.81 | 40.93 | 40.02 |
| cc+ppr (gamma 5.0) | val | 32.91 | 55.01 | 60.88 | 43.68 |
| linear text+graph+type (l2 0.0, 3 ep) | test | 38.31 | 63.04 | 63.76 | 49.47 |
| linear text+graph+type (l2 0.0, 3 ep) | human | 34.52 | 54.76 | 51.63 | 43.51 |
| linear text+graph+type (l2 0.0, 3 ep) | val | 36.77 | 60.71 | 62.71 | 47.68 |
| linear text+graph (l2 0.0, 3 ep) | test | 37.97 | 61.84 | 63.81 | 48.84 |
| linear text+graph (l2 0.0, 3 ep) | human | 34.52 | 55.95 | 51.59 | 43.98 |
| linear text+graph (l2 0.0, 3 ep) | val | 36.29 | 59.59 | 62.43 | 47.02 |
| linear text+type (l2 0.0, 1 ep) | test | 31.33 | 52.87 | 51.66 | 41.49 |
| linear text+type (l2 0.0, 1 ep) | human | 35.71 | 44.05 | 35.07 | 40.41 |
| linear text+type (l2 0.0, 1 ep) | val | 30.88 | 51.97 | 51.14 | 40.78 |

MRR vs cc, paired bootstrap (mean diff [95% CI]):

- linear text+graph+type (l2 0.0, 3 ep), test: +11.08 [+9.96, +12.24]
- linear text+graph+type (l2 0.0, 3 ep), human: +13.33 [+6.66, +20.72]
- linear text+graph (l2 0.0, 3 ep), test: +10.45 [+9.34, +11.60]
- linear text+graph (l2 0.0, 3 ep), human: +13.79 [+7.06, +21.10]
- linear text+type (l2 0.0, 1 ep), test: +3.10 [+2.59, +3.61]
- linear text+type (l2 0.0, 1 ep), human: +10.22 [+5.17, +15.61]

val MRR by gamma: 0.0: 37.71, 0.05: 38.09, 0.1: 38.50, 0.2: 39.28, 0.3: 39.93, 0.5: 40.92, 0.7: 41.57, 1.0: 42.20, 1.5: 42.87, 2.0: 43.15, 3.0: 43.40, 5.0: 43.68

## STaRK paper baselines on MAG (arXiv 2404.13207 v3, Tables 6 and 7)

| method | set | Hit@1 | Hit@5 | Recall@20 | MRR |
|---|---|---:|---:|---:|---:|
| BM25 | test | 25.85 | 45.25 | 45.69 | 34.91 |
| ada-002 | test | 29.08 | 49.61 | 48.36 | 38.62 |
| voyage-l2-instruct | test | 30.06 | 50.58 | 50.49 | 39.66 |
| GritLM-7b | test | 37.90 | 56.74 | 46.40 | 47.25 |
| multi-ada-002 | test | 25.92 | 50.43 | 50.80 | 36.94 |
| QAGNN (roberta) | test | 12.88 | 39.01 | 46.97 | 29.12 |
| GPT4 reranker (10% of test) | test | 40.90 | 58.18 | 48.60 | 49.00 |
| BM25 | human | 32.14 | 41.67 | 32.46 | 37.42 |
| GritLM-7b | human | 34.52 | 44.04 | 34.57 | 38.72 |
| Claude3 reranker | human | 38.10 | 45.24 | 35.95 | 42.00 |
| GPT4 reranker | human | 36.90 | 46.43 | 35.95 | 40.65 |

## Notes

- Unlike Prime, PPR alone helps here (val MRR 37.7 -> 43.7) and keeps rising to the largest
  gamma tried (5.0), so the best weight may be larger still.
- The graph features help on the human-written queries too (+13.8 MRR over cc with text+graph,
  CI [+7.1, +21.1]); on Prime they did not.
- Our MRR is over each method's top 100 (STaRK's ranks every candidate).
