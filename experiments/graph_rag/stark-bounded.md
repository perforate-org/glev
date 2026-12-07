# STaRK: bounded PPR and schema-independent features (2026-12-06)

This note answers two questions about the graph stage in [stark-prime.md](stark-prime.md) and [stark-mag.md](stark-mag.md):

1. Can full-graph PPR be replaced by PPR on the seeds' 2-hop subgraph with only 5 iterations, which is closer to what one query call can afford?
2. How much of the gain is left when we keep only features that every graph has, with no edge-type or node-type features? We test a fixed formula, weights trained on the same graph, and weights trained on the other graph.

## Commands

The first stage is unchanged: BM25 and bekko-a8m (512 tokens), cc fusion with α 0.7, and 20 seeds taken from cc over all nodes. One run computes the first stage once and then both PPR scopes.

```
# Prime, Mac (MPS), 592 s
python experiments/graph_rag/stark_ppr.py --name prime --skb-root target/stark/skb --qa-dir target/stark/qa \
  --model target/bekko/model --device mps --cache target/stark/cache-prime --linear --ppr-scope full local \
  --save-generic 'target/stark/bounded/prime-{scope}-generic.json'

# MAG, Thunder A6000 (instance up 51 min, about $0.37), 2822 s
python stark_ppr.py --name mag ... --device cuda --batch 128 --linear --ppr-scope full local \
  --subsets text+graph+type text+generic --save-generic 'mag-{scope}-generic.json' --apply-generic 'prime-{scope}-generic.json'

# Prime with MAG's weights, Mac, 601 s
python experiments/graph_rag/stark_ppr.py --name prime ... --linear --ppr-scope full local --subsets text+generic \
  --apply-generic 'target/stark/mag2/mag-{scope}-generic.json'
```

- **full.** PPR over the whole graph: restart 0.15 and 20 iterations, as before.
- **local.** The same walk, restricted to the nodes within 2 hops of the query's seeds, with 5 iterations. Global degrees are kept, and mass that would leave the subgraph is dropped. For speed, the code masks the full-graph iteration, which gives the same vector as iterating on the extracted subgraph. This was checked on a random graph.
- **fixed.** minmax(cc) + γ·minmax(PPR) + β·[one hop from a seed]. γ and β come from a grid searched on val; there is no training.
- **text+generic.** A linear listwise scorer with:
  - bm25, dense and cc;
  - PPR, seed, log hop1, hop1>0, hop2 and log degree.

  It uses no edge-type or node-type features.
- **weights from X.** text+generic weights trained on graph X. They are applied to features standardized with the target graph's own training-set mean and variance, so no labels from the target are used.

Our MRR is computed over the top 100. The bootstrap compares MRR against cc on the same queries. Rows from earlier runs reproduce exactly: Prime full cc+ppr is 21.22 and text+graph+type is 27.20; MAG full is 44.38 and 49.47.

## Test MRR (Hit@1 in parentheses)

| method | Prime test | Prime human | MAG test | MAG human |
|---|---:|---:|---:|---:|
| cc | 21.29 (13.17) | 28.82 (22.45) | 38.39 (28.52) | 30.18 (25.00) |
| full: cc+ppr | 21.22 (11.82) γ 0.5 | 28.62 (21.43) | 44.38 (33.02) γ 5 | 40.02 (32.14) |
| local: cc+ppr | 21.21 (12.17) γ 0.3 | 29.35 (22.45) | 44.40 (33.13) γ 5 | 40.00 (32.14) |
| full: fixed | 22.44 (12.64) γ 0.2, β 0.3 | 30.23 (22.45) | 44.81 (33.40) γ 5, β 0.5 | 39.31 (30.95) |
| local: fixed | 22.42 (12.67) γ 0.2, β 0.3 | 30.17 (22.45) | 44.90 (33.58) γ 5, β 0.5 | 39.02 (30.95) |
| full: linear text+graph+type | 27.20 (16.07) | 31.93 (21.43) | 49.47 (38.31) | 43.51 (34.52) |
| local: linear text+graph+type | 27.16 (16.07) | 31.46 (21.43) | 49.06 (37.79) | 43.96 (35.71) |
| full: linear text+generic | 23.48 (12.82) | 31.48 (21.43) | 46.47 (34.56) | 42.26 (33.33) |
| local: linear text+generic | 23.49 (12.82) | 31.06 (21.43) | 46.01 (34.11) | 41.62 (32.14) |
| full: text+generic, weights from the other graph | 19.72 (10.60) from MAG | 24.28 (15.31) | 44.69 (33.51) from Prime | 42.96 (34.52) |
| local: text+generic, weights from the other graph | 18.86 (9.82) from MAG | 24.04 (15.31) | 44.73 (33.55) from Prime | 42.33 (33.33) |

Prime human has 98 questions and MAG human has 84, so their intervals are wide.

## MRR difference from cc (paired bootstrap, 95% CI)

| method | Prime test | Prime human | MAG test | MAG human |
|---|---|---|---|---|
| full: cc+ppr | −0.07 [−0.47, +0.32] | −0.20 [−1.62, +1.00] | +5.98 [+5.30, +6.66] | +9.84 [+5.21, +15.18] |
| local: cc+ppr | −0.09 [−0.40, +0.22] | +0.53 [+0.05, +1.22] | +6.01 [+5.33, +6.68] | +9.82 [+5.20, +15.16] |
| full: fixed | +1.15 [+0.75, +1.53] | +1.41 [+0.38, +2.48] | +6.42 [+5.71, +7.13] | +9.12 [+4.23, +14.60] |
| local: fixed | +1.13 [+0.74, +1.50] | +1.34 [+0.26, +2.44] | +6.51 [+5.79, +7.23] | +8.83 [+3.84, +14.32] |
| full: text+graph+type | +5.90 [+4.80, +6.98] | +3.11 [−0.76, +7.43] | +11.08 [+9.96, +12.24] | +13.33 [+6.66, +20.72] |
| local: text+graph+type | +5.87 [+4.78, +6.96] | +2.64 [−1.31, +6.92] | +10.67 [+9.53, +11.82] | +13.78 [+6.88, +21.31] |
| full: text+generic | +2.19 [+1.38, +2.95] | +2.65 [−1.22, +6.35] | +8.07 [+7.05, +9.15] | +12.08 [+5.28, +19.25] |
| local: text+generic | +2.20 [+1.37, +2.94] | +2.24 [−1.13, +5.64] | +7.62 [+6.60, +8.70] | +11.44 [+4.92, +18.29] |
| full: generic, other graph's weights | −1.57 [−2.73, −0.47] | −4.55 [−10.01, +0.86] | +6.30 [+5.37, +7.21] | +12.78 [+6.53, +19.36] |
| local: generic, other graph's weights | −2.43 [−3.61, −1.31] | −4.78 [−10.39, +0.64] | +6.33 [+5.43, +7.27] | +12.15 [+5.97, +18.71] |

## Size of the 2-hop subgraph per query

| graph | nodes: median / p90 / max | share of all nodes (median) | edge entries: median / p90 | share of all entries (median) |
|---|---|---:|---|---:|
| Prime (129,375 nodes, 16.2M directed entries) | 35,214 / 44,970 / 66,011 | 27% | 10.0M / 14.7M | 62% |
| MAG (1,872,968 nodes, 79.6M directed entries) | 703,926 / 732,607 / 1,140,582 | 38% | 31.7M / 42.4M | 40% |

Entries are counted with multiplicity: a duplicated edge counts twice. The MAG total is the multiplicity count from the push run; an earlier version of this note divided by the stored entry count (39.8M) and gave about 80%.

## Findings

1. **Five iterations on the 2-hop subgraph match full PPR.** On both graphs and all methods, local and full differ by no more than about ±0.5 MRR, well within the bootstrap noise. The number of iterations is not a problem.
2. **The 2-hop subgraph is not small.** Seeds reach hubs, such as diseases and genes in Prime, or fields of study and popular venues in MAG. The 2-hop neighborhood then covers 27–38% of the nodes and 40–62% of the edge entries, so "2 hops" alone does not bound the cost of one query. A real bound needs a budget, for example:
   - capping the degree of nodes that may expand;
   - keeping only the top-k frontier by mass at each hop;
   - a node or edge budget for the whole walk.
   Whether such a budget keeps the accuracy is the next experiment.
3. **A fixed formula with a seed-adjacency bonus is the safe default, but its scale depends on the graph.** It is significantly better than cc on all four sets, including Prime, where PPR alone did not help. However, the best γ is 0.2 on Prime and 5 on MAG (the edge of the grid). One preset for every graph would lose accuracy on one of them. γ (and β) should be a per-index setting, tuned on a few labelled queries, or normalized differently.
4. **Schema-independent trained weights keep part of the gain, about 40% on Prime test and 70% on MAG test.** text+generic gains +2.2 MRR on Prime test (text+graph+type gains +5.9) and +8.1 on MAG test (+11.1). Node and edge types matter more on Prime, which has 10 node types and 18 edge types.
5. **Weights do not transfer from MAG to Prime.** Prime's weights on MAG still give +6.3 on test and +12.8 on human, about the same as the fixed formula. MAG's weights on Prime fall below cc (−1.6 to −2.4 on test). MAG's weights give cc a negative weight and lean on PPR and hop2, which suits citation graphs only. A model trained once and shipped for every graph is risky. Of the options tested, the fixed formula with per-graph γ and β worked on both graphs.

## Implications for Gleaph

- The walk only needs about 5 iterations. Bounding it needs a node or edge budget, not just a hop limit.
- Default: cc + γ·PPR + β·adjacent. γ and β are index options that can be tuned from a handful of labelled queries.
- Trained scorers should stay per graph. Use generic features where there are few labels, and add type features when the graph's labels are available.

## Follow-up: PPR with a work budget (forward push), Prime only

The 2-hop subgraph is too large to serve as a cost bound, so this follow-up tries forward push (Andersen, Chung and Lang 2006) instead (`--ppr-scope push:<eps>`):

- A node pushes its residual to its neighbours while the residual is above ε × its degree.
- Each query then visits at most about 1 / (0.15 ε) edges, however large the graph is.
- Rounds are synchronous, with at most 30 of them. Once ε is small enough, the result matches full PPR; a test on a random graph confirmed this.
- Cost is counted per query as the nodes touched, and as the edge entries visited: the degrees of the pushing nodes, summed over rounds.

Run on the Mac (2688 s, CPU), with the same first stage and splits:

```
python experiments/graph_rag/stark_ppr.py --name prime ... --linear --ppr-scope full push:1e-3 push:1e-4 push:1e-5 push:1e-6 \
  --push-rounds 30 --subsets text+graph+type text+generic
```

| PPR | nodes touched (median / p90) | edges visited (median / p90) | fixed: test MRR (Δ vs cc) | text+generic: test | text+graph+type: test | text+graph+type: human |
|---|---|---|---|---|---|---|
| full (20 iterations) | 129,375 (all) | 16.2M × 20 | 22.44 (+1.15) | 23.48 (+2.19) | 27.20 (+5.90) | 31.93 (+3.11) |
| push ε 1e-3 | 86 / 146 | 230 / 532 | 22.31 (+1.02), γ 0 | 23.29 (+2.00) | 24.72 (+3.43) | 31.05 (+2.23) |
| push ε 1e-4 | 732 / 998 | 3,328 / 4,802 | 22.61 (+1.32), γ 0 | 24.35 (+3.06) | 26.69 (+5.39) | 32.02 (+3.20) |
| push ε 1e-5 | 3,769 / 5,369 | 24,435 / 37,028 | 22.52 (+1.23), γ 0.2 | 24.37 (+3.07) | 27.55 (+6.26) | 32.47 (+3.65) |
| push ε 1e-6 | 17,685 / 24,399 | 200,109 / 382,793 | 22.59 (+1.30), γ 0.2 | 24.39 (+3.10) | 27.94 (+6.64) | 33.15 (+4.33) |

The CIs are as in the full log, and all test deltas in the table are significant. Human deltas for the linear scorers are significant only at ε 1e-5 (+3.65 [+0.28, +7.42]) and 1e-6 (+4.33 [+0.53, +8.48]). cc+ppr without the adjacency bonus stays at cc level for every ε, as it did with full PPR.

- **A budget does not cost accuracy on Prime; it slightly helps.** With ε 1e-5, a query touches about 3% of the nodes and visits about 24 thousand edge entries, roughly 0.15% of one full-graph pass. Every method then matches or beats full PPR: text+graph+type gains +6.26 against +5.90, and text+generic +3.07 against +2.19. A truncated walk stays closer to the seeds, and on Prime that seems to be what helps.
- **Even ε 1e-4 is enough for the defaults.** It touches about 700 nodes and visits about 3 thousand edges. At this ε the fixed formula picks γ 0, so the seed-adjacency bonus does all the work: +1.32 against +1.15 with full PPR. The PPR score starts to matter for the trained scorers only from ε 1e-5.
- **MAG has not been measured with push yet.** It needs an A6000 run, and its best γ was at the edge of the grid. Whether the same ε holds on a citation graph with large hubs is the open question.

For Gleaph, this suggests a graph stage made of forward push with a per-query budget (ε, or equivalently a cap on edge visits; about 1e-5 here) plus the seed-adjacency bonus, which is cheap enough for one query call.

## Follow-up: forward push on MAG

The MAG run used Thunder A6000. The instance was up 55 min, about $0.40. The script ran for 3055 s with `--ppr-scope push:1e-4 push:1e-5 --push-rounds 20`, with the same first stage, the same splits and 3000 training queries. Full PPR was not rerun; its rows come from the run above, whose first stage is identical. Push rounds are capped at 20 here and at 30 on Prime.

| PPR | nodes touched (median / p90) | edges visited (median / p90) | fixed: test MRR (Δ vs cc) | fixed: human | text+generic: test | text+graph+type: test | text+graph+type: human |
|---|---|---|---|---|---|---|---|
| full (20 iterations) | 1,872,968 (all) | 79.6M × 20 | 44.81 (+6.42), γ 5, β 0.5 | 39.31 (+9.12) | 46.47 (+8.07) | 49.47 (+11.08) | 43.51 (+13.33) |
| push ε 1e-4 | 634 / 959 | 2,320 / 3,272 | 43.99 (+5.59), γ 3, β 0.5 | 37.72 (+7.54) | 44.22 (+5.83) | 46.71 (+8.32) | 41.82 (+11.63) |
| push ε 1e-5 | 4,964 / 6,993 | 25,032 / 34,327 | 44.73 (+6.33), γ 5, β 0.5 | 39.36 (+9.18) | 46.20 (+7.81) | 49.53 (+11.14) | 42.54 (+12.36) |

Hit@1 on test:
- cc: 28.52.
- Full PPR: fixed 33.40, text+graph+type 38.31.
- ε 1e-5: fixed 33.51, text+graph+type 38.24.
- ε 1e-4: fixed 32.87, text+graph+type 35.76.

All deltas in the table are significant, on human as well as on test. Examples of the 95% CIs:
- ε 1e-5, fixed, human: +9.18 [+4.32, +14.65].
- ε 1e-4, text+generic, human: +10.01 [+3.29, +16.89].

- **ε 1e-5 matches full PPR on MAG as well.** Each query touches about 5 thousand of the 1.9 million nodes and visits about 25 thousand edge entries, about 0.03% of one full-graph pass. Every method is within 1 MRR of full PPR: fixed 44.73 vs 44.81, text+graph+type 49.53 vs 49.47.
- **ε 1e-4 is about 10 times cheaper, but it loses accuracy on MAG.** Here it touches about 600 nodes and visits about 2 thousand edges. MRR drops by 0.8 (fixed) to 2.8 (text+graph+type). On Prime it lost nothing.
- **The per-query cost hardly depends on the graph.** With ε 1e-5, a query visits about 24 thousand edge entries on Prime (129 thousand nodes) and about 25 thousand on MAG (1.9 million nodes). This is what the 1 / (0.15 ε) bound predicts.

**Conclusion for both graphs:** forward push with ε about 1e-5, which is a budget of about 25–35 thousand edge visits per query, keeps the accuracy of full PPR. γ and β still differ by graph: 0.2 and 0.3 on Prime, 5 and 0.5 on MAG.

## Follow-up: how many labelled queries tuning γ and β needs (Prime, push ε 1e-5)

This was measured on the Mac with no billing, in 310 s:

```
python experiments/graph_rag/stark_ppr.py --name prime ... --ppr-scope push:1e-5 --push-rounds 30 --tune-curve
```

The procedure:
- Draw n val queries at random, 300 times.
- On each draw, pick the (γ, β) on the grid with the best MRR over those n queries. Ties go to the smaller γ, then the smaller β.
- Score the pick on test, using all 2801 queries.

Test MRR for reference:
- cc: 21.29.
- Tuned on all 2241 val queries: 22.52.
- Best grid point on test: 22.70.

| labelled queries | mean | p10 | p90 | draws below cc | most picked (γ, β) |
|---:|---:|---:|---:|---:|---|
| 5 | 22.03 | 20.93 | 22.66 | 14% | (0.0, 0.5) 21% |
| 10 | 22.11 | 21.17 | 22.66 | 13% | (0.0, 0.5) 15% |
| 20 | 22.19 | 21.39 | 22.66 | 8% | (0.0, 0.5) 10% |
| 50 | 22.20 | 21.39 | 22.66 | 6% | (0.7, 0.5) 8% |
| 100 | 22.25 | 21.55 | 22.66 | 4% | (0.0, 0.3) 8% |
| 200 | 22.29 | 21.64 | 22.66 | 2% | (0.2, 0.3) 11% |
| 500 | 22.46 | 22.13 | 22.70 | 0% | (0.2, 0.3) 25% |

| untuned preset (γ, β) | test MRR |
|---|---:|
| (0, 0) = cc | 21.29 |
| (0, 0.3) | 22.61 |
| (0.2, 0.3) | 22.52 |
| (0.5, 0.3) | 22.18 |
| (1, 0.3) | 21.77 |
| (1, 0.5) | 22.34 |
| (2, 0.5) | 21.73 |
| (5, 0.5) = MAG's best | 20.93 |

- **On Prime, an untuned preset is as good as tuning on 500 labels.** Both (0, 0.3) and (0.2, 0.3) are already at 22.5–22.6. Tuning on 5–20 labels gives 22.0–22.2 on average, and 8–14% of draws end below cc. The surface is flat: the whole grid spans about 1.8 MRR. A few labels are mostly noise here.
- **The preset must not come from MAG.** MAG's best, (5, 0.5), falls below cc on Prime (20.93). Going the other way, Prime's γ 0.2 would cost MAG about 4 val MRR without β (39.25 against 43.59 at γ 5 with push ε 1e-5).
- **What this means for `gleaph search tune`:** with fewer than about 100–200 labelled queries, it should keep a conservative default unless the gain on the labels is clear, for example a bootstrap interval above zero. The adjacency bonus β about 0.3–0.5 is safe on both graphs. γ is the graph-dependent part.
- **MAG's curve is not measured yet.** It is the graph where γ matters, and measuring it needs a GPU run. This run fixes only the Prime side.
