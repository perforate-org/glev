# General routing benchmark (Gleaph-aware Glev, slice 2)

This directory is the input contract and benchmark for a **schema/catalog-conditioned** Glev
router: a model that reads a graph's operation catalog and schema and routes a question to one of
*that graph's* operations, instead of scoring a deployment-wide fixed intent list.

Slice 1 defined the `RoutingContext` and the lexical control. Slice 2 adds **unseen question
wording** to the held-out split and a feature-based schema-conditioned reranker as the falsification
arm before any neural encoder change. This slice does **not** change the model, the pack, the
canister, or Gleaph.

## Contract

`context.py` defines a versioned `RoutingContext`:

```
RoutingContext
├── graph          # labels, properties, edges (the graph-type summary)
├── operations[]   # id, description, typed parameters, result shape
└── abstain_option # default "none-of-these"
```

The operation cards are the same information a graph administrator writes for a prepared query:
name, description, typed parameters and result columns. The model will eventually see this
context; retrieval baselines see the rendered card text (`operation_text`) and schema text
(`schema_text`).

Validation is fail-closed: unknown property/parameter types, unknown edge endpoints, duplicate
operation ids, duplicate parameter names, an empty catalog, and an abstain id that collides with an
operation are all rejected.

## Benchmark

`generate.py` creates one example per generated question:

```json
{
  "domain": "movies",
  "split": "train",
  "context": {"schema_version": 1, "graph": {...}, "operations": [...], "abstain_option": "none-of-these"},
  "question": "Which films came out between 1990 and 1994 in the science fiction category?",
  "expected_op": "films-by-year-and-category",
  "slots": {"year_from": 1990, "year_to": 1994, "category": "science fiction"},
  "oos": false
}
```

Eight domain families have distinct labels, properties, relations and operation cards
(bibliographic, movies, commerce, biology, social, organization, legal, travel). Five domains are
**train**, one is **dev**, two are **test**; splits are by domain, never by example, so the test
split measures retrieval on graph schemas the model never saw.

Question wording is held out as a second dimension: every operation has three template variants,
train uses variant 0, dev variant 1 and test variant 2. The test split therefore combines an unseen
schema with unseen phrasing. `template_variant` is recorded on each example.

Each domain has six operation shapes: range/category filter, text search, similar-item search,
shared connection, relation reach, and access-constrained search, plus out-of-scope questions.

## Baselines and schema-conditioned reranker

```sh
python3 generate.py --seed 7 --out data/examples.jsonl
python3 evaluate.py --seed 7 --out data/report.json
python3 reranker.py --seed 7 --out data/reranker-report.json
```

`evaluate.py` is the lexical control: idf-weighted token overlap between the question and the
rendered operation card, with an abstain threshold tuned on dev.

`features.py` builds 21 named features from `(question, context, operation card)`: lexical overlap,
card shape, parameter-name/type cues, schema-label overlap and question-cue interactions. The
schema-free ablation keeps only bias, lexical, description/id overlap, lengths and numeric cues.
`reranker.py` trains a softmax conditional-logit model by gradient descent on the train domains only
(fixed seed, L2); it does not special-case generated domain or operation names.

Measured with seed 7 (424 examples; 96 in-domain test examples; 10 test OOS; legal + travel held
out, template variant 2):

| Arm | test top-1 | test top-5 | test MRR | coverage | OOS abstain |
| --- | ---: | ---: | ---: | ---: | ---: |
| lexical (idf) | 52.1% | 83.3% | 0.639 | 83.3% | 100% |
| schema-free feature reranker | 35.4% | 100% | 0.611 | 66.7% | 100% |
| **schema-conditioned reranker** | **100%** | **100%** | **1.000** | 66.7% | **100%** |
| random control (test top-1) | 12.5% | — | — | — | — |

The schema-conditioned reranker is 100% top-1 on both held-out domains. This is a **synthetic
ceiling, not evidence of real-world generalization**: the generator's cue words (`between`,
`similar`, `both`, `reachable`, `about`, `read`, …) are exactly the generic cues the feature set is
allowed to use. The useful result is the gap: without parameter/schema features the same model
collapses to 35.4%, below the lexical control, and its failures are the expected structural ones
(see `data/reranker-report.json`). A real-user paraphrase gate remains mandatory before trusting
the number.

## Real-paraphrase gate (slice 2b)

`real_paraphrase.jsonl` is a hand-authored, template-independent gate: 88 questions across four
domains (legal, travel, organization, movies), mixed Japanese/English, with 16 OOS questions. It is
never used for training or threshold tuning. Organization/movies calibrate the real abstain
threshold; legal/travel are the untouched real test domains.

```sh
python3 gate.py --seed 7 --out data/gate-report.json
```

| Arm | real test top-1 | top-5 | coverage | selective accuracy | OOS abstain |
| --- | ---: | ---: | ---: | ---: | ---: |
| lexical | 36.1% | 88.9% | 33.3% | 66.7% | 100% |
| schema-free reranker | 33.3% | 94.4% | 33.3% | 33.3% | 100% |
| **schema-conditioned reranker** | **50.0%** | **94.4%** | 44.4% | 75.0% | **100%** |
| random | 15.3% | — | — | — | — |

Real test = 44 in-domain questions; 8 OOS. This is the decisive result: the synthetic 100% does
**not** transfer. Schema conditioning still helps over lexical (+13.9 points top-1), but the
feature model confuses operations that share entity names (range/search questions predicted as
`common-*`) and Japanese phrasing is weaker. The threshold calibrated on synthetic dev yields only
11.1% coverage (all correct but almost nothing covered); calibrating on real organization/movies
raises coverage to 44.4%.

### Failure modes

- Lexical: unseen phrasings drop from the original 83.3% to 52.1%; the remaining errors are the
  original text-search vs range/category tie plus question words that do not appear in any card.
- Schema-free: it overfits train-domain vocabulary and predicts `similar-*` for range, search and
  access questions; held-out top-1 is 37.5% (legal) / 33.3% (travel).
- Schema-conditioned (synthetic): no held-out failures; this was cue-list overfitting, confirmed by
  the real gate.
- Real gate: schema-conditioned errors concentrate on entity-bearing questions (range/search
  mistaken for `common-*`) and on Japanese phrasing. The next model slice must train/validate on
  independently written paraphrases, not template variants.

Generated `data/` files are git-ignored.

## Commands

```sh
# from glev/experiments/general_routing
python3 generate.py --seed 7 --out data/examples.jsonl
python3 evaluate.py --seed 7 --out data/report.json
python3 reranker.py --seed 7 --out data/reranker-report.json
python3 -m unittest discover -s . -p 'test_*.py' -v
```

Generated `data/` files are git-ignored.

## Non-goals

- no model training, pack export, canister, Router, SDK or CLI change;
- no claim that lexical retrieval is the production router;
- no graph-local catalog editing (later Gleaph slice);
- no real-user evaluation yet: generated questions are template-shaped and only a proxy.

## Next slices

1. **Schema-conditioned neural encoder (next).** Replace the feature reranker with a small encoder
   over the question plus top-k operation cards, distilled to the current 1-layer h640 budget and
   compared on this same held-out split; add a real-paraphrase gate before claiming transfer.
2. **Parameter-schema-conditioned slot extraction.** Replace the fixed BIO tag set with the selected
   operation's typed parameter slots; measure exact/partial parameter match and fail-closed gaps.
3. **Distill/quantize into the canister pack.** Budget the context/card tokens and windowed forward
   cost; keep the 40B update and 5B query limits.
4. **Gleaph integration.** Router catalog/profile and per-graph operation descriptions; execution
   grants remain the ACL. Requires an ADR for the context/profile contract.
5. **Dynamic local intents.** Only after the schema-conditioned model is measured; otherwise new
   intents remain a platform training/release task.
