# General routing benchmark (Gleaph-aware Glev, slices 1–4)

This directory is the input contract and benchmark for a **schema/catalog-conditioned** Glev
router: a model that reads a graph's operation catalog and schema and routes a question to one of
*that graph's* operations, instead of scoring a deployment-wide fixed intent list.

Slice 1 defined the `RoutingContext` and the lexical control. Slice 2 added a feature-based
schema-conditioned reranker; slice 3 added the **real-paraphrase gate**, Japanese/range features and
a template-independent paraphrase training corpus; slice 4 adds **typed slot extraction** for the
selected operation. This work does **not** change the model, the pack, the canister, or Gleaph.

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

`features.py` builds 29 named features from `(question, context, operation card)`: lexical overlap,
question/card shape matches, parameter-name/type cues, parameter-shape interactions, schema-label
overlap and numeric/range cues. The schema-free ablation keeps only bias, lexical,
description/id overlap, length and numeric cues.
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

## Real-paraphrase gate (fixed)

`real_paraphrase.jsonl` is 88 hand-authored questions, independent of the generator templates.
`organization` + `movies` are **real-dev** for threshold calibration; `legal` + `travel` are
**real-test**. A second untouched file, `real_paraphrase_holdout.jsonl`, has 28 new questions on the
same two test domains and is evaluated once with the original gate's real-dev calibration; it was
authored after the model description but never used for feature/model tuning.

Training uses the synthetic train domains plus `paraphrase_train.py`, which generates 150
English/Japanese paraphrase rows for the **five training domains only**; legal/travel remain
unseen by training. Features add Japanese shape/parameter cues, decade/range cues and a
schema-free ablation.

Measured with seed 7, 600 epochs, real-dev threshold calibration:

| Split | Arm | top-1 | top-5 | coverage | selective | OOS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| real-test (44) | lexical | 36.1% | 88.9% | 33.3% | 66.7% | 100% |
| real-test (44) | schema-free | 33.3% | 94.4% | 33.3% | 33.3% | 100% |
| **real-test (44)** | **schema-conditioned** | **86.1%** | **100%** | **94.4%** | **91.2%** | **100%** |
| holdout (28) | schema-conditioned | **100%** | **100%** | **100%** | **100%** | **100%** |

- Japanese real-test top-1: **94.4%** (19/20); English: 77.8% (18/24).
- The remaining real-test errors are English entity-bearing paraphrases whose only lexical anchor
  is the entity name; they fall into `search`/`similar` vs `reach`/`access` confusions.
- The 100% holdout is a small, same-author sample; it is **not** independent user traffic. The
  honest reading is that the mechanism now clears the fixed gate, not that it generalizes to
  production language.

The gate is not regenerated or edited. The threshold boundary treats a score equal to the threshold
as abstain, so the 0.243 dev OOS floor cannot leak through a strict `<` comparison.

## Blind suite (evaluation-only)

`blind_eval.py` writes `crates/glev-eval/suites/blind-v1.jsonl` (955 questions: 841 in scope,
114 out of scope, English and Japanese). Its eight domains, half of its catalogs' wording and all
of its templates appear nowhere else, so it measures routing on schemas, cards and
phrasings a model never saw. Most out-of-scope questions are near the domain (counting, writing,
translating, aggregating the graph's own items). The first four domains with the
even-numbered templates are `blind/dev` (for thresholds and model choice); the other four domains
with the odd-numbered templates are `blind/test`. `glev-eval` scores it with the fixture and
reports `pooled/dev` and `pooled/test`; `glev-eval --compare router hybrid` gives paired
differences with bootstrap intervals and McNemar p-values. `build_corpus.py` drops its questions,
and nothing trains on it.

## Real demo catalogs (evaluation-only)

`real_catalogs.py` mirrors the checked-in `demo/movies` and `demo/knowledge` graph types and
prepared-query catalogs. Their questions are **human-authored evaluation data**, never training
data:
- movie: `demo/movies/eval/routing.jsonl` (28 questions; 20 in-domain, 8 OOS);
- knowledge: `demo/knowledge/eval/routing/blind-2026-11-09.jsonl` (60 questions; 52 in-domain,
  8 OOS).

Each catalog is split by original order into even/odd **dev/test** (in-domain and OOS alike). The
reranker trains on the synthetic plus paraphrase corpora and calibrates its abstain threshold on
the catalog's dev half only. `schema_conditioned_rule` adds the strong OOS rule in
`abstain_gate.py`: unsupported write/admin/meta questions and arithmetic abstain before routing.
The rule is hand-authored (not a learned gate), so this is a **catalog-transfer check**, not a
production claim.

```sh
python3 real_catalog_eval.py \
  --movie-eval /path/to/gleaph/demo/movies/eval/routing.jsonl \
  --knowledge-blind /path/to/gleaph/demo/knowledge/eval/routing/blind-2026-11-09.jsonl \
  --out data/real-catalog-report.json
```

Measured seed 7, 800 epochs:

| Catalog / split | Arm | top-1 | top-5 | coverage | selective | OOS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| movie test (14: 10 in-domain + 4 OOS) | lexical | 20.0% | 100% | 0% | 0% | 100% |
| movie test | schema-conditioned | 80.0% | 100% | 100% | 80.0% | 100% |
| movie test | + strong OOS rule | **80.0%** | **100%** | **100%** | **80.0%** | **100%** |
| knowledge test (30: 26 in-domain + 4 OOS) | lexical | 50.0% | 100% | 9.1% | 50.0% | 100% |
| knowledge test | schema-conditioned | 90.9% | 100% | 95.5% | 90.5% | 75.0% |
| knowledge test | + strong OOS rule | **90.9%** | **100%** | **100%** | **90.9%** | **100%** |
| knowledge wild-handwritten (106: 80 in-domain + 26 OOS) | + strong OOS rule | **88.8%** | **100%** | **100%** | **88.8%** | **96.2%** |

The wild-handwritten set (`demo/knowledge/eval/routing/wild-handwritten-2026-11-09.jsonl`) was
evaluated as a final holdout. After the first pass exposed missing meta/write cues, the OOS cue list
was widened with generic English/Japanese words (percent, introduce, titles of all, history,
explain, 付与, 歴史, 解説, 人気度, メンバー一覧) and word-boundary matching replaced substring
matching; in-domain false positives were then checked. The set is therefore not pristine, but the
model weights and the routing features were not retrained on it. One OOS question still routes.

Remaining errors (2/10 and 2/26): `学校が舞台の作品は？`→`similar-films`, `海の話の映画を検索したい`→`similar-films`,
`... RELATED_TO path reaches Federation ...`→`shortest-path`, and an access question with `permissions`
→`document-text-search`. They are the next data/feature targets; the rule specifically avoids
treating the word `permissions` as OOS, which is why it does not fire on the in-domain access
question.

## Typed slot extraction (slice 4)

`slots.py` consumes the selected operation card's parameter schema and extracts values with spans:
numeric ranges/decades/open bounds, hop/depth counts (digits and English/Japanese number words),
category/genre, free text/query (quoted, "about X", Japanese topic patterns), anchor/start, team,
and two-entity `from`/`to` or `left`/`right` parameters. Missing or genuinely ambiguous required
values make the extraction incomplete so the caller abstains instead of executing a wrong plan.

`slot_eval.py` supplies the gold operation (routing is evaluated separately) and scores exact
parameter match, required completeness, and slot precision/recall/F1:

```sh
python3 slot_eval.py --out data/slot-report.json
```

Measured seed 7 (gold operation supplied):

| Set | exact match | complete | slot P / R / F1 |
| --- | ---: | ---: | ---: |
| synthetic test (96 in-domain) | **100%** | **100%** | 1.000 / 1.000 / 1.000 |
| real-paraphrase gate, explicit English values (22) | **95.5%** | **95.5%** | 1.000 / 0.972 / 0.986 |
| real demo dev, manually annotated (22) | **90.9%** | **95.5%** | 0.973 / 0.947 / 0.960 |

The real demo annotations (`demo_slot_annotations.jsonl`) cover explicit entity/number cases from
movie/knowledge dev; pronoun-only questions ("この作品", "この2作品") are excluded because the surface
value is not in the question. One Japanese start (`Traversal へ ...`) and one long English start
(`Vector search in graphs ...`) still miss; the extractor is deterministic and ported-ready, not a
production entity linker. Category/team canonicalisation to graph values remains a separate Router
concern.

## Catalog scale (slices 5)

`scale_eval.py` keeps the 6-operation training set fixed and expands each test context to
6/10/20/50 cards in two deterministic modes:

- `mix`: add operation cards from the other domain catalogs (same shapes, different vocabulary);
- `clone`: add hard-negative variants of the existing cards (same shape and parameters, id suffix).

It compares all-card softmax against lexical top-k retrieval (k=3/5/10) then rerank.

```sh
python3 scale_eval.py --seed 7 --sizes 6,10,20,50 --out data/scale-report.json
```

Measured seed 7 (96 in-domain test questions; fixed 6-op abstain threshold):

| mode | size | all-card top-1 | top-5 | lexical recall@10 | top-10 retrieval top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mix | 6 | 100% | 100% | 100% | 100% |
| mix | 10 | 100% | 100% | 100% | 100% |
| mix | 20 | 99.0% | 100% | 83.3% | 83.3% |
| mix | 50 | 99.0% | 99.0% | 83.3% | 83.3% |
| clone | 6 | 100% | 100% | 100% | 100% |
| clone | 10 | 99.0% | 100% | 100% | 99.0% |
| clone | 20 | 99.0% | 100% | 66.7% | 65.6% |
| clone | 50 | 99.0% | 100% | 52.1% | 51.0% |

Conclusions:

- **All-card scoring does not collapse at 50 operations** for this synthetic set; top-1 stays
  ~99% and top-5 ~99–100%. Cardinality is not the first failure mode.
- **Lexical top-k retrieval is not needed at 50**: its recall caps accuracy, and reranking the
  top-k is worse than scoring every card. Revisit at 100+ or when card text becomes long enough
  that scoring all cards is a real cost.
- **OOS calibration is size-dependent.** With the 6-op dev threshold, OOS refusal is 0% at 6/10
  cards but 100% at 50 (max probability falls as candidates grow). Per-graph calibration is required
  as soon as the catalog size changes.
- The clone mode is a hard-negative stress test; its lower lexical recall shows why retrieval must
  not be introduced without measuring recall first.

## Commands

```sh
# from glev/experiments/general_routing
python3 generate.py --seed 7 --out data/examples.jsonl
python3 paraphrase_train.py --seed 7
python3 evaluate.py --seed 7 --out data/report.json
python3 reranker.py --seed 7 --out data/reranker-report.json
python3 gate.py --seed 7 --out data/gate-report.json
python3 gate.py --gate-file real_paraphrase_holdout.jsonl --seed 7 --out data/holdout-report.json
python3 real_catalog_eval.py --movie-eval /path/to/gleaph/demo/movies/eval/routing.jsonl \
  --knowledge-blind /path/to/gleaph/demo/knowledge/eval/routing/blind-2026-11-09.jsonl
python3 -m unittest discover -s . -p 'test_*.py' -v
```

Generated `data/` files are git-ignored.

## Non-goals

- no model training, pack export, canister, Router, SDK or CLI change;
- no claim that lexical retrieval is the production router;
- no graph-local catalog editing (later Gleaph slice);
- no real-user evaluation yet: generated questions are template-shaped and only a proxy.

## Model budget direction

The current best arm is a host-side feature reranker; it is a control and a fallback, not the
canister artifact. If a neural encoder is justified by an independent gate, it must fit the
existing deployment budget:

- 1 encoder layer, hidden 640, heads 10, head_dim 64 (the shipped pack shape);
- W20/10 windows with a 32-token short path; ≤ 40B instructions per update and ≤ 5B per query;
- retrieve top-k (start k=3) operation cards before encoding; cap card/schema text to a small token
  budget so the added context does not force extra windows;
- keep operation cards and the schema summary in the Router catalog, not in the pack: the pack
  carries only model weights and tag names; the canister builds the prompt from the current graph
  context;
- measure the instruction cost of a 256-token question plus k cards before claiming the budget;
  the tokenizer remains inside the inference canister.

## Next slices

1. **Neural encoder decision gate.** The fixed gate now passes with the feature model. Before
   building the encoder, collect questions from a different author/source and confirm the same
   thresholds; if they hold, use the feature model as a deterministic fallback and move to slot
   extraction. If they do not, train the schema-conditioned encoder on synthetic + paraphrase data
   and re-run this gate.
2. **Parameter-schema-conditioned slot extraction.** Replace the fixed BIO tag set with the selected
   operation's typed parameter slots; measure exact/partial parameter match and fail-closed gaps.
3. **Distill/quantize into the canister pack.** Budget the context/card tokens and windowed forward
   cost; keep the 40B update and 5B query limits.
4. **Gleaph integration.** Router catalog/profile and per-graph operation descriptions; execution
   grants remain the ACL. Requires an ADR for the context/profile contract.
5. **Dynamic local intents.** Only after the schema-conditioned model is measured; otherwise new
   intents remain a platform training/release task.
