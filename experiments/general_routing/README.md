# General routing benchmark (Gleaph-aware Glev, slice 1)

This directory is the first step toward a **schema/catalog-conditioned** Glev router: a model that
reads a graph's operation catalog and schema and routes a question to one of *that graph's*
operations, instead of scoring a deployment-wide fixed intent list.

This slice defines the input contract and a control-arm benchmark. It does **not** change the
model, the pack, the canister, or Gleaph.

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

Each domain has six operation shapes: range/category filter, text search, similar-item search,
shared connection, relation reach, and access-constrained search, plus out-of-scope questions.

## Baseline (lexical control arm)

```sh
python3 generate.py --seed 7 --out data/examples.jsonl
python3 evaluate.py --seed 7 --out data/report.json
```

`evaluate.py` ranks operation cards by idf-weighted token overlap between the question and the
rendered card, and abstains below a threshold tuned on the dev domain.

Measured with seed 7 (424 examples; 96 in-domain test examples; 10 test OOS):

| Split / metric | Value |
| --- | --- |
| test top-1 | **83.3%** (80/96) |
| test top-3 | 83.3% |
| test top-5 | **100%** |
| test MRR | 0.875 |
| dev top-1 | 83.3% |
| train top-1 | 83.3% |
| random control (test top-1) | 12.5% (6 operations, not abstain) |
| dev-tuned abstain threshold | 0.1155 |
| test at dev threshold: in-domain pass / OOS abstain | **97.9% / 100%** |
| test oracle threshold | balanced 1.0 |

The description-only ablation has the same test top-1, i.e. the card ids did not carry the signal
on this set. That is expected: the generated questions and descriptions share domain vocabulary.

### Failure mode

All 16 test errors are the same shape: "Find {items} about {topic}" (text search) ties with
"{items}-by-year-and-category" because both cards contain the item noun and no other question token
matches either card; the idf sum is identical and the alphabetical id breaks the tie. This is the
useful signal for the next slice: surface matching cannot use parameter intent (`about` / free text
vs. range+category), and the card text must expose parameter semantics more explicitly.

## Commands

```sh
# from glev/experiments/general_routing
python3 generate.py --seed 7 --out data/examples.jsonl
python3 evaluate.py --seed 7 --out data/report.json
python3 -m unittest discover -s . -p 'test_*.py' -v
```

Generated `data/` files are git-ignored.

## Non-goals

- no model training, pack export, canister, Router, SDK or CLI change;
- no claim that lexical retrieval is the production router;
- no graph-local catalog editing (later Gleaph slice);
- no real-user evaluation yet: generated questions are template-shaped and only a proxy.

## Next slices

1. **Schema-conditioned retrieval + reranker (offline).** Encode the question plus top-k operation
   cards and compare against this lexical arm and the fixed-intent Glev on the held-out domains.
2. **Parameter-schema-conditioned slot extraction.** Replace the fixed BIO tag set with the selected
   operation's typed parameter slots; measure exact/partial parameter match and fail-closed gaps.
3. **Distill/quantize into the canister pack.** Budget the context/card tokens and windowed forward
   cost; keep the 40B update and 5B query limits.
4. **Gleaph integration.** Router catalog/profile and per-graph operation descriptions; execution
   grants remain the ACL. Requires an ADR for the context/profile contract.
5. **Dynamic local intents.** Only after the schema-conditioned model is measured; otherwise new
   intents remain a platform training/release task.
