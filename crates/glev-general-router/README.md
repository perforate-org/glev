# glev-general-router

Rust port of the frozen schema/catalog-conditioned general router from
`experiments/general_routing`: a 29-feature conditional-logit reranker over operation cards plus a
deterministic typed slot extractor. It is host-side and canister-ready; no tokenizer asset or neural
pack is needed for the feature model.

## Frozen artifact

`artifacts/general-router-v1.json` is produced by
`experiments/general_routing/export_artifact.py` from the frozen Python model (seed 7, 800 epochs,
schema-conditioned arm, synthetic + real-style training rows). It carries the feature specification,
29 weights, cue/feature/slot rule versions, training provenance and a checksum. `Artifact::from_json`
rejects a mismatched feature spec, a non-finite weight or a bad checksum.

`tests/fixtures/cases.jsonl` and `expected.json` contain the fixed 756 cases with Python
probabilities, Python slot extraction, fixed per-suite abstain thresholds and the expected metric
table (synthetic, real-paraphrase, holdout, movie, knowledge, wild rule, slot demo).

## Parity and quality

```sh
cargo test -p glev-general-router
cargo run -p glev-general-router --example parity
```

The parity runner must report zero failures: operation/top-1 parity for every case, every
probability within 1e-6, exact slot value/surface/character span/rule parity, missing/ambiguous
parity, the OOS rule for the wild set, the expected suite metrics within 1e-9 (threshold
comparisons use a 1e-12 decision epsilon), and the 50-operation clone scale top-1/top-5.

## Scope

- routing: `graph` schema summary + operation cards -> probabilities/top operation, caller supplies
  the per-graph abstain threshold;
- slots: selected card's parameter schema -> typed values with character spans and fail-closed
  missing/ambiguous flags;
- OOS: the versioned strong-cue rule; not a learned gate.

Not in this crate: Router context building/authorization, wire types, SDK, canister ingress and
entity linking. The Python model is frozen; retraining is a new artifact/version decision.
