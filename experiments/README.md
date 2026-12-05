# Glev experiments

Model-side training, schemas and experiment tooling. The product acceptance benchmark and the
analysis harnesses live in the Gleaph repository (`demo/knowledge/scripts/routing-bench`), because
they gate Gleaph behaviour and run against the pinned Glev artifact set.

| Path | Purpose |
| --- | --- |
| `qonly_slot_train.py` | Joint question-only training: routing operation + token-level BIO slot extraction with QAT. Inputs are passed as arguments (base model dir, output dir, epochs, data). Requires `torch`, `safetensors` and the local `laya` package used by the prototype. |
| `routing_schema.py` | Canonical routing-option order (the pack's `route_options`). |
| `slot_schema.py` | Canonical slot names and BIO tag names (the pack's `slot_tag_names`). |
| `../tools/export_pack.py` | Exports a trained model directory to an INT8 `.pack`. |
| `bekko-embedding-onchain.md` | bekko-embedding-v1-a8m in glev-infer: parity, retrieval quality of INT8, canbench cost (2026-12-05). |
| `../tools/embedding_retrieval_eval.py` | nDCG@10 of the Rust embedding path against FP32 sentence-transformers on BEIR-layout datasets. |

## Data and artifacts

Training data, checkpoints and packs are not committed; they live under `target/laya-routing`
locally and are released as checksummed assets. The evaluation corpora and the real-document
benchmark are in the Gleaph repository:

- `demo/knowledge/scripts/routing-bench/real_doc_bench.py`
- `demo/knowledge/scripts/routing-bench/build_external_corpus.py`
- `demo/knowledge/scripts/routing-bench/build_oos_questions.py`
- `demo/knowledge/scripts/routing-bench/{long_fusion_sweep,chunk_eval,midlen_e2e_eval,long_agg_eval,window_short_eval}.py`

The schemas here and the pack exporter are the source of truth for the pack format; the Gleaph
`gleaph-routing-wire` crate owns the Candid contract, not the pack schema.
