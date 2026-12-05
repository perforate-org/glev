# bekko-embedding-v1-a8m in a canister (2026-12-05)

Question: can Gleaph embed search queries in-canister with
[bekko-embedding-v1-a8m](https://huggingface.co/hotchpotch/bekko-embedding-v1-a8m) (ModernBERT,
4 layers, hidden 384, 6 heads, GLU FFN 1152, 256k Gemma-style BPE vocabulary, mean pooling), and
what does INT8 cost in quality?

## What was built (crates/glev-infer)

| Piece | Where |
| --- | --- |
| Shared ModernBERT layer (INT8 or F32 projections, sliding half-window, GELU variant) | `src/encoder.rs` |
| Embedding model: table → LayerNorm → layers → final norm → mean pool (all tokens, `<bos>`/`<eos>` included) → L2 | `src/embedding.rs` |
| Text entry point with the model's own `tokenizer.json` (feature `tokenizer`) | `src/text.rs` |
| Exporter: HF safetensors (BF16/F16/F32) → glev pack; per-row symmetric INT8 projections, F32 norms, INT8 / INT4 / F32 token table | `examples/export_embedding_pack.rs` |
| Parity against a sentence-transformers reference | `examples/embedding_parity.rs` |
| Corpus embedding to `.npy` (native, multi-threaded) | `examples/embed_texts.rs` |
| Retrieval check against FP32 | `tools/embedding_retrieval_eval.py` |
| canbench with the real pack and tokenizer read from stable memory | `src/bench_embedding.rs`, `canbench-embedding.yml`, `canbench_embedding_results.yml` |

Attention pattern: `layer_types` from `global_attn_every_n_layers = 3` (layers 0 and 3 global, 1
and 2 local). Local layers attend to keys with `|q - k| <= local_attention / 2 = 64`, which is
Transformers 5's SDPA mask (`config.sliding_window`). The routing model keeps its validated
65-token half-window. GELU is the exact erf form (`hidden_activation = "gelu"`).

## Parity (40 reference texts, sentence-transformers 6.3 / transformers 5.26, FP32 CPU)

| Pack | Token table | cosine min | cosine mean | worst text |
| --- | --- | ---: | ---: | --- |
| F32 layers, F32 table | 393 MB | 1.000000 | 1.000000 | — |
| **INT8 layers, INT8 table** | 99.3 MB | **0.9928** | 0.9982 | 696-token English paragraph |
| INT8 layers, INT4 table | 50.2 MB | 0.9257 | 0.9861 | `。` (3 tokens) |

- Token ids match the reference for all 40 texts (`<bos>` … `<eos>`, emoji, Thai, mixed width,
  newlines, tabs, 600+ token paragraphs).
- The F32 pack reproduces the reference to six digits, including the two 600+ token texts that
  exercise the 64-token local window, so the remaining INT8 error is quantization only.
- INT4 hurts short texts most (a 3-token text is mostly table lookup); not recommended.

## Pack sizes

| Pack | Bytes |
| --- | ---: |
| INT8 (layers 7.7 MB + table 99.3 MB) | 107,080,352 |
| INT4 table | 57,928,352 |
| F32 reference | 423,903,904 |
| `tokenizer.json` | 34,363,442 |

## canbench (wasm32 +simd128, `c-kernel`)

| Bench | Instructions |
| --- | ---: |
| forward, 16 tokens (embed + 4 layers + pool) | 175.8M |
| forward, 32 tokens | 364.4M |
| tokenize `how do vector databases handle updates` | 0.30M |
| tokenize `東京でおすすめのラーメン屋は？` | 0.18M |
| end to end, English query (8 tokens) | 86.6M |
| end to end, Japanese query (9 tokens) | 120.2M |
| load: read pack from stable memory | 214M |
| load: parse pack | 107M |
| load: build model (repack projections) | 361M |
| load: read tokenizer | 69M |
| load: parse tokenizer JSON | 9.79B |
| **load total** | **10.73B** |

- About 11M instructions per token: a query embedding fits a query call (5B limit) up to roughly
  400 tokens and an update call (40B) far beyond. Load must happen once in `init` /
  `post_upgrade` (300B budget), not per call.
- Peak heap during load: 5,756 wasm pages (377 MB). Pack bytes and the parsed pack coexist
  briefly (2 × 107 MB); the parsed tokenizer takes 2,486 pages (163 MB). Resident afterwards is
  roughly 107 MB (model) + 163 MB (tokenizer).
- Wasm module: 4.0 MB.

## Retrieval (nDCG@10 / Recall@100 / MRR@10)

FP32 = sentence-transformers with `dtype=float32` (the 2026-12-05 embed eval numbers were
produced with Transformers 5's default load, which keeps the checkpoint's BF16 unless told
otherwise). Ranking and metrics are concorde's `embed_eval.dense_run` / `hybrid_eval.mean_quality`.

| Dataset | FP32 q / FP32 d | Rust INT8 q / FP32 d | Rust INT8 q / Rust INT8 d | Δ nDCG@10 (both INT8) |
| --- | --- | --- | --- | ---: |
| scifact | .6942 / .9617 / .6593 | .6966 / .9617 / .6616 | **.6924** / .9583 / .6579 | −0.0018 |
| fiqa | .3396 / .6595 / .4048 | .3397 / .6576 / .4036 | **.3394** / .6594 / .4034 | −0.0002 |
| miracl-ja | (.7537 / 1.0 / .7334)* | — | **.7533** / 1.0 / .7319 | −0.0004 |
| miracl-ko | (.6900 / .9864 / .7103)* | — | **.6876** / .9848 / .7043 | −0.0024 |

\* The 2026-12-05 A6000 run (`concorde/target/embed-eval/models/bekko-a8m.tsv`). The local FP32
passes over the two 100k-document MIRACL corpora were skipped to free a shared 16 GB Mac; locally
measured FP32 for scifact (.6942) and fiqa (.3396) agree with that run (.6941, .3403) to ±0.001.

Cosine between the Rust INT8 and FP32 vectors: queries min 0.997 / mean 0.9987 (scifact, fiqa);
documents mean 0.995–0.997, p1 0.984–0.988. The fiqa minimum (0.750) is two 4k-character
spam pages (`Website:https://www.hosesfittings.com || ...`); error grows with length because
activations are quantized per token row.

Verdict: INT8 changes nDCG@10 by at most 0.0024 on these four sets, i.e. noise level. INT8 is
fine for in-canister query embedding against an FP32-built index and for embedding both sides.

Memory note: a fixed sentence-transformers batch of 32 on fiqa's 3,500-token documents needs
~10 GB of attention scores (FP32 SDPA on MPS) and took a 16 GB Mac down; the eval script now
batches by length under an attention budget and streams vectors to a memory-mapped file.

## Fixes made on the way

- `pack.rs` reinterpreted F32 payloads from an unaligned `Vec<u8>` (undefined behaviour, caught
  by debug builds). It now decodes them.
- `c-kernel` canbench builds failed with `undefined symbol: gleaph_gemv4x4` on macOS as well as
  Linux: the kernel crate's `links` metadata never reached the wasm link. `build.rs` now passes
  the object, and the canbench builds set `+simd128` (the existing fixture asserts it).
- A host GEMV over the packed layout (bit-identical integer sums) makes native corpus evaluation
  ~5× faster; wasm still uses the C kernel.

## Reproduce

```bash
cargo run --release -p glev-infer --example export_embedding_pack -- MODEL_DIR target/bekko/packs/a8m.int8.pack
cargo run --release -p glev-infer --features tokenizer --example embedding_parity -- \
    MODEL_DIR/tokenizer.json target/bekko/reference.jsonl target/bekko/packs/a8m.int8.pack
cargo run -p glev-infer --example embedding_bench_assets -- MODEL_DIR/tokenizer.json \
    target/bekko/packs/a8m.int8.pack target/bekko/bench-stable-memory.bin
(cd crates/glev-infer && CANBENCH_CFG_FILE=canbench-embedding.yml canbench bench_embed)
```
