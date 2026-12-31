# Glev

Glev is the Gleaph routing model runtime: a distilled, INT8-quantized, question-only derivative of
the upstream [Laya](https://huggingface.co/convaiinnovations/laya) System 1 decision engine. It
tokenizes nothing and speaks no Candid: the library receives token ids and returns routing
probabilities plus BIO slot spans.

The deployed service (the inference canister), the Candid wire contract, the SDK routing client and
the acceptance gates live in the Gleaph repository, which consumes this crate by a pinned git
revision.

## Contents

| Path | Purpose |
| --- | --- |
| `crates/glev-infer` | model runtime library (`Pack`, `Model`, encoder forward, INT8 quantization) |
| `crates/glev-embed` | static word embeddings (WordPiece tokenizer, INT8 table) used as the hybrid route's tie-breaker |
| `crates/glev-judge` | DecisionRAG's `judge-flat` without I/O: the `noul` and `choice` requests that order a search's best passages, and llama.cpp's `/v1/systemone` body for them |
| `kernels/` | INT8 SIMD kernel workspace (`glev-kernels-c`, `glev-kernels-pack`, `glev-kernels-simd`) |
| `tools/` | pack export tooling |
| `experiments/` | training, distillation and evaluation scripts |
| `artifacts/` | local model packs/tokenizers (git-ignored; released as checksummed assets) |

## Relationship to Laya and Jev

Laya is an Apache-2.0 multilingual, non-autoregressive System 1 decision engine. Glev is a
Gleaph-specific derivative (distilled, slot-extended, quantized). Jev is an upstream protocol; Glev
is Jev-compatible but is not the upstream implementation. See `NOTICE`.

## Build

```bash
cargo test -p glev-infer          # pure Rust kernels
cargo build -p glev-infer --features c-kernel --target wasm32-unknown-unknown --release
```

The `c-kernel` feature requires `clang` with a wasm32 target.

## License

Licensed under the [Apache License, Version 2.0](LICENSE); [`NOTICE`](NOTICE) names what is derived from others.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be licensed as above, without any
additional terms or conditions. [`CONTRIBUTING.md`](CONTRIBUTING.md) says more.
