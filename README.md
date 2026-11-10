# gleaph-kernels

Packed Wasm SIMD kernels for on-chain inference on the Internet Computer.

This is a separate project from the Gleaph graph database. It exists because the inference runtime
needs kernels the Rust compiler cannot produce from plain loops: hand-written Wasm SIMD int8 GEMM,
pre-packed weight tiles, grouped activation quantization, and the measurement harness that keeps
them honest under the IC's 5B query / 40B update instruction budgets.

## Scope

- INT8/INT4 weight packing format and the packer (layout, scales, checksums).
- Wasm SIMD kernels: GEMV/GEMM tiles, attention dots, LayerNorm/RoPE/softmax primitives.
- Instruction-count benchmarks (canbench on `wasm32 +simd128`) and a native correctness oracle.
- No model, no tokenizer, no canister logic: those stay in the consuming project.

## Crates

| Crate | Responsibility |
| --- | --- |
| `gleaph-kernels-simd` | SIMD kernels and the kernel-level benchmark harness. |
| `gleaph-kernels-pack` | Versioned weight-pack layout + packer/loader with checksums. |

## Starting point (measured in the prototype)

The prototype runtime reached 22.01B instructions for a 14-layer decision model (L=141, INT8
encoder + head) with Rust kernels at ~1.1 FLOP/instruction. The hand-written kernel target is
2.0-2.5 FLOP/instruction, which would put the same model at roughly 10-12B instructions.

First milestones:

1. Hand-written Wasm SIMD `gemv` for 2304x768 with pre-packed weights; benchmark against the
   prototype's 2.43M (single token) / 2.07M (two-token) numbers. First measured value in this
   repo: 2.38M instructions (`crates/simd`, `canbench bench_gemv_2304x768`).
2. Pack format v1 with per-row scales, aligned payload, sha256 manifest; loader tests.
3. Correctness oracle: compare every kernel against a scalar reference on randomized inputs.
4. Attention + norm primitives, then the full-model instruction ladder.
