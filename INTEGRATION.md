# Integrating the 4-token kernel into the model forward

The kernel ladder is settled: 4 tokens x 4 rows is the register ceiling (1.69M/token vs 2.38M
single-token). This file is the integration plan for the consuming runtime (`laya-infer` in the
Gleaph prototype), so the kernel work stays in this project.

## Where batching applies

Per encoder layer, only token-independent work can be batched:

| Stage | Token-independent? | Batch with 4x4 kernel |
| --- | --- | --- |
| Attn norm | yes | yes (per token, cheap) |
| QKV projection | yes | **yes** |
| RoPE | yes (per token/head) | yes |
| Attention (QK/AV) | no (L x L) | no (separate kernel later) |
| Attn output projection | yes | **yes** |
| MLP norm + up/down | yes | **yes** |
| Residual adds | yes | yes |

Head layers: in_proj/out_proj/linear1/linear2 are token-independent too, so the same 4x4 call
shape applies; attention in the head stays per token.

## Steps

1. Add `gemv4x4` bindings and a packed-layout writer to the consuming runtime (the pack crate here
   already owns the layout; expose `pack::pack_rows_4(values, rows, cols) -> Vec<i8>`).
2. Refactor the forward to process token tiles of four: for each tile, one `gemv4x4` call per
   projection, then execute attention for the tile's tokens (attention needs the full sequence,
   which is already materialized after QKV).
3. Keep a scalar reference path and assert both paths agree on randomized inputs before benchmarking.
4. Re-measure the full model with canbench. Current baseline: 22.01B instructions. Expected with
   4-token projections: ~17-18B.
5. Re-run the end-to-end gate evaluation (blind 91.7%, regression 94.3%) to confirm decisions are
   unchanged.

## Why this stays in the kernel project

The pack layout and the 4x4 call shape are kernel contracts. The runtime should depend on this
project rather than re-implementing the layout, so the layout has one owner.

## Status (2026-11-10)

Integrated and measured in the runtime: 22.01B -> 20.00B (MLP tiles) -> 18.14B (QKV + Wo tiles)
-> 17.37B (head tiles), with end-to-end gate decisions unchanged. The Clang archive is linked from
consumer build scripts because `links` metadata did not propagate through the wasm rlib dependency.

## Measured micro-optimisation attempts (2026-11-10)

Benchmark shape: 2304x768 projection, four-token tile (`bench_c_gemv4x4_2304x768`).

| Variant | Instructions | Delta |
| --- | ---: | ---: |
| current 4 tokens x 4 rows | **6.76M** | - |
| activations pre-extended once per tile (`gemv4x4_pre`) | 6.76M | 0% |
| cols==768 specialization + chunk unroll by 2 (`gemv4x4_k768`) | 9.92M | **+47%** (spills) |
| 8 tokens x 4 rows | 2.47M/token | +46% vs 1.69M/token |

The kernel is at the wasm v128 register-file ceiling: 16 accumulators fill the 16 registers, so
wider tiles or unrolling spill to the stack and lose. Pre-extending activations does not help
because the extends were already amortized over four rows. Remaining gains are model-level
(FFN pruning/distillation) or algorithm-level (attention blocking), not inner-loop tuning.
