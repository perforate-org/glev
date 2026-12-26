//! Canister-inference feasibility kernels for the Glev/ModernBERT routing checkpoint.
//!
//! The measured closure is ONE encoder layer of model20's shape (hidden 768, FFN 1152, 12 heads,
//! sequence length 141 — the measured worst case over the routing eval sets): two LayerNorms,
//! INT8 QKV/attn-out/MLP-in/MLP-out projections, RoPE, attention, GLU, residual adds. Weights are
//! deterministic synthetic INT8 values because the instruction cost of integer projections does
//! not depend on weight values; the numerical-fidelity question (real weights) is covered by the
//! INT8 quantization report, not by this benchmark.
//!
//! Run from this crate: `canbench bench_layer_l141`.
#![cfg_attr(all(feature = "canbench", target_family = "wasm"), no_main)]

pub mod assets;
pub mod embedding;
pub mod encoder;
pub mod kernels;
pub mod late;
pub mod layer;
pub mod math;
pub mod model;
pub mod pack;
pub mod ranking;
pub mod stack;
#[cfg(feature = "tokenizer")]
pub mod text;
pub mod tiled_gemv;

#[cfg(feature = "canbench")]
mod bench;
#[cfg(feature = "canbench")]
mod bench_embedding;
#[cfg(feature = "canbench")]
mod bench_late;

#[cfg(test)]
mod tests {
    use crate::layer::{LayerShape, Workspace, synthetic_weights};

    #[test]
    fn one_layer_runs_and_produces_finite_activations() {
        let shape = LayerShape::model20();
        let weights = synthetic_weights(shape);
        let mut workspace = Workspace::new(shape);
        let mut input = vec![0.0f32; shape.seq_len * shape.hidden];
        for (index, value) in input.iter_mut().enumerate() {
            *value = ((index * 37 % 101) as f32 - 50.0) / 50.0;
        }
        workspace.run_layer(&weights, &mut input);
        assert!(
            input.iter().all(|value| value.is_finite()),
            "non-finite activation"
        );
        assert!(
            input.iter().any(|value| value.abs() > 1e-6),
            "input was not transformed"
        );
    }
}
