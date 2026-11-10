#![cfg_attr(all(feature = "canbench", target_family = "wasm"), no_main)]
#![cfg_attr(
    all(target_arch = "wasm32", feature = "asm-spike"),
    feature(asm_experimental_arch)
)]
//! Wasm SIMD kernels for on-chain inference.
//!
//! Roadmap: hand-written `gemv`/`gemm` tiles with pre-packed INT8 weights, then attention and
//! norm primitives. Every kernel must have a scalar reference implementation and a canbench
//! instruction measurement on `wasm32 +simd128`.

pub mod asm_spike;
pub mod c_kernel;
pub mod gemv;
pub mod reference;

#[cfg(feature = "canbench")]
mod bench;

/// Packed INT8 matrix layout produced by `gleaph-kernels-pack`.
pub struct PackedMatrix<'a> {
    /// Row-major INT8 values, `rows * cols`.
    pub values: &'a [i8],
    /// Per-row symmetric scales.
    pub scales: &'a [f32],
    pub rows: usize,
    pub cols: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic(rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let values = (0..rows * cols)
            .map(|_| ((next() % 251) as i32 - 125) as i8)
            .collect();
        let scales = (0..rows)
            .map(|_| 0.01 + (next() % 100) as f32 / 10_000.0)
            .collect();
        (values, scales)
    }

    #[test]
    fn blocked_kernel_matches_scalar_oracle() {
        let rows = 37; // deliberately not a multiple of 4 (tail path)
        let cols = 64;
        let (values, scales) = deterministic(rows, cols);
        let matrix = PackedMatrix {
            values: &values,
            scales: &scales,
            rows,
            cols,
        };
        let x: Vec<i8> = (0..cols)
            .map(|i| (((i * 7 + 3) % 251) as i32 - 125) as i8)
            .collect();
        let mut scalar_out = vec![0.0; rows];
        {
            let x_f32: Vec<f32> = x.iter().map(|v| f32::from(*v)).collect();
            reference::gemv(&matrix, &x_f32, &mut scalar_out);
        }
        let mut kernel_out = vec![0.0; rows];
        gemv::gemv(&matrix, &x, 1.0, &mut kernel_out);
        for (index, (a, b)) in kernel_out.iter().zip(&scalar_out).enumerate() {
            assert!((a - b).abs() < 1e-3, "row {index}: {a} vs {b}");
        }
    }
}
