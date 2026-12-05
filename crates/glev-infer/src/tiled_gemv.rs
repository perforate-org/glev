//! Seam between the model forward and the separate kernel project: one 4-token x 4-row GEMV call.
//!
//! On wasm32 with the `c-kernel` feature this dispatches to the Clang-built kernel. Other wasm
//! builds use the kernel project's Rust `simd128` kernel (a canister that cannot build the C
//! kernel, such as Gleaph's inference canister, still gets SIMD), and host builds a vectorizable
//! version; all are bit-identical to the scalar tiled reference.

/// `packed` is the 4-row interleaved layout, `x` is `[4][cols]`, `out` is `[4][rows]`.
pub fn gemv4(
    packed: &[i8],
    scales: &[f32],
    x: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) {
    #[cfg(all(target_arch = "wasm32", feature = "c-kernel"))]
    {
        unsafe {
            glev_kernels_c::gemv4x4(packed, x, x_scales, scales, out, rows, cols);
        }
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if rows.is_multiple_of(4) && cols.is_multiple_of(16) {
        gemv4_host(packed, scales, x, x_scales, out, rows, cols);
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "c-kernel")))]
    {
        glev_kernels_simd::gemv::gemv4_tiled(packed, scales, x, x_scales, out, rows, cols);
    }
}

/// Host (non-wasm) version of the tiled reference, written so the compiler vectorizes the 16-byte
/// runs of the packed layout. Integer accumulation makes it bit-identical to the reference; it
/// exists so native evaluation over large corpora is practical.
#[cfg(not(target_arch = "wasm32"))]
fn gemv4_host(
    packed: &[i8],
    scales: &[f32],
    x: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let chunks = cols / 16;
    for block in 0..rows / 4 {
        for token in 0..4 {
            let x_row = &x[token * cols..(token + 1) * cols];
            for lane in 0..4 {
                // Sixteen independent partial sums, reduced once per row: vectorizes cleanly.
                let mut acc = [0i32; 16];
                for (chunk, xs) in x_row.as_chunks::<16>().0.iter().enumerate() {
                    let base = (block * chunks + chunk) * 64 + lane * 16;
                    let weights = &packed[base..base + 16];
                    for ((slot, w), v) in acc.iter_mut().zip(weights).zip(xs) {
                        *slot += i32::from(*w) * i32::from(*v);
                    }
                }
                let index = block * 4 + lane;
                let total: i32 = acc.iter().sum();
                out[token * rows + index] = total as f32 * scales[index] * x_scales[token];
            }
        }
    }
}

/// A dense INT8 matrix packed once for repeated 4-token GEMV calls (the forward refactor packs at
/// install time instead of per call).
pub struct PackedDense {
    rows: usize,
    cols: usize,
    packed: Vec<i8>,
    scales: Vec<f32>,
}

impl PackedDense {
    pub fn new(values: &[i8], scales: &[f32], rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            packed: glev_kernels_pack::pack_rows_4(values, rows, cols),
            scales: scales.to_vec(),
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// `x` is `[4][cols]`, `out` is `[4][rows]`; `x_scales` has one scale per token row.
    pub fn gemv4(&self, x: &[i8], x_scales: &[f32], out: &mut [f32]) {
        gemv4(
            &self.packed,
            &self.scales,
            x,
            x_scales,
            out,
            self.rows,
            self.cols,
        );
    }
}

/// Convenience adapter for the forward refactor: packs row-major dense weights on the fly and
/// runs the 4-token GEMV. The refactor will pack once at install and call [`gemv4`] directly.
pub fn gemv4_dense(
    values: &[i8],
    scales: &[f32],
    x: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let packed = glev_kernels_pack::pack_rows_4(values, rows, cols);
    gemv4(&packed, scales, x, x_scales, out, rows, cols);
}

#[cfg(test)]
mod mlp_tile_tests {
    use super::*;
    use crate::kernels::{gelu, gemv_i8, quantize_row};
    use crate::model::DenseI8;

    fn dense(rng: &mut impl FnMut() -> u64, rows: usize, cols: usize) -> DenseI8 {
        let data = (0..rows * cols)
            .map(|_| ((rng() % 251) as i32 - 125) as i8)
            .collect();
        let scales = (0..rows)
            .map(|_| 0.01 + (rng() % 100) as f32 / 10_000.0)
            .collect();
        DenseI8 {
            rows,
            cols,
            data,
            scales,
        }
    }

    /// Validates the tiled MLP (Wi -> GLU -> Wo) against the existing per-token kernels.
    #[test]
    fn tiled_mlp_matches_per_token_mlp() {
        let hidden = 32usize;
        let ffn = 16usize;
        let seq = 6usize; // not a multiple of 4: exercises zero padding
        let mut state = 0xA5A5_1234_5678_9ABCu64;
        let mut rng = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let wi = dense(&mut rng, 2 * ffn, hidden);
        let wo = dense(&mut rng, hidden, ffn);
        let x: Vec<f32> = (0..seq * hidden)
            .map(|_| ((rng() % 1000) as f32 - 500.0) / 500.0)
            .collect();

        // Per-token reference.
        let mut reference = vec![0f32; seq * hidden];
        let mut quant = vec![0i8; 2 * ffn];
        let mut mlp = vec![0f32; 2 * ffn];
        for token in 0..seq {
            let row = &x[token * hidden..(token + 1) * hidden];
            let scale = quantize_row(row, &mut quant[..hidden]);
            gemv_i8(
                &wi.data,
                wi.rows,
                wi.cols,
                &wi.scales,
                &quant[..hidden],
                scale,
                &mut mlp,
            );
            for i in 0..ffn {
                mlp[i] = gelu(mlp[i]) * mlp[ffn + i];
            }
            let scale = quantize_row(&mlp[..ffn], &mut quant[..ffn]);
            gemv_i8(
                &wo.data,
                wo.rows,
                wo.cols,
                &wo.scales,
                &quant[..ffn],
                scale,
                &mut reference[token * hidden..(token + 1) * hidden],
            );
        }

        // Tiled reference (zero-padded to 4-token tiles).
        let wi_packed = PackedDense::new(&wi.data, &wi.scales, wi.rows, wi.cols);
        let wo_packed = PackedDense::new(&wo.data, &wo.scales, wo.rows, wo.cols);
        let mut tiled = vec![0f32; seq * hidden];
        let mut x4 = vec![0i8; 4 * hidden];
        let mut x4_scales = vec![1f32; 4];
        for tile in (0..seq).step_by(4) {
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    x4_scales[lane] = quantize_row(
                        &x[token * hidden..(token + 1) * hidden],
                        &mut x4[lane * hidden..(lane + 1) * hidden],
                    );
                } else {
                    x4[lane * hidden..(lane + 1) * hidden].fill(0);
                    x4_scales[lane] = 1.0;
                }
            }
            let mut up = vec![0f32; 4 * 2 * ffn];
            wi_packed.gemv4(&x4, &x4_scales, &mut up);
            let mut ffn4 = vec![0i8; 4 * ffn];
            let mut ffn4_scales = vec![1f32; 4];
            for lane in 0..4 {
                let base = lane * 2 * ffn;
                let mut gate = vec![0f32; ffn];
                for i in 0..ffn {
                    gate[i] = gelu(up[base + i]) * up[base + ffn + i];
                }
                ffn4_scales[lane] = quantize_row(&gate, &mut ffn4[lane * ffn..(lane + 1) * ffn]);
            }
            let mut out4 = vec![0f32; 4 * hidden];
            wo_packed.gemv4(&ffn4, &ffn4_scales, &mut out4);
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    tiled[token * hidden..(token + 1) * hidden]
                        .copy_from_slice(&out4[lane * hidden..(lane + 1) * hidden]);
                }
            }
        }
        for (index, (a, b)) in tiled.iter().zip(&reference).enumerate() {
            assert!((a - b).abs() < 1e-2, "index {index}: {a} vs {b}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seam_matches_scalar_reference() {
        let rows = 8;
        let cols = 32;
        let mut state = 0x0BAD_F00D_1234_5678u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let values: Vec<i8> = (0..rows * cols)
            .map(|_| ((next() % 251) as i32 - 125) as i8)
            .collect();
        let scales: Vec<f32> = (0..rows)
            .map(|_| 0.01 + (next() % 100) as f32 / 10_000.0)
            .collect();
        let packed = glev_kernels_pack::pack_rows_4(&values, rows, cols);
        let mut x = vec![0i8; 4 * cols];
        for token in 0..4 {
            for col in 0..cols {
                x[token * cols + col] = ((next() % 251) as i32 - 125) as i8;
            }
        }
        let x_scales = vec![0.25f32; 4];
        let mut out = vec![0f32; 4 * rows];
        gemv4(&packed, &scales, &x, &x_scales, &mut out, rows, cols);
        let mut dense_out = vec![0f32; 4 * rows];
        gemv4_dense(&values, &scales, &x, &x_scales, &mut dense_out, rows, cols);
        assert_eq!(out, dense_out, "dense adapter must match the packed path");
        let cached = PackedDense::new(&values, &scales, rows, cols);
        let mut cached_out = vec![0f32; 4 * rows];
        cached.gemv4(&x, &x_scales, &mut cached_out);
        assert_eq!(out, cached_out, "cached packing must match the packed path");
        for token in 0..4 {
            for row in 0..rows {
                let mut expected = 0f32;
                for col in 0..cols {
                    expected +=
                        f32::from(values[row * cols + col]) * f32::from(x[token * cols + col]);
                }
                expected *= scales[row] * x_scales[token];
                assert!((out[token * rows + row] - expected).abs() < 1e-3);
            }
        }
    }
}
