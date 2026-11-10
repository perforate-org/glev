//! Packed INT8 GEMV kernels. `scalar` is the correctness oracle; the wasm path blocks four rows
//! per pass and shares the widened activation vector.

use crate::PackedMatrix;
use crate::reference;

/// Scalar host implementation (also the oracle for tests).
pub fn gemv(matrix: &PackedMatrix<'_>, x_i8: &[i8], x_scale: f32, out: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::gemv_blocked(matrix, x_i8, x_scale, out);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut x: Vec<f32> = x_i8.iter().map(|v| f32::from(*v) * x_scale).collect();
        reference::gemv(matrix, &mut x, out);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use core::arch::wasm32::*;

    use crate::PackedMatrix;

    pub fn gemv_blocked(matrix: &PackedMatrix<'_>, x: &[i8], x_scale: f32, out: &mut [f32]) {
        let cols = matrix.cols;
        let chunks = cols / 16;
        let x_ptr = x.as_ptr();
        let w_ptr = matrix.values.as_ptr();
        let mut row = 0;
        while row + 4 <= matrix.rows {
            let mut acc0 = i32x4_splat(0);
            let mut acc1 = i32x4_splat(0);
            let mut acc2 = i32x4_splat(0);
            let mut acc3 = i32x4_splat(0);
            for chunk in 0..chunks {
                let offset = chunk * 16;
                // SAFETY: chunk < cols/16 and all rows are in bounds.
                let xv = unsafe { v128_load(x_ptr.add(offset) as *const v128) };
                let xlo = i16x8_extend_low_i8x16(xv);
                let xhi = i16x8_extend_high_i8x16(xv);
                for (which, acc) in [&mut acc0, &mut acc1, &mut acc2, &mut acc3]
                    .into_iter()
                    .enumerate()
                {
                    let base = (row + which) * cols + offset;
                    let wv = unsafe { v128_load(w_ptr.add(base) as *const v128) };
                    *acc = i32x4_add(
                        *acc,
                        i32x4_add(
                            i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv), xlo),
                            i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv), xhi),
                        ),
                    );
                }
            }
            let reduce = |acc: v128| -> i32 {
                i32x4_extract_lane::<0>(acc)
                    + i32x4_extract_lane::<1>(acc)
                    + i32x4_extract_lane::<2>(acc)
                    + i32x4_extract_lane::<3>(acc)
            };
            for lane in 0..4 {
                out[row + lane] = reduce([acc0, acc1, acc2, acc3][lane]) as f32
                    * matrix.scales[row + lane]
                    * x_scale;
            }
            row += 4;
        }
        while row < matrix.rows {
            let mut total = 0i32;
            for col in 0..cols {
                total += i32::from(matrix.values[row * cols + col]) * i32::from(x[col]);
            }
            out[row] = total as f32 * matrix.scales[row] * x_scale;
            row += 1;
        }
    }
}

/// Scalar reference for the 4-token tiled GEMV over a packed 4-row layout. This is the oracle the
/// C `gemv4x4` kernel will be checked against once a host build of the kernel exists.
pub fn gemv4_tiled_reference(
    packed: &[i8],
    scales: &[f32],
    x: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let chunks = cols / 16;
    for token in 0..4 {
        for row in 0..rows {
            let block = row / 4;
            let lane = row % 4;
            let mut total = 0i32;
            for col in 0..cols {
                let offset = (block * chunks + col / 16) * 64 + lane * 16 + col % 16;
                total += i32::from(packed[offset]) * i32::from(x[token * cols + col]);
            }
            out[token * rows + row] = total as f32 * scales[row] * x_scales[token];
        }
    }
}

#[cfg(test)]
mod tiled_tests {
    use super::*;

    #[test]
    fn tiled_reference_matches_per_token_reference() {
        let rows = 8;
        let cols = 32;
        let mut state = 0x1234_5678_9ABC_DEF0u64;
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
        let packed = gleaph_kernels_pack::pack_rows_4(&values, rows, cols);
        let mut x = vec![0i8; 4 * cols];
        for token in 0..4 {
            for col in 0..cols {
                x[token * cols + col] = ((next() % 251) as i32 - 125) as i8;
            }
        }
        let x_scales = vec![0.5f32; 4];
        let mut tiled = vec![0f32; 4 * rows];
        gemv4_tiled_reference(&packed, &scales, &x, &x_scales, &mut tiled, rows, cols);
        let matrix = PackedMatrix {
            values: &values,
            scales: &scales,
            rows,
            cols,
        };
        for token in 0..4 {
            let mut single = vec![0f32; rows];
            gemv(
                &matrix,
                &x[token * cols..(token + 1) * cols],
                x_scales[token],
                &mut single,
            );
            for row in 0..rows {
                assert!(
                    (tiled[token * rows + row] - single[row]).abs() < 1e-3,
                    "token {token} row {row}"
                );
            }
        }
    }
}
