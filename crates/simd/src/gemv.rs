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
