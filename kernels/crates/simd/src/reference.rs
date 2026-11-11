//! Scalar reference kernels: the correctness oracle every SIMD kernel is checked against.

/// `out[row] = dot(values[row], x) * scales[row]` with no quantization of `x`.
pub fn gemv(matrix: &crate::PackedMatrix<'_>, x: &[f32], out: &mut [f32]) {
    for (row, out_row) in out.iter_mut().enumerate().take(matrix.rows) {
        let base = row * matrix.cols;
        let total: f32 = matrix.values[base..base + matrix.cols]
            .iter()
            .zip(x)
            .map(|(value, x)| f32::from(*value) * x)
            .sum();
        *out_row = total * matrix.scales[row];
    }
}
