//! Scalar reference kernels: the correctness oracle every SIMD kernel is checked against.

/// `out[row] = dot(values[row], x) * scales[row]` with no quantization of `x`.
pub fn gemv(matrix: &crate::PackedMatrix<'_>, x: &[f32], out: &mut [f32]) {
    for row in 0..matrix.rows {
        let base = row * matrix.cols;
        let mut total = 0.0f32;
        for col in 0..matrix.cols {
            total += f32::from(matrix.values[base + col]) * x[col];
        }
        out[row] = total * matrix.scales[row];
    }
}
