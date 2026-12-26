//! INT8 projection and F32 support kernels used by the one-layer benchmark.

/// Per-row symmetric INT8 quantization scales (max_abs/127).
pub fn row_scales(weights: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    let mut quantized = vec![0i8; weights.len()];
    let mut scales = vec![0f32; rows];
    for (row, row_scale) in scales.iter_mut().enumerate() {
        let start = row * cols;
        let max_abs = weights[start..start + cols]
            .iter()
            .fold(0f32, |acc, value| acc.max(value.abs()));
        let scale = (max_abs / 127.0).max(1e-8);
        *row_scale = scale;
        for col in 0..cols {
            quantized[start + col] =
                (weights[start + col] / scale).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (quantized, scales)
}

/// Quantize one activation row to INT8; returns the row scale.
#[inline]
pub fn quantize_row(values: &[f32], out: &mut [i8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports AVX2 (checked above).
        return unsafe { quantize_row_avx2(values, out) };
    }
    quantize_row_body(values, out)
}

/// [`quantize_row_body`] with AVX2, thirty-two values at a time and to the same bits.
///
/// # Safety
/// The CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_avx2(values: &[f32], out: &mut [i8]) -> f32 {
    use std::arch::x86_64::*;
    let scale = row_scale(values);
    let by = _mm256_set1_ps(scale);
    let half = _mm256_set1_ps(0.5);
    // `rounded` of eight values over the scale, which are within -127 to 127 or NaN.
    let rounded8 = |values: &[f32; 8]| {
        // SAFETY: eight readable floats.
        let value = _mm256_div_ps(unsafe { _mm256_loadu_ps(values.as_ptr()) }, by);
        let whole = _mm256_cvttps_epi32(value);
        let rest = _mm256_sub_ps(value, _mm256_cvtepi32_ps(whole));
        // A comparison that holds is -1.
        let up = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(rest, half));
        let down = _mm256_cmp_ps::<_CMP_LE_OQ>(rest, _mm256_sub_ps(_mm256_setzero_ps(), half));
        let whole = _mm256_sub_epi32(whole, up);
        let whole = _mm256_add_epi32(whole, _mm256_castps_si256(down));
        let number = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_ORD_Q>(value, value));
        _mm256_and_si256(whole, number)
    };
    let (out_chunks, out_rest) = out.as_chunks_mut::<32>();
    let (chunks, rest) = values.as_chunks::<32>();
    for (out, chunk) in out_chunks.iter_mut().zip(chunks) {
        let [a, b, c, d] = chunk.as_chunks::<8>().0 else {
            continue;
        };
        let low = _mm256_packs_epi32(rounded8(a), rounded8(b));
        let high = _mm256_packs_epi32(rounded8(c), rounded8(d));
        // Packing works within each half of a vector: this puts the fours back in order.
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(low, high), order);
        // SAFETY: thirty-two writable bytes.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), bytes) };
    }
    for (slot, value) in out_rest.iter_mut().zip(rest) {
        *slot = rounded(value / scale);
    }
    scale
}

#[inline(always)]
fn quantize_row_body(values: &[f32], out: &mut [i8]) -> f32 {
    let scale = row_scale(values);
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = rounded(value / scale);
    }
    scale
}

/// What an INT8 step of a row of `values` is worth.
#[inline(always)]
fn row_scale(values: &[f32]) -> f32 {
    (max_abs(values) / 127.0).max(1e-8)
}

/// The largest magnitude in `values`, NaN aside; 0 when there is none. Sixteen lanes keep their own,
/// so that the loop becomes vectors.
#[inline(always)]
fn max_abs(values: &[f32]) -> f32 {
    let larger = |max: f32, value: f32| if value.abs() > max { value.abs() } else { max };
    let (chunks, rest) = values.as_chunks::<16>();
    let mut lanes = [0f32; 16];
    for chunk in chunks {
        for (lane, value) in lanes.iter_mut().zip(chunk) {
            *lane = larger(*lane, *value);
        }
    }
    lanes.iter().chain(rest).copied().fold(0f32, larger)
}

/// `value.round()` within -127 to 127, without `round`'s call into the math library on targets
/// that have no such instruction, so that a loop of it becomes vectors. 0 for NaN.
#[inline(always)]
fn rounded(value: f32) -> i8 {
    let whole = value as i32;
    // Exact: both are within a factor of two of each other, or `whole` is 0.
    let rest = value - whole as f32;
    let away = i32::from(rest >= 0.5) - i32::from(rest <= -0.5);
    whole.saturating_add(away).clamp(-127, 127) as i8
}

#[cfg(test)]
mod rounded_tests {
    use super::{max_abs, quantize_row, quantize_row_body, rounded};

    /// Rows whose steps end in every fraction, halves above all, and rows of odd values.
    #[test]
    fn quantize_row_gives_the_bits_of_its_portable_loop() {
        let check = |values: &[f32]| {
            let (mut row, mut portable) = (vec![1i8; values.len()], vec![2i8; values.len()]);
            let scale = quantize_row(values, &mut row);
            let expected = quantize_row_body(values, &mut portable);
            assert_eq!(scale.to_bits(), expected.to_bits(), "{values:?}");
            assert_eq!(row, portable, "{values:?}");
        };
        for len in [0, 1, 31, 32, 33, 384, 1152] {
            for step in [0.25f32, 0.1, 1.0 / 3.0] {
                let ramp: Vec<f32> = (0..len)
                    .map(|at| (at as f32 * step) % 254.0 - 127.0)
                    .collect();
                check(&ramp);
                let below: Vec<f32> = ramp.iter().map(|value| value.next_down()).collect();
                check(&below);
            }
        }
        for odd in [f32::NAN, f32::INFINITY, -0.0, 1e-30, 3e38] {
            let mut values = [1.5f32; 40];
            values[3] = odd;
            values[37] = -odd;
            check(&values);
            check(&[odd; 40]);
        }
    }

    #[test]
    fn max_abs_finds_the_largest_wherever_it_lies() {
        for len in [0, 1, 15, 16, 17, 40] {
            for at in 0..len {
                let mut values = vec![0.5f32; len];
                values[at] = -3.0;
                values[(at + 1) % len] = if len > 1 { f32::NAN } else { -3.0 };
                assert_eq!(max_abs(&values), 3.0, "{at} of {len}");
            }
            assert_eq!(max_abs(&vec![f32::NAN; len]), 0.0);
        }
    }

    #[test]
    fn rounded_is_round_clamped() {
        let expected = |value: f32| value.round().clamp(-127.0, 127.0) as i8;
        let around = |value: f32| [value.next_down(), value, value.next_up()];
        for half in -300..=300 {
            for value in around(half as f32 / 2.0) {
                assert_eq!(rounded(value), expected(value), "{value:e}");
            }
        }
        for step in -140_000..=140_000 {
            let value = step as f32 / 1_000.0;
            assert_eq!(rounded(value), expected(value), "{value:e}");
        }
        for value in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            -0.0,
        ] {
            assert_eq!(rounded(value), expected(value), "{value:e}");
        }
    }
}

/// Scalar INT8 dot product (i32 accumulator; 768-term products stay far below i32).
fn dot_scalar(left: &[i8], right: &[i8]) -> i32 {
    left.iter()
        .zip(right)
        .map(|(a, b)| i32::from(*a) * i32::from(*b))
        .sum()
}

/// INT8 dot product. wasm32 uses SIMD128 (the production target enables `+simd128`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn dot_simd(left: &[i8], right: &[i8]) -> i32 {
    use core::arch::wasm32::*;

    let chunks = left.len() / 16;
    let mut acc = i32x4_splat(0);
    for chunk in 0..chunks {
        let offset = chunk * 16;
        // SAFETY: the loop bound is left.len()/16 and both slices are at least that long.
        let a = unsafe { v128_load(left.as_ptr().add(offset) as *const v128) };
        let b = unsafe { v128_load(right.as_ptr().add(offset) as *const v128) };
        let lo = i16x8_extmul_low_i8x16(a, b);
        let hi = i16x8_extmul_high_i8x16(a, b);
        let lo_sum = i32x4_extadd_pairwise_i16x8(lo);
        let hi_sum = i32x4_extadd_pairwise_i16x8(hi);
        acc = i32x4_add(acc, i32x4_add(lo_sum, hi_sum));
    }
    let mut total = i32x4_extract_lane::<0>(acc)
        + i32x4_extract_lane::<1>(acc)
        + i32x4_extract_lane::<2>(acc)
        + i32x4_extract_lane::<3>(acc);
    for index in chunks * 16..left.len() {
        total += i32::from(left[index]) * i32::from(right[index]);
    }
    total
}

#[inline(always)]
pub fn dot_i8(left: &[i8], right: &[i8]) -> i32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        dot_simd(left, right)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        dot_scalar(left, right)
    }
}

/// INT8 matrix-vector product: `out[row] = dot(weights[row], x) * row_scale * x_scale`.
///
/// wasm32 blocks four output rows per pass and shares the widened activation vector, so each
/// weight element costs one widen + one pairwise i32 dot instead of a per-row function call.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn gemv_i8(
    weights: &[i8],
    rows: usize,
    cols: usize,
    scales: &[f32],
    x: &[i8],
    x_scale: f32,
    out: &mut [f32],
) {
    use core::arch::wasm32::*;

    let chunks = cols / 16;
    let tail = chunks * 16;
    let mut row = 0;
    while row + 4 <= rows {
        let mut acc0 = i32x4_splat(0);
        let mut acc1 = i32x4_splat(0);
        let mut acc2 = i32x4_splat(0);
        let mut acc3 = i32x4_splat(0);
        for chunk in 0..chunks {
            let offset = chunk * 16;
            // SAFETY: chunk < cols/16, weights has rows*cols, x has cols.
            let xv = unsafe { v128_load(x.as_ptr().add(offset) as *const v128) };
            let xlo = i16x8_extend_low_i8x16(xv);
            let xhi = i16x8_extend_high_i8x16(xv);
            for (which, acc) in [&mut acc0, &mut acc1, &mut acc2, &mut acc3]
                .into_iter()
                .enumerate()
            {
                let base = (row + which) * cols + offset;
                // SAFETY: base + 16 <= weights.len() by the row/cols bounds above.
                let wv = unsafe { v128_load(weights.as_ptr().add(base) as *const v128) };
                let wlo = i16x8_extend_low_i8x16(wv);
                let whi = i16x8_extend_high_i8x16(wv);
                *acc = i32x4_add(
                    *acc,
                    i32x4_add(i32x4_dot_i16x8(wlo, xlo), i32x4_dot_i16x8(whi, xhi)),
                );
            }
        }
        let mut totals = [0i32; 4];
        for (which, acc) in [acc0, acc1, acc2, acc3].into_iter().enumerate() {
            let mut total = i32x4_extract_lane::<0>(acc)
                + i32x4_extract_lane::<1>(acc)
                + i32x4_extract_lane::<2>(acc)
                + i32x4_extract_lane::<3>(acc);
            for col in tail..cols {
                total += i32::from(weights[(row + which) * cols + col]) * i32::from(x[col]);
            }
            totals[which] = total;
        }
        for which in 0..4 {
            out[row + which] = totals[which] as f32 * scales[row + which] * x_scale;
        }
        row += 4;
    }
    while row < rows {
        let start = row * cols;
        let accumulator = dot_i8(&weights[start..start + cols], &x[..cols]);
        out[row] = accumulator as f32 * scales[row] * x_scale;
        row += 1;
    }
}

/// Scalar host fallback.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn gemv_i8(
    weights: &[i8],
    rows: usize,
    cols: usize,
    scales: &[f32],
    x: &[i8],
    x_scale: f32,
    out: &mut [f32],
) {
    for row in 0..rows {
        let start = row * cols;
        let accumulator = dot_i8(&weights[start..start + cols], &x[..cols]);
        out[row] = accumulator as f32 * scales[row] * x_scale;
    }
}

/// In-place LayerNorm over one hidden row (no bias; ModernBERT layer norms are bias-free).
#[inline]
pub fn layer_norm(row: &mut [f32], weight: &[f32], eps: f32) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (variance + eps).sqrt();
    for (value, scale) in row.iter_mut().zip(weight) {
        *value = (*value - mean) * inv * scale;
    }
}

/// GELU (tanh approximation, the activation used by ModernBERT).
pub fn gelu(value: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    0.5 * value * (1.0 + crate::math::tanh(c * (value + 0.044715 * value * value * value)))
}

/// [`gelu`] with [`tanh`], which the compiler vectorizes: about 1e-7 from it, not the same bits.
#[inline(always)]
pub fn gelu_tanh(value: f32) -> f32 {
    // sqrt(2 / pi)
    const C: f32 = std::f32::consts::FRAC_2_SQRT_PI * std::f32::consts::FRAC_1_SQRT_2;
    0.5 * value * (1.0 + tanh(C * (value + 0.044715 * value * value * value)))
}

/// Hyperbolic tangent in f32 arithmetic: the rational approximation Eigen and XLA use for f32, as
/// [`erf`] is, on `x` clamped to where the exact value rounds to 1. Branch-free plain arithmetic,
/// so it vectorizes and every target computes the same bits.
#[inline(always)]
fn tanh(value: f32) -> f32 {
    let x = value.clamp(-7.905_331_6, 7.905_331_6);
    let x2 = x * x;
    let mut p = -2.760_768_5e-16f32;
    p = p * x2 + 2.000_188e-13;
    p = p * x2 + -8.604_672e-11;
    p = p * x2 + 5.122_297e-8;
    p = p * x2 + 1.485_722_4e-5;
    p = p * x2 + 6.372_619e-4;
    p = p * x2 + 4.893_524_6e-3;
    let mut q = 1.198_258_4e-6f32;
    q = q * x2 + 1.185_347_1e-4;
    q = q * x2 + 2.268_434_6e-3;
    q = q * x2 + 4.893_525e-3;
    x * p / q
}

/// Exact GELU, `x * Phi(x)` with the error function (PyTorch's default `nn.GELU()`).
#[inline(always)]
pub fn gelu_erf(value: f32) -> f32 {
    0.5 * value * (1.0 + erf(value * std::f32::consts::FRAC_1_SQRT_2))
}

/// Error function in f32 arithmetic: the rational approximation XLA and Eigen use for f32
/// (`x * P(x^2) / Q(x^2)` on `x` clamped to [-4, 4], |error| about 1e-7 against the exact value).
/// It is branch-free plain arithmetic, so the compiler vectorizes GELU over a whole activation row
/// and every target (wasm or native) computes the same bits.
#[inline(always)]
pub fn erf(value: f32) -> f32 {
    let x = value.clamp(-4.0, 4.0);
    let x2 = x * x;
    let mut p = -2.726_142_3e-10f32;
    p = p * x2 + 2.770_681_4e-8;
    p = p * x2 + -2.101_024_e-6;
    p = p * x2 + -5.692_506_4e-5;
    p = p * x2 + -7.349_906_3e-4;
    p = p * x2 + -2.954_600_1e-3;
    p = p * x2 + -1.609_603_3e-2;
    let mut q = -1.456_607_2e-5f32;
    q = q * x2 + -2.133_740_6e-4;
    q = q * x2 + -1.682_827e-3;
    q = q * x2 + -7.373_329_2e-3;
    q = q * x2 + -1.426_474e-2;
    x * p / q
}

/// In-place softmax over a score row.
pub fn softmax(row: &mut [f32]) {
    let max = row
        .iter()
        .fold(f32::NEG_INFINITY, |acc, value| acc.max(*value));
    let mut sum = 0.0;
    for value in row.iter_mut() {
        *value = crate::math::exp(*value - max);
        sum += *value;
    }
    let inv = 1.0 / sum;
    for value in row.iter_mut() {
        *value *= inv;
    }
}

/// F32 dot product in the summation order of the wasm SIMD128 kernel: four lane accumulators
/// over whole chunks, lanes added 0 + 1 + 2 + 3, then the tail in order. Native builds use it so
/// that a client and the canister produce bit-identical results.
#[cfg_attr(
    all(target_arch = "wasm32", target_feature = "simd128"),
    allow(dead_code)
)]
#[inline]
fn dot_f32_lanes(left: &[f32], right: &[f32]) -> f32 {
    let len = left.len().min(right.len());
    let (left_chunks, left_tail) = left[..len].as_chunks::<4>();
    let (right_chunks, right_tail) = right[..len].as_chunks::<4>();
    let mut acc = [0.0f32; 4];
    for (a, b) in left_chunks.iter().zip(right_chunks) {
        for lane in 0..4 {
            acc[lane] += a[lane] * b[lane];
        }
    }
    let mut total = acc[0] + acc[1] + acc[2] + acc[3];
    for (a, b) in left_tail.iter().zip(right_tail) {
        total += a * b;
    }
    total
}

/// Plain left-to-right dot product (the wasm kernel's order for rows outside a 4-row block).
fn dot_f32_sequential(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn dot_f32_simd(left: &[f32], right: &[f32]) -> f32 {
    use core::arch::wasm32::*;
    let chunks = left.len() / 4;
    let mut acc = f32x4_splat(0.0);
    for chunk in 0..chunks {
        let offset = chunk * 4;
        // SAFETY: chunk < len/4 and both slices are that long.
        let a = unsafe { v128_load(left.as_ptr().add(offset) as *const v128) };
        let b = unsafe { v128_load(right.as_ptr().add(offset) as *const v128) };
        acc = f32x4_add(acc, f32x4_mul(a, b));
    }
    let mut total = f32x4_extract_lane::<0>(acc)
        + f32x4_extract_lane::<1>(acc)
        + f32x4_extract_lane::<2>(acc)
        + f32x4_extract_lane::<3>(acc);
    for index in chunks * 4..left.len() {
        total += left[index] * right[index];
    }
    total
}

#[inline(always)]
pub fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        dot_f32_simd(left, right)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        dot_f32_lanes(left, right)
    }
}

/// `out += scale * values` over a contiguous row (used by attention AV).
#[inline(always)]
pub fn axpy(scale: f32, values: &[f32], out: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let chunks = values.len() / 4;
        let broadcast = f32x4_splat(scale);
        for chunk in 0..chunks {
            let offset = chunk * 4;
            // SAFETY: chunk < len/4 and both slices are that long.
            unsafe {
                let v = v128_load(values.as_ptr().add(offset) as *const v128);
                let o = v128_load(out.as_ptr().add(offset) as *const v128);
                v128_store(
                    out.as_mut_ptr().add(offset) as *mut v128,
                    f32x4_add(o, f32x4_mul(broadcast, v)),
                );
            }
        }
        for index in chunks * 4..values.len() {
            out[index] += scale * values[index];
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (out, value) in out.iter_mut().zip(values) {
        *out += scale * value;
    }
}

/// F32 blocked matrix-vector product (4 output rows per pass, shared activation vector).
pub fn gemv_f32_blocked(weights: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let chunks = cols / 4;
        let tail = chunks * 4;
        let mut row = 0;
        while row + 4 <= rows {
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);
            let mut acc2 = f32x4_splat(0.0);
            let mut acc3 = f32x4_splat(0.0);
            for chunk in 0..chunks {
                let offset = chunk * 4;
                // SAFETY: offset + 4 <= cols and x has cols elements.
                let xv = unsafe { v128_load(x.as_ptr().add(offset) as *const v128) };
                for (which, acc) in [&mut acc0, &mut acc1, &mut acc2, &mut acc3]
                    .into_iter()
                    .enumerate()
                {
                    let base = (row + which) * cols + offset;
                    // SAFETY: base + 4 <= weights.len() by row/cols bounds.
                    let wv = unsafe { v128_load(weights.as_ptr().add(base) as *const v128) };
                    *acc = f32x4_add(*acc, f32x4_mul(wv, xv));
                }
            }
            for (which, acc) in [acc0, acc1, acc2, acc3].into_iter().enumerate() {
                let mut total = f32x4_extract_lane::<0>(acc)
                    + f32x4_extract_lane::<1>(acc)
                    + f32x4_extract_lane::<2>(acc)
                    + f32x4_extract_lane::<3>(acc);
                for col in tail..cols {
                    total += weights[(row + which) * cols + col] * x[col];
                }
                out[row + which] = total;
            }
            row += 4;
        }
        while row < rows {
            out[row] = dot_f32_sequential(&weights[row * cols..(row + 1) * cols], x);
            row += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        // Same order as the wasm kernel: lane accumulation inside 4-row blocks, plain order for
        // the leftover rows.
        let blocked = rows - rows % 4;
        for row in 0..rows {
            let weights = &weights[row * cols..(row + 1) * cols];
            out[row] = if row < blocked {
                dot_f32_lanes(weights, &x[..cols])
            } else {
                dot_f32_sequential(weights, x)
            };
        }
    }
}

/// INT8 matrix-vector product with eight-row blocking (activation widening amortized 8x).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn gemv_i8_8rows(
    weights: &[i8],
    rows: usize,
    cols: usize,
    scales: &[f32],
    x: &[i8],
    x_scale: f32,
    out: &mut [f32],
) {
    use core::arch::wasm32::*;

    let chunks = cols / 16;
    let tail = chunks * 16;
    let x_ptr = x.as_ptr();
    let w_ptr = weights.as_ptr();
    let mut row = 0;
    while row + 8 <= rows {
        let mut acc = [i32x4_splat(0); 8];
        for chunk in 0..chunks {
            let offset = chunk * 16;
            // SAFETY: chunk < cols/16 and x has cols elements.
            let xv = unsafe { v128_load(x_ptr.add(offset) as *const v128) };
            let xlo = i16x8_extend_low_i8x16(xv);
            let xhi = i16x8_extend_high_i8x16(xv);
            for lane in 0..8 {
                let base = (row + lane) * cols + offset;
                // SAFETY: row+lane < rows and base+16 <= weights.len().
                let wv = unsafe { v128_load(w_ptr.add(base) as *const v128) };
                let wlo = i16x8_extend_low_i8x16(wv);
                let whi = i16x8_extend_high_i8x16(wv);
                acc[lane] = i32x4_add(
                    acc[lane],
                    i32x4_add(i32x4_dot_i16x8(wlo, xlo), i32x4_dot_i16x8(whi, xhi)),
                );
            }
        }
        for lane in 0..8 {
            let mut total = i32x4_extract_lane::<0>(acc[lane])
                + i32x4_extract_lane::<1>(acc[lane])
                + i32x4_extract_lane::<2>(acc[lane])
                + i32x4_extract_lane::<3>(acc[lane]);
            for col in tail..cols {
                total += i32::from(weights[(row + lane) * cols + col]) * i32::from(x[col]);
            }
            out[row + lane] = total as f32 * scales[row + lane] * x_scale;
        }
        row += 8;
    }
    while row < rows {
        let start = row * cols;
        let accumulator = dot_i8(&weights[start..start + cols], &x[..cols]);
        out[row] = accumulator as f32 * scales[row] * x_scale;
        row += 1;
    }
}

/// INT8 matrix-vector product with four explicit accumulators (no array spills).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn gemv_i8_unrolled(
    weights: &[i8],
    rows: usize,
    cols: usize,
    scales: &[f32],
    x: &[i8],
    x_scale: f32,
    out: &mut [f32],
) {
    use core::arch::wasm32::*;

    let chunks = cols / 16;
    let tail = chunks * 16;
    let x_ptr = x.as_ptr();
    let w_ptr = weights.as_ptr();
    let mut row = 0;
    while row + 4 <= rows {
        let mut acc0 = i32x4_splat(0);
        let mut acc1 = i32x4_splat(0);
        let mut acc2 = i32x4_splat(0);
        let mut acc3 = i32x4_splat(0);
        for chunk in 0..chunks {
            let offset = chunk * 16;
            // SAFETY: chunk < cols/16 and x has cols elements.
            let xv = unsafe { v128_load(x_ptr.add(offset) as *const v128) };
            let xlo = i16x8_extend_low_i8x16(xv);
            let xhi = i16x8_extend_high_i8x16(xv);
            // SAFETY: each base + 16 <= weights.len() by row/cols bounds.
            let w0 = unsafe { v128_load(w_ptr.add(row * cols + offset) as *const v128) };
            let w1 = unsafe { v128_load(w_ptr.add((row + 1) * cols + offset) as *const v128) };
            let w2 = unsafe { v128_load(w_ptr.add((row + 2) * cols + offset) as *const v128) };
            let w3 = unsafe { v128_load(w_ptr.add((row + 3) * cols + offset) as *const v128) };
            acc0 = i32x4_add(
                acc0,
                i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xlo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xhi),
                ),
            );
            acc1 = i32x4_add(
                acc1,
                i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xlo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xhi),
                ),
            );
            acc2 = i32x4_add(
                acc2,
                i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w2), xlo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w2), xhi),
                ),
            );
            acc3 = i32x4_add(
                acc3,
                i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w3), xlo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w3), xhi),
                ),
            );
        }
        let reduce = |acc: v128| -> i32 {
            i32x4_extract_lane::<0>(acc)
                + i32x4_extract_lane::<1>(acc)
                + i32x4_extract_lane::<2>(acc)
                + i32x4_extract_lane::<3>(acc)
        };
        let mut totals = [reduce(acc0), reduce(acc1), reduce(acc2), reduce(acc3)];
        for lane in 0..4 {
            for col in tail..cols {
                totals[lane] += i32::from(weights[(row + lane) * cols + col]) * i32::from(x[col]);
            }
            out[row + lane] = totals[lane] as f32 * scales[row + lane] * x_scale;
        }
        row += 4;
    }
    while row < rows {
        let start = row * cols;
        let accumulator = dot_i8(&weights[start..start + cols], &x[..cols]);
        out[row] = accumulator as f32 * scales[row] * x_scale;
        row += 1;
    }
}

/// Four-row INT8 GEMV with the 16-element chunk loop unrolled by two.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn gemv_i8_unroll2(
    weights: &[i8],
    rows: usize,
    cols: usize,
    scales: &[f32],
    x: &[i8],
    x_scale: f32,
    out: &mut [f32],
) {
    use core::arch::wasm32::*;

    let chunks = cols / 16;
    let tail = chunks * 16;
    let x_ptr = x.as_ptr();
    let w_ptr = weights.as_ptr();
    let mut row = 0;
    while row + 4 <= rows {
        let mut acc0 = i32x4_splat(0);
        let mut acc1 = i32x4_splat(0);
        let mut acc2 = i32x4_splat(0);
        let mut acc3 = i32x4_splat(0);
        let mut chunk = 0;
        while chunk + 2 <= chunks {
            let offset = chunk * 16;
            // SAFETY: chunk + 2 <= cols/16 and the activations have `cols` elements.
            let xv0 = unsafe { v128_load(x_ptr.add(offset) as *const v128) };
            let xv1 = unsafe { v128_load(x_ptr.add(offset + 16) as *const v128) };
            let x0lo = i16x8_extend_low_i8x16(xv0);
            let x0hi = i16x8_extend_high_i8x16(xv0);
            let x1lo = i16x8_extend_low_i8x16(xv1);
            let x1hi = i16x8_extend_high_i8x16(xv1);
            // SAFETY: base + 32 <= weights.len() by row/cols bounds.
            let w0 = unsafe { v128_load(w_ptr.add(row * cols + offset) as *const v128) };
            let w1 = unsafe { v128_load(w_ptr.add((row + 1) * cols + offset) as *const v128) };
            let w2 = unsafe { v128_load(w_ptr.add((row + 2) * cols + offset) as *const v128) };
            let w3 = unsafe { v128_load(w_ptr.add((row + 3) * cols + offset) as *const v128) };
            let w0b = unsafe { v128_load(w_ptr.add(row * cols + offset + 16) as *const v128) };
            let w1b =
                unsafe { v128_load(w_ptr.add((row + 1) * cols + offset + 16) as *const v128) };
            let w2b =
                unsafe { v128_load(w_ptr.add((row + 2) * cols + offset + 16) as *const v128) };
            let w3b =
                unsafe { v128_load(w_ptr.add((row + 3) * cols + offset + 16) as *const v128) };
            let mut add = |acc: &mut v128, w: v128, wb: v128| {
                let lo = i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(w), x0lo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(w), x0hi),
                );
                let hi = i32x4_add(
                    i32x4_dot_i16x8(i16x8_extend_low_i8x16(wb), x1lo),
                    i32x4_dot_i16x8(i16x8_extend_high_i8x16(wb), x1hi),
                );
                *acc = i32x4_add(*acc, i32x4_add(lo, hi));
            };
            add(&mut acc0, w0, w0b);
            add(&mut acc1, w1, w1b);
            add(&mut acc2, w2, w2b);
            add(&mut acc3, w3, w3b);
            chunk += 2;
        }
        while chunk < chunks {
            let offset = chunk * 16;
            let xv = unsafe { v128_load(x_ptr.add(offset) as *const v128) };
            let xlo = i16x8_extend_low_i8x16(xv);
            let xhi = i16x8_extend_high_i8x16(xv);
            let mut add = |acc: &mut v128, w: v128| {
                *acc = i32x4_add(
                    *acc,
                    i32x4_add(
                        i32x4_dot_i16x8(i16x8_extend_low_i8x16(w), xlo),
                        i32x4_dot_i16x8(i16x8_extend_high_i8x16(w), xhi),
                    ),
                );
            };
            add(&mut acc0, unsafe {
                v128_load(w_ptr.add(row * cols + offset) as *const v128)
            });
            add(&mut acc1, unsafe {
                v128_load(w_ptr.add((row + 1) * cols + offset) as *const v128)
            });
            add(&mut acc2, unsafe {
                v128_load(w_ptr.add((row + 2) * cols + offset) as *const v128)
            });
            add(&mut acc3, unsafe {
                v128_load(w_ptr.add((row + 3) * cols + offset) as *const v128)
            });
            chunk += 1;
        }
        let reduce = |acc: v128| -> i32 {
            i32x4_extract_lane::<0>(acc)
                + i32x4_extract_lane::<1>(acc)
                + i32x4_extract_lane::<2>(acc)
                + i32x4_extract_lane::<3>(acc)
        };
        let mut totals = [reduce(acc0), reduce(acc1), reduce(acc2), reduce(acc3)];
        for lane in 0..4 {
            for col in tail..cols {
                totals[lane] += i32::from(weights[(row + lane) * cols + col]) * i32::from(x[col]);
            }
            out[row + lane] = totals[lane] as f32 * scales[row + lane] * x_scale;
        }
        row += 4;
    }
    while row < rows {
        let start = row * cols;
        let accumulator = dot_i8(&weights[start..start + cols], &x[..cols]);
        out[row] = accumulator as f32 * scales[row] * x_scale;
        row += 1;
    }
}

/// Two-token INT8 GEMV: weights are loaded once per row block and shared by both token rows,
/// which is the token-tiling IC-Imajev describes as "weight reads shared across multiple outputs".
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn gemv_i8_batch2(
    weights: &[i8],
    rows: usize,
    cols: usize,
    scales: &[f32],
    x: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
) {
    use core::arch::wasm32::*;

    let chunks = cols / 16;
    let tail = chunks * 16;
    let w_ptr = weights.as_ptr();
    let x_ptr = x.as_ptr();
    let mut row = 0;
    while row + 4 <= rows {
        let mut acc = [i32x4_splat(0); 8];
        for chunk in 0..chunks {
            let offset = chunk * 16;
            // SAFETY: chunk < cols/16; weights has rows*cols; x has 2*cols.
            let w0 = unsafe { v128_load(w_ptr.add(row * cols + offset) as *const v128) };
            let w1 = unsafe { v128_load(w_ptr.add((row + 1) * cols + offset) as *const v128) };
            let w2 = unsafe { v128_load(w_ptr.add((row + 2) * cols + offset) as *const v128) };
            let w3 = unsafe { v128_load(w_ptr.add((row + 3) * cols + offset) as *const v128) };
            for token in 0..2 {
                let xv = unsafe { v128_load(x_ptr.add(token * cols + offset) as *const v128) };
                let xlo = i16x8_extend_low_i8x16(xv);
                let xhi = i16x8_extend_high_i8x16(xv);
                let mut apply = |index: usize, w: v128| {
                    acc[index] = i32x4_add(
                        acc[index],
                        i32x4_add(
                            i32x4_dot_i16x8(i16x8_extend_low_i8x16(w), xlo),
                            i32x4_dot_i16x8(i16x8_extend_high_i8x16(w), xhi),
                        ),
                    );
                };
                apply(token * 4, w0);
                apply(token * 4 + 1, w1);
                apply(token * 4 + 2, w2);
                apply(token * 4 + 3, w3);
            }
        }
        let reduce = |acc: v128| -> i32 {
            i32x4_extract_lane::<0>(acc)
                + i32x4_extract_lane::<1>(acc)
                + i32x4_extract_lane::<2>(acc)
                + i32x4_extract_lane::<3>(acc)
        };
        for token in 0..2 {
            for lane in 0..4 {
                out[token * rows + row + lane] =
                    reduce(acc[token * 4 + lane]) as f32 * scales[row + lane] * x_scales[token];
            }
            for lane in 0..4 {
                for col in tail..cols {
                    out[token * rows + row + lane] +=
                        (i32::from(weights[(row + lane) * cols + col])
                            * i32::from(x[token * cols + col])) as f32
                            * scales[row + lane]
                            * x_scales[token];
                }
            }
        }
        row += 4;
    }
    while row < rows {
        for token in 0..2 {
            let start = row * cols;
            let accumulator = dot_i8(
                &weights[start..start + cols],
                &x[token * cols..(token + 1) * cols],
            );
            out[token * rows + row] = accumulator as f32 * scales[row] * x_scales[token];
        }
        row += 1;
    }
}

/// Two tokens x four rows with eight explicitly named accumulators (no array indexing, which
/// spills on wasm) and pre-packed weight rows assumed contiguous.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn gemv_i8_batch2_explicit(
    weights: &[i8],
    rows: usize,
    cols: usize,
    scales: &[f32],
    x: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
) {
    use core::arch::wasm32::*;

    let chunks = cols / 16;
    let w_ptr = weights.as_ptr();
    let x0_ptr = x.as_ptr();
    // SAFETY: x has 2*cols elements; the second token starts at cols.
    let x1_ptr = unsafe { x.as_ptr().add(cols) };
    let mut row = 0;
    while row + 4 <= rows {
        let mut a00 = i32x4_splat(0);
        let mut a01 = i32x4_splat(0);
        let mut a02 = i32x4_splat(0);
        let mut a03 = i32x4_splat(0);
        let mut a10 = i32x4_splat(0);
        let mut a11 = i32x4_splat(0);
        let mut a12 = i32x4_splat(0);
        let mut a13 = i32x4_splat(0);
        for chunk in 0..chunks {
            let offset = chunk * 16;
            // SAFETY: chunk < cols/16; weight rows are row..row+4.
            let w0 = unsafe { v128_load(w_ptr.add(row * cols + offset) as *const v128) };
            let w1 = unsafe { v128_load(w_ptr.add((row + 1) * cols + offset) as *const v128) };
            let w2 = unsafe { v128_load(w_ptr.add((row + 2) * cols + offset) as *const v128) };
            let w3 = unsafe { v128_load(w_ptr.add((row + 3) * cols + offset) as *const v128) };
            let w0l = i16x8_extend_low_i8x16(w0);
            let w0h = i16x8_extend_high_i8x16(w0);
            let w1l = i16x8_extend_low_i8x16(w1);
            let w1h = i16x8_extend_high_i8x16(w1);
            let w2l = i16x8_extend_low_i8x16(w2);
            let w2h = i16x8_extend_high_i8x16(w2);
            let w3l = i16x8_extend_low_i8x16(w3);
            let w3h = i16x8_extend_high_i8x16(w3);
            let x0 = unsafe { v128_load(x0_ptr.add(offset) as *const v128) };
            let x1 = unsafe { v128_load(x1_ptr.add(offset) as *const v128) };
            let x0l = i16x8_extend_low_i8x16(x0);
            let x0h = i16x8_extend_high_i8x16(x0);
            let x1l = i16x8_extend_low_i8x16(x1);
            let x1h = i16x8_extend_high_i8x16(x1);
            a00 = i32x4_add(
                a00,
                i32x4_add(i32x4_dot_i16x8(w0l, x0l), i32x4_dot_i16x8(w0h, x0h)),
            );
            a01 = i32x4_add(
                a01,
                i32x4_add(i32x4_dot_i16x8(w1l, x0l), i32x4_dot_i16x8(w1h, x0h)),
            );
            a02 = i32x4_add(
                a02,
                i32x4_add(i32x4_dot_i16x8(w2l, x0l), i32x4_dot_i16x8(w2h, x0h)),
            );
            a03 = i32x4_add(
                a03,
                i32x4_add(i32x4_dot_i16x8(w3l, x0l), i32x4_dot_i16x8(w3h, x0h)),
            );
            a10 = i32x4_add(
                a10,
                i32x4_add(i32x4_dot_i16x8(w0l, x1l), i32x4_dot_i16x8(w0h, x1h)),
            );
            a11 = i32x4_add(
                a11,
                i32x4_add(i32x4_dot_i16x8(w1l, x1l), i32x4_dot_i16x8(w1h, x1h)),
            );
            a12 = i32x4_add(
                a12,
                i32x4_add(i32x4_dot_i16x8(w2l, x1l), i32x4_dot_i16x8(w2h, x1h)),
            );
            a13 = i32x4_add(
                a13,
                i32x4_add(i32x4_dot_i16x8(w3l, x1l), i32x4_dot_i16x8(w3h, x1h)),
            );
        }
        let reduce = |acc: v128| -> i32 {
            i32x4_extract_lane::<0>(acc)
                + i32x4_extract_lane::<1>(acc)
                + i32x4_extract_lane::<2>(acc)
                + i32x4_extract_lane::<3>(acc)
        };
        for token in 0..2 {
            let accs = if token == 0 {
                [a00, a01, a02, a03]
            } else {
                [a10, a11, a12, a13]
            };
            for lane in 0..4 {
                out[token * rows + row + lane] =
                    reduce(accs[lane]) as f32 * scales[row + lane] * x_scales[token];
            }
            for lane in 0..4 {
                for col in cols / 16 * 16..cols {
                    out[token * rows + row + lane] +=
                        (i32::from(weights[(row + lane) * cols + col])
                            * i32::from(x[token * cols + col])) as f32
                            * scales[row + lane]
                            * x_scales[token];
                }
            }
        }
        row += 4;
    }
    while row < rows {
        for token in 0..2 {
            let start = row * cols;
            let accumulator = dot_i8(
                &weights[start..start + cols],
                &x[token * cols..(token + 1) * cols],
            );
            out[token * rows + row] = accumulator as f32 * scales[row] * x_scales[token];
        }
        row += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_and_scalar_dots_agree() {
        let left: Vec<i8> = (0..768)
            .map(|i| ((i * 37 + 11) % 251 - 125) as i8)
            .collect();
        let right: Vec<i8> = (0..768).map(|i| ((i * 53 + 7) % 251 - 125) as i8).collect();
        assert_eq!(dot_i8(&left, &right), dot_scalar(&left, &right));
    }

    fn values(len: usize, seed: u32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                (((i as u32).wrapping_mul(2_654_435_761) ^ seed) % 20_011) as f32 / 977.0 - 10.0
            })
            .collect()
    }

    /// The wasm SIMD128 order written out: four lanes, lanes added in order, tail last.
    fn lane_order(left: &[f32], right: &[f32]) -> f32 {
        let mut lanes = [0.0f32; 4];
        let whole = left.len() / 4 * 4;
        for index in 0..whole {
            lanes[index % 4] += left[index] * right[index];
        }
        let mut total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
        for index in whole..left.len() {
            total += left[index] * right[index];
        }
        total
    }

    #[test]
    fn f32_dot_follows_the_simd_lane_order() {
        for len in [1, 3, 4, 7, 64, 383, 384, 1152] {
            let left = values(len, 1);
            let right = values(len, 2);
            assert_eq!(
                dot_f32(&left, &right).to_bits(),
                lane_order(&left, &right).to_bits()
            );
        }
    }

    #[test]
    fn f32_gemv_uses_lanes_in_blocks_and_plain_order_for_leftover_rows() {
        let (rows, cols) = (7, 389);
        let weights = values(rows * cols, 3);
        let x = values(cols, 4);
        let mut out = vec![0.0; rows];
        gemv_f32_blocked(&weights, rows, cols, &x, &mut out);
        for (row, value) in out.iter().enumerate() {
            let w = &weights[row * cols..(row + 1) * cols];
            let expected = if row < 4 {
                lane_order(w, &x)
            } else {
                w.iter().zip(&x).map(|(a, b)| a * b).sum()
            };
            assert_eq!(value.to_bits(), expected.to_bits(), "row {row}");
        }
    }
}

#[cfg(test)]
mod erf_tests {
    use super::erf;

    /// The previous f64 Numerical Recipes fit (relative error below 1.2e-7) as the oracle.
    fn erf_f64(x: f64) -> f64 {
        let z = x.abs();
        let t = 1.0 / (1.0 + 0.5 * z);
        let poly = -z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77))))))));
        let erfc = t * poly.exp();
        if x >= 0.0 { 1.0 - erfc } else { erfc - 1.0 }
    }

    #[test]
    fn erf_matches_the_f64_fit_to_f32_precision() {
        let mut worst = 0.0f64;
        for step in -80_000..=80_000 {
            let x = step as f32 / 10_000.0;
            let error = (f64::from(erf(x)) - erf_f64(f64::from(x))).abs();
            worst = worst.max(error);
        }
        assert!(worst < 5e-7, "max |error| {worst}");
        assert_eq!(erf(0.0), 0.0);
        assert_eq!(erf(100.0), erf(4.0));
        assert!(erf(f32::NAN).is_nan());
        eprintln!("erf max |error| {worst:e}");
    }
}

#[cfg(test)]
mod tanh_tests {
    use super::{gelu, gelu_tanh, tanh};

    #[test]
    fn tanh_and_its_gelu_match_libm_to_f32_precision() {
        let mut worst = (0.0f32, 0.0f32);
        for step in -40_000..=40_000 {
            let x = step as f32 / 2_000.0;
            worst.0 = worst.0.max((tanh(x) - crate::math::tanh(x)).abs());
            worst.1 = worst
                .1
                .max((gelu_tanh(x) - gelu(x)).abs() / x.abs().max(1.0));
        }
        assert!(worst.0 < 4e-7, "tanh is {} off", worst.0);
        assert!(worst.1 < 4e-7, "gelu_tanh is {} off", worst.1);
    }
}
