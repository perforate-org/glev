//! One ModernBERT encoder layer (pre-norm attention with RoPE, optional sliding window, GLU MLP),
//! shared by the routing [`crate::model::Model`] and the [`crate::embedding::EmbeddingModel`].
//!
//! Tokens are processed in tiles of four so INT8 projections run through the packed 4x4 GEMV
//! kernel; activations are quantized per token row (dynamic symmetric INT8). An F32 projection is
//! also available, so a pack with unquantized layers can separate implementation error from
//! quantization error.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::kernels::axpy;
#[cfg(any(test, not(target_arch = "aarch64")))]
use crate::kernels::dot_f32;
use crate::kernels::{gelu, gelu_erf, gelu_tanh, gemv_f32_blocked, layer_norm, quantize_row};
use crate::tiled_gemv::PackedDense;

/// Tokens per projection tile (the packed GEMV kernel's batch).
const TILE: usize = 4;

/// The GLU activation applied to the first half of `Wi`'s output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// tanh approximation with libm's tanh (the routing model's validated path).
    GeluLibmTanh,
    /// tanh approximation (`ACT2FN["gelu_pytorch_tanh"]`).
    GeluTanh,
    /// Exact erf GELU (`ACT2FN["gelu"]`, what Hugging Face ModernBERT uses for `"gelu"`).
    GeluErf,
}

impl Activation {
    #[inline(always)]
    pub(crate) fn apply(self, value: f32) -> f32 {
        match self {
            Self::GeluLibmTanh => gelu(value),
            Self::GeluTanh => gelu_tanh(value),
            Self::GeluErf => gelu_erf(value),
        }
    }
}

/// Shape and numerics shared by every layer of one encoder.
#[derive(Clone, Copy, Debug)]
pub struct LayerSpec {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    pub activation: Activation,
}

/// A linear projection without bias: `out[rows] = W[rows][cols] · x[cols]`.
pub enum Projection {
    /// Per-row symmetric INT8 weights in the packed 4-row layout.
    Int8(PackedDense),
    /// Row-major F32 weights.
    F32 {
        rows: usize,
        cols: usize,
        weights: Vec<f32>,
    },
}

impl Projection {
    pub fn int8(values: &[i8], scales: &[f32], rows: usize, cols: usize) -> Self {
        Self::Int8(PackedDense::new(values, scales, rows, cols))
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Int8(packed) => packed.rows(),
            Self::F32 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Int8(packed) => packed.cols(),
            Self::F32 { cols, .. } => *cols,
        }
    }

    /// Projects one tile: `x` is `[TILE][cols]`, `out` is `[TILE][rows]`. Lanes at or after
    /// `valid` are padding; their outputs are unspecified.
    #[inline]
    fn apply_tile(&self, x: &[f32], valid: usize, scratch: &mut TileScratch, out: &mut [f32]) {
        match self {
            Self::Int8(packed) => {
                let cols = packed.cols();
                let quantized = &mut scratch.quantized[..TILE * cols];
                for lane in 0..TILE {
                    let row = &mut quantized[lane * cols..(lane + 1) * cols];
                    if lane < valid {
                        scratch.scales[lane] =
                            quantize_row(&x[lane * cols..(lane + 1) * cols], row);
                    } else {
                        row.fill(0);
                        scratch.scales[lane] = 1.0;
                    }
                }
                packed.gemv4(quantized, &scratch.scales, out);
            }
            Self::F32 {
                rows,
                cols,
                weights,
            } => {
                for lane in 0..valid {
                    gemv_f32_blocked(
                        weights,
                        *rows,
                        *cols,
                        &x[lane * cols..(lane + 1) * cols],
                        &mut out[lane * rows..(lane + 1) * rows],
                    );
                }
            }
        }
    }
}

struct TileScratch {
    quantized: Vec<i8>,
    scales: [f32; TILE],
}

/// Weights of one layer, borrowed from whichever model owns them.
pub struct LayerWeights<'a> {
    /// `None` for ModernBERT's layer 0, whose pre-attention norm is `nn.Identity`.
    pub attn_norm: Option<&'a [f32]>,
    pub mlp_norm: &'a [f32],
    /// `[Wqkv, Wo, Wi, Wo_mlp]`.
    pub projections: &'a [Projection; 4],
    /// Sliding attention half-window: a query attends to keys at distance `<= window`. `None` is
    /// global attention.
    pub window: Option<usize>,
}

/// Rotary position tables for one sequence length: `[seq][head_dim / 2]` cosines and sines.
pub struct Rope {
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    pub fn new(seq: usize, head_dim: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; seq * half];
        let mut sin = vec![0.0f32; seq * half];
        for token in 0..seq {
            for pair in 0..half {
                let inverse = 1.0 / crate::math::powf(theta, (2 * pair) as f32 / head_dim as f32);
                let angle = token as f32 * inverse;
                cos[token * half + pair] = crate::math::cos(angle);
                sin[token * half + pair] = crate::math::sin(angle);
            }
        }
        Self { half, cos, sin }
    }

    /// Rotates every head of `values` (`[seq][heads * head_dim]`) in place (half-split pairs).
    #[inline]
    fn apply(&self, values: &mut [f32], seq: usize, heads: usize) {
        let half = self.half;
        let head_dim = 2 * half;
        for token in 0..seq {
            for head in 0..heads {
                let base = token * heads * head_dim + head * head_dim;
                for pair in 0..half {
                    let c = self.cos[token * half + pair];
                    let s = self.sin[token * half + pair];
                    let first = values[base + pair];
                    let second = values[base + pair + half];
                    values[base + pair] = first * c - second * s;
                    values[base + pair + half] = first * s + second * c;
                }
            }
        }
    }
}

/// In-place softmax (divides by the sum; the routing model's validated variant).
#[inline]
pub(crate) fn softmax(row: &mut [f32]) {
    exp_shifted(row);
    let mut sum = 0.0;
    for value in row.iter() {
        sum += *value;
    }
    divide(row, sum);
}

/// The first half of [`softmax`]: `row[i] = exp(row[i] - max(row))`.
#[inline]
fn exp_shifted(row: &mut [f32]) {
    let max = row
        .iter()
        .fold(f32::NEG_INFINITY, |acc, value| acc.max(*value));
    for value in row.iter_mut() {
        *value -= max;
    }
    crate::math::exp_in_place(row);
}

#[inline]
fn divide(row: &mut [f32], sum: f32) {
    for value in row.iter_mut() {
        *value /= sum;
    }
}

/// [`softmax`] on four rows, bit-identical to calling it on each. Each row's sum still adds its
/// values in order from zero, but the four sums are interleaved, so they do not wait on each
/// other's additions.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
fn softmax4(rows: [&mut [f32]; 4]) {
    let mut rows = rows;
    for row in rows.iter_mut() {
        exp_shifted(row);
    }
    let shortest = rows.iter().map(|row| row.len()).min().unwrap_or(0);
    let mut sums = [0.0f32; 4];
    for index in 0..shortest {
        for (sum, row) in sums.iter_mut().zip(&rows) {
            *sum += row[index];
        }
    }
    for (sum, row) in sums.iter_mut().zip(&rows) {
        for value in &row[shortest..] {
            *sum += *value;
        }
    }
    for (row, sum) in rows.iter_mut().zip(sums) {
        divide(row, sum);
    }
}

/// `scores[key] = dot(query, keys[key]) * scale` for every key row of `keys`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn attention_scores(query: &[f32], keys: &[f32], scale: f32, scores: &mut [f32]) {
    for (score, key) in scores.iter_mut().zip(keys.chunks_exact(query.len())) {
        *score = dot_f32(query, key) * scale;
    }
}

/// aarch64 host version of the score loop: see [`neon_attention::scores`].
#[cfg(target_arch = "aarch64")]
#[inline]
fn attention_scores(query: &[f32], keys: &[f32], scale: f32, scores: &mut [f32]) {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe { neon_attention::scores(query, keys, scale, scores) }
}

/// Portable host version of the score loop: four keys at a time with independent accumulators,
/// so the additions of one dot product no longer wait on each other. Each dot keeps
/// [`dot_f32`]'s order (four lane sums over whole chunks, lanes added 0 + 1 + 2 + 3, then the
/// tail), so the scores are bit-identical to the canister's.
#[cfg(any(
    test,
    not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
#[cfg_attr(not(test), inline)]
fn attention_scores_portable(query: &[f32], keys: &[f32], scale: f32, scores: &mut [f32]) {
    let dim = query.len();
    let (query_chunks, query_tail) = query.as_chunks::<4>();
    let (score_groups, score_rest) = scores.as_chunks_mut::<4>();
    let grouped = score_groups.len();
    for (group, rows) in score_groups.iter_mut().zip(keys.chunks_exact(4 * dim)) {
        let mut acc = [[0.0f32; 4]; 4];
        let mut key_rows = rows.chunks_exact(dim).map(|row| row.as_chunks::<4>().0);
        let (Some(k0), Some(k1), Some(k2), Some(k3)) = (
            key_rows.next(),
            key_rows.next(),
            key_rows.next(),
            key_rows.next(),
        ) else {
            continue;
        };
        for ((((q, k0), k1), k2), k3) in query_chunks.iter().zip(k0).zip(k1).zip(k2).zip(k3) {
            for lane in 0..4 {
                acc[0][lane] += q[lane] * k0[lane];
                acc[1][lane] += q[lane] * k1[lane];
                acc[2][lane] += q[lane] * k2[lane];
                acc[3][lane] += q[lane] * k3[lane];
            }
        }
        for ((score, acc), row) in group.iter_mut().zip(&acc).zip(rows.chunks_exact(dim)) {
            let mut total = acc[0] + acc[1] + acc[2] + acc[3];
            for (q, k) in query_tail.iter().zip(&row[dim - query_tail.len()..]) {
                total += q * k;
            }
            *score = total * scale;
        }
    }
    let rest_keys = keys.get(grouped * 4 * dim..).unwrap_or_default();
    for (score, key) in score_rest.iter_mut().zip(rest_keys.chunks_exact(dim)) {
        *score = dot_f32(query, key) * scale;
    }
}

/// `out = sum over keys of weights[key] * values[key]`, accumulated in key order.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn attention_values(weights: &[f32], values: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    for (weight, row) in weights.iter().zip(values.chunks_exact(out.len())) {
        axpy(*weight, row, out);
    }
}

/// aarch64 host version of the value loop: see [`neon_attention::values`].
#[cfg(target_arch = "aarch64")]
#[inline]
fn attention_values(weights: &[f32], values: &[f32], out: &mut [f32]) {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe { neon_attention::values(weights, values, out) }
}

/// Portable host version of the value loop: sixteen output columns stay in registers across all
/// keys. Every column still adds `weight * value` key by key from zero, as [`axpy`] does, so the
/// result is bit-identical to the canister's.
#[cfg(any(
    test,
    not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
#[cfg_attr(not(test), inline)]
fn attention_values_portable(weights: &[f32], values: &[f32], out: &mut [f32]) {
    const COLUMNS: usize = 16;
    let dim = out.len();
    let mut start = 0;
    for chunk in out.chunks_mut(COLUMNS) {
        let width = chunk.len();
        let mut acc = [0.0f32; COLUMNS];
        for (weight, row) in weights.iter().zip(values.chunks_exact(dim)) {
            for (acc, value) in acc.iter_mut().zip(&row[start..start + width]) {
                *acc += weight * value;
            }
        }
        chunk.copy_from_slice(&acc[..width]);
        start += width;
    }
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
use {
    attention_scores_portable as attention_scores, attention_values_portable as attention_values,
};

/// The attention loops with explicit NEON vectors (`vmulq_f32` then `vaddq_f32`, never a fused
/// multiply-add), so every score and every output element is bit-identical to the canister's
/// [`dot_f32`] and [`axpy`].
#[cfg(target_arch = "aarch64")]
mod neon_attention {
    /// Whether the kernels of [`super::attend_query_groups`] take heads of `dim`: of any.
    #[inline]
    pub(super) fn serves(_dim: usize) -> bool {
        true
    }

    use std::arch::aarch64::*;

    use crate::kernels::dot_f32;

    /// Keys scored together: one accumulator vector each, enough independent additions to keep
    /// every floating-point pipe busy.
    const KEYS: usize = 16;
    /// Output vectors kept in registers by the value loop (64 columns).
    const VECTORS: usize = 16;

    /// `scores[key] = dot(query, keys[key]) * scale`. Each dot sums four lanes over the whole
    /// chunks of four, adds the lanes 0 + 1 + 2 + 3 (four keys at once after a transpose), then
    /// the tail elements in order, exactly as [`dot_f32`] does.
    ///
    /// # Safety
    /// NEON is available (aarch64 baseline). `keys` holds `scores.len()` rows of `query.len()`.
    #[inline]
    pub(super) unsafe fn scores(query: &[f32], keys: &[f32], scale: f32, scores: &mut [f32]) {
        let dim = query.len();
        assert!(
            keys.len() >= scores.len() * dim,
            "attention keys are too short"
        );
        let count = scores.len();
        let mut key = 0;
        // SAFETY: every row read is below `count * dim <= keys.len()`.
        unsafe {
            while key + KEYS <= count {
                group::<KEYS>(
                    query,
                    keys.as_ptr().add(key * dim),
                    scale,
                    &mut scores[key..],
                );
                key += KEYS;
            }
            while key + 4 <= count {
                group::<4>(
                    query,
                    keys.as_ptr().add(key * dim),
                    scale,
                    &mut scores[key..],
                );
                key += 4;
            }
        }
        for (score, row) in scores[key..]
            .iter_mut()
            .zip(keys[key * dim..].chunks_exact(dim))
        {
            *score = dot_f32(query, row) * scale;
        }
    }

    /// Scores `N` (a multiple of four) consecutive key rows starting at `rows`.
    ///
    /// # Safety
    /// `rows` points at `N` readable rows of `query.len()` floats and `out` has `N` slots.
    #[inline(always)]
    unsafe fn group<const N: usize>(query: &[f32], rows: *const f32, scale: f32, out: &mut [f32]) {
        let dim = query.len();
        let chunks = dim / 4;
        // SAFETY: loads stay inside the caller's rows and `query`; stores inside `out[..N]`.
        unsafe {
            let mut acc = [vdupq_n_f32(0.0); N];
            for chunk in 0..chunks {
                let q = vld1q_f32(query.as_ptr().add(chunk * 4));
                for (index, acc) in acc.iter_mut().enumerate() {
                    let k = vld1q_f32(rows.add(index * dim + chunk * 4));
                    *acc = vaddq_f32(*acc, vmulq_f32(q, k));
                }
            }
            for (four, acc) in acc.as_chunks::<4>().0.iter().enumerate() {
                finish4(
                    lane_sums(acc),
                    query,
                    rows.add(four * 4 * dim),
                    scale,
                    out.as_mut_ptr().add(four * 4),
                );
            }
        }
    }

    /// `out = sum over keys of weights[key] * values[key]`: every output element starts at zero
    /// and adds `weight * value` key by key, as [`axpy`](crate::kernels::axpy) does, with up to
    /// 64 columns held in registers across all keys.
    ///
    /// # Safety
    /// NEON is available (aarch64 baseline). `values` holds `weights.len()` rows of `out.len()`.
    #[inline]
    pub(super) unsafe fn values(weights: &[f32], values: &[f32], out: &mut [f32]) {
        let dim = out.len();
        assert!(
            values.len() >= weights.len() * dim,
            "attention values are too short"
        );
        let mut column = 0;
        // SAFETY: every column block read lies inside its row of `values`, every store in `out`.
        unsafe {
            while column + 4 * VECTORS <= dim {
                block::<VECTORS>(
                    weights,
                    values.as_ptr().add(column),
                    dim,
                    out.as_mut_ptr().add(column),
                );
                column += 4 * VECTORS;
            }
            while column + 16 <= dim {
                block::<4>(
                    weights,
                    values.as_ptr().add(column),
                    dim,
                    out.as_mut_ptr().add(column),
                );
                column += 16;
            }
            while column + 4 <= dim {
                block::<1>(
                    weights,
                    values.as_ptr().add(column),
                    dim,
                    out.as_mut_ptr().add(column),
                );
                column += 4;
            }
        }
        for column in column..dim {
            let mut acc = 0.0f32;
            for (weight, row) in weights.iter().zip(values.chunks_exact(dim)) {
                acc += weight * row[column];
            }
            out[column] = acc;
        }
    }

    /// Lane `j` of the result is `((acc[j][0] + acc[j][1]) + acc[j][2]) + acc[j][3]`: the lane
    /// sums of four dot products, in [`dot_f32`]'s order, after a 4 x 4 transpose.
    ///
    /// # Safety
    /// NEON is available.
    #[inline(always)]
    unsafe fn lane_sums(acc: &[float32x4_t; 4]) -> float32x4_t {
        // SAFETY: register operations only.
        unsafe {
            let t0 = vreinterpretq_f64_f32(vtrn1q_f32(acc[0], acc[1]));
            let t1 = vreinterpretq_f64_f32(vtrn2q_f32(acc[0], acc[1]));
            let t2 = vreinterpretq_f64_f32(vtrn1q_f32(acc[2], acc[3]));
            let t3 = vreinterpretq_f64_f32(vtrn2q_f32(acc[2], acc[3]));
            let lane0 = vreinterpretq_f32_f64(vzip1q_f64(t0, t2));
            let lane1 = vreinterpretq_f32_f64(vzip1q_f64(t1, t3));
            let lane2 = vreinterpretq_f32_f64(vzip2q_f64(t0, t2));
            let lane3 = vreinterpretq_f32_f64(vzip2q_f64(t1, t3));
            vaddq_f32(vaddq_f32(vaddq_f32(lane0, lane1), lane2), lane3)
        }
    }

    /// Finishes four dot products of `query` with the rows at `rows` (stride `query.len()`):
    /// adds the tail elements after the lane sums, as [`dot_f32`] does, then scales.
    ///
    /// # Safety
    /// NEON is available, `rows` points at four rows and `out` at four writable floats.
    #[inline(always)]
    unsafe fn finish4(
        mut total: float32x4_t,
        query: &[f32],
        rows: *const f32,
        scale: f32,
        out: *mut f32,
    ) {
        let dim = query.len();
        let tail = dim / 4 * 4;
        // SAFETY: the caller's bounds.
        unsafe {
            if tail < dim {
                let mut totals = [0.0f32; 4];
                vst1q_f32(totals.as_mut_ptr(), total);
                for (index, total) in totals.iter_mut().enumerate() {
                    let row = rows.add(index * dim);
                    for (column, q) in query.iter().enumerate().skip(tail) {
                        *total += q * *row.add(column);
                    }
                }
                total = vld1q_f32(totals.as_ptr());
            }
            vst1q_f32(out, vmulq_f32(total, vdupq_n_f32(scale)));
        }
    }

    /// Four queries at once: `queries` is `[4][dim]`, `keys` `[n][dim]` and `out` `[4][n]`, with
    /// `out[j][key] = dot(queries[j], keys[key]) * scale` bit-identical to [`dot_f32`]. A tile of
    /// four queries by four keys loads each key chunk once for all four queries.
    ///
    /// # Safety
    /// NEON is available (aarch64 baseline).
    #[inline]
    pub(super) unsafe fn scores4(queries: &[f32], keys: &[f32], scale: f32, out: &mut [f32]) {
        let dim = queries.len() / 4;
        let count = out.len() / 4;
        assert!(
            queries.len() == 4 * dim && out.len() == 4 * count && keys.len() >= count * dim,
            "attention tile shapes do not match"
        );
        let chunks = dim / 4;
        let q = queries.as_ptr();
        let mut key = 0;
        // SAFETY: loads stay in `queries` and the first `count` rows of `keys`; stores in `out`.
        unsafe {
            while key + 4 <= count {
                let rows = keys.as_ptr().add(key * dim);
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                for chunk in 0..chunks {
                    let k: [float32x4_t; 4] =
                        std::array::from_fn(|index| vld1q_f32(rows.add(index * dim + chunk * 4)));
                    for (query, acc) in acc.iter_mut().enumerate() {
                        let qv = vld1q_f32(q.add(query * dim + chunk * 4));
                        for (acc, k) in acc.iter_mut().zip(&k) {
                            *acc = vaddq_f32(*acc, vmulq_f32(qv, *k));
                        }
                    }
                }
                for (query, acc) in acc.iter().enumerate() {
                    finish4(
                        lane_sums(acc),
                        &queries[query * dim..(query + 1) * dim],
                        rows,
                        scale,
                        out.as_mut_ptr().add(query * count + key),
                    );
                }
                key += 4;
            }
        }
        for key in key..count {
            let row = &keys[key * dim..(key + 1) * dim];
            for (query, values) in queries.chunks_exact(dim).enumerate() {
                out[query * count + key] = dot_f32(values, row) * scale;
            }
        }
    }

    /// Four queries at once: `weights` is `[4][n]`, `values` `[n][dim]` and `out` `[4][dim]`;
    /// query `j` sums `weights[j][key] * values[key]` over its own keys `spans[j]` only, key by key
    /// from zero, as [`axpy`](crate::kernels::axpy) does. Keys every query uses are loaded once
    /// for all four; the keys only some use are added before and after them, in key order.
    ///
    /// # Safety
    /// NEON is available (aarch64 baseline).
    #[inline]
    pub(super) unsafe fn values4(
        weights: &[f32],
        spans: [(usize, usize); 4],
        values: &[f32],
        out: &mut [f32],
    ) {
        let dim = out.len() / 4;
        let count = weights.len() / 4;
        assert!(
            out.len() == 4 * dim
                && weights.len() == 4 * count
                && values.len() >= count * dim
                && spans
                    .iter()
                    .all(|&(start, end)| start <= end && end <= count),
            "attention tile shapes do not match"
        );
        let common_lo = spans.iter().map(|span| span.0).max().unwrap_or(0);
        let common_hi = spans.iter().map(|span| span.1).min().unwrap_or(0);
        if !dim.is_multiple_of(16) || common_lo >= common_hi {
            for (query, &(start, end)) in spans.iter().enumerate() {
                // SAFETY: NEON is available; `values` holds `end` rows of `dim`.
                unsafe {
                    self::values(
                        &weights[query * count + start..query * count + end],
                        &values[start * dim..end * dim],
                        &mut out[query * dim..(query + 1) * dim],
                    )
                };
            }
            return;
        }
        let w = weights.as_ptr();
        let v = values.as_ptr();
        // SAFETY: every key read is below `count` (spans checked above), every column below `dim`.
        unsafe {
            for column in (0..dim).step_by(16) {
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                let add = |acc: &mut [float32x4_t; 4], weight: float32x4_t, key: usize| {
                    let row = v.add(key * dim + column);
                    for (index, acc) in acc.iter_mut().enumerate() {
                        *acc = vaddq_f32(*acc, vmulq_f32(weight, vld1q_f32(row.add(index * 4))));
                    }
                };
                for (query, acc) in acc.iter_mut().enumerate() {
                    for key in spans[query].0..common_lo {
                        add(acc, vld1q_dup_f32(w.add(query * count + key)), key);
                    }
                }
                for key in common_lo..common_hi {
                    let row = v.add(key * dim + column);
                    let vals: [float32x4_t; 4] =
                        std::array::from_fn(|index| vld1q_f32(row.add(index * 4)));
                    for (query, acc) in acc.iter_mut().enumerate() {
                        let weight = vld1q_dup_f32(w.add(query * count + key));
                        for (acc, value) in acc.iter_mut().zip(&vals) {
                            *acc = vaddq_f32(*acc, vmulq_f32(weight, *value));
                        }
                    }
                }
                for (query, acc) in acc.iter_mut().enumerate() {
                    for key in common_hi..spans[query].1 {
                        add(acc, vld1q_dup_f32(w.add(query * count + key)), key);
                    }
                }
                for (query, acc) in acc.iter().enumerate() {
                    for (index, acc) in acc.iter().enumerate() {
                        vst1q_f32(out.as_mut_ptr().add(query * dim + column + index * 4), *acc);
                    }
                }
            }
        }
    }

    /// `4 * N` columns starting at `values` (row stride `dim`) into `out`.
    ///
    /// # Safety
    /// Every row `key < weights.len()` has `4 * N` readable floats at `values + key * dim`, and
    /// `out` has `4 * N` writable floats.
    #[inline(always)]
    unsafe fn block<const N: usize>(
        weights: &[f32],
        values: *const f32,
        dim: usize,
        out: *mut f32,
    ) {
        // SAFETY: the caller's bounds.
        unsafe {
            let mut acc = [vdupq_n_f32(0.0); N];
            for (key, weight) in weights.iter().enumerate() {
                let weight = vdupq_n_f32(*weight);
                let row = values.add(key * dim);
                for (index, acc) in acc.iter_mut().enumerate() {
                    *acc = vaddq_f32(*acc, vmulq_f32(weight, vld1q_f32(row.add(index * 4))));
                }
            }
            for (index, acc) in acc.iter().enumerate() {
                vst1q_f32(out.add(index * 4), *acc);
            }
        }
    }
}

/// The kernels of [`attend_query_groups`] with AVX-512, for heads of a multiple of 16 dimensions.
/// Rust never fuses a multiply and an add, and each keeps the order of [`dot_f32`] and
/// [`crate::kernels::axpy`], so the results are bit-identical to the canister's.
#[cfg(target_arch = "x86_64")]
mod avx512_attention {
    use std::arch::x86_64::*;
    use std::array::from_fn;

    use crate::kernels::dot_f32;

    /// Whether the CPU has what the kernels need, and they take heads of `dim`.
    #[inline]
    pub(super) fn serves(dim: usize) -> bool {
        dim.is_multiple_of(16) && std::arch::is_x86_feature_detected!("avx512f")
    }

    /// `[a, b, c, d]`, each four vectors of four 128-bit lanes, turned so that vector `i` holds
    /// lane `i` of each.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn turn_lanes([a, b, c, d]: [__m512; 4]) -> [__m512; 4] {
        let ab_low = _mm512_shuffle_f32x4::<0b01_00_01_00>(a, b);
        let ab_high = _mm512_shuffle_f32x4::<0b11_10_11_10>(a, b);
        let cd_low = _mm512_shuffle_f32x4::<0b01_00_01_00>(c, d);
        let cd_high = _mm512_shuffle_f32x4::<0b11_10_11_10>(c, d);
        [
            _mm512_shuffle_f32x4::<0b10_00_10_00>(ab_low, cd_low),
            _mm512_shuffle_f32x4::<0b11_01_11_01>(ab_low, cd_low),
            _mm512_shuffle_f32x4::<0b10_00_10_00>(ab_high, cd_high),
            _mm512_shuffle_f32x4::<0b11_01_11_01>(ab_high, cd_high),
        ]
    }

    /// `[a, b, c, d]` turned within each 128-bit lane: vector `i` holds float `i` of each.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn turn_floats([a, b, c, d]: [__m512; 4]) -> [__m512; 4] {
        let ab_low = _mm512_castps_pd(_mm512_unpacklo_ps(a, b));
        let ab_high = _mm512_castps_pd(_mm512_unpackhi_ps(a, b));
        let cd_low = _mm512_castps_pd(_mm512_unpacklo_ps(c, d));
        let cd_high = _mm512_castps_pd(_mm512_unpackhi_ps(c, d));
        [
            _mm512_castpd_ps(_mm512_unpacklo_pd(ab_low, cd_low)),
            _mm512_castpd_ps(_mm512_unpackhi_pd(ab_low, cd_low)),
            _mm512_castpd_ps(_mm512_unpacklo_pd(ab_high, cd_high)),
            _mm512_castpd_ps(_mm512_unpackhi_pd(ab_high, cd_high)),
        ]
    }

    /// `out[query][key] = dot(queries[query], keys[key]) * scale` for four queries, each with the
    /// bits of [`dot_f32`]. Four keys go at once: a 128-bit lane holds the four sums of one.
    ///
    /// # Safety
    /// The CPU supports AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn scores4(queries: &[f32], keys: &[f32], scale: f32, out: &mut [f32]) {
        let dim = queries.len() / 4;
        let count = out.len() / 4;
        assert!(
            serves(dim) && keys.len() >= count * dim,
            "scores4 operands are shorter than the keys"
        );
        let grouped = count - count % 4;
        for key in (0..grouped).step_by(4) {
            let mut acc = [_mm512_setzero_ps(); 4];
            for column in (0..dim).step_by(16) {
                // SAFETY: the keys' rows end inside `keys` (checked above).
                let rows = from_fn(|row| unsafe {
                    _mm512_loadu_ps(keys.as_ptr().add((key + row) * dim + column))
                });
                for (step, keys) in turn_lanes(rows).into_iter().enumerate() {
                    for (query, acc) in acc.iter_mut().enumerate() {
                        // SAFETY: four floats of one of the four rows of `queries`.
                        let four = unsafe {
                            _mm_loadu_ps(queries.as_ptr().add(query * dim + column + step * 4))
                        };
                        let product = _mm512_mul_ps(_mm512_broadcast_f32x4(four), keys);
                        *acc = _mm512_add_ps(*acc, product);
                    }
                }
            }
            let [first, second, third, fourth] = turn_floats(acc);
            let total = _mm512_add_ps(_mm512_add_ps(first, second), third);
            let total = _mm512_mul_ps(_mm512_add_ps(total, fourth), _mm512_set1_ps(scale));
            // A lane has one key's scores for the four queries: turned, one query's for the keys.
            let turn = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
            let mut scores = [0.0f32; 16];
            // SAFETY: `scores` is sixteen writable floats.
            unsafe { _mm512_storeu_ps(scores.as_mut_ptr(), _mm512_permutexvar_ps(turn, total)) };
            for (query, scores) in scores.as_chunks::<4>().0.iter().enumerate() {
                out[query * count + key..][..4].copy_from_slice(scores);
            }
        }
        for key in grouped..count {
            for (query, row) in queries.chunks_exact(dim).enumerate() {
                out[query * count + key] = dot_f32(row, &keys[key * dim..(key + 1) * dim]) * scale;
            }
        }
    }

    /// For each of four queries, `out[query] = sum of weights[query][key] * values[key]` over the
    /// keys of its span, added in key order from zero.
    ///
    /// # Safety
    /// The CPU supports AVX-512F.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn values4(
        weights: &[f32],
        spans: [(usize, usize); 4],
        values: &[f32],
        out: &mut [f32],
    ) {
        let dim = out.len() / 4;
        let count = weights.len() / 4;
        assert!(
            serves(dim) && values.len() >= count * dim,
            "values4 operands are shorter than the keys"
        );
        let rows = weights.chunks_exact(count).zip(out.chunks_exact_mut(dim));
        for ((weights, out), (start, end)) in rows.zip(spans) {
            let weights = &weights[start..end];
            let values = &values[start * dim..end * dim];
            let mut column = 0;
            while column + 64 <= dim {
                // SAFETY: AVX-512F, and columns inside the rows of `values` and `out`.
                unsafe { columns::<4>(weights, values, dim, column, out) };
                column += 64;
            }
            while column < dim {
                // SAFETY: as above; `dim` is a multiple of 16.
                unsafe { columns::<1>(weights, values, dim, column, out) };
                column += 16;
            }
        }
    }

    /// `N` vectors of a query's output, from `column` on, kept in registers over all the keys.
    ///
    /// # Safety
    /// The CPU supports AVX-512F, `values` holds a row of `dim` for each weight, and
    /// `column + 16 * N` is at most `dim`, the length of `out`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn columns<const N: usize>(
        weights: &[f32],
        values: &[f32],
        dim: usize,
        column: usize,
        out: &mut [f32],
    ) {
        let mut acc = [_mm512_setzero_ps(); N];
        for (key, weight) in weights.iter().enumerate() {
            let weight = _mm512_set1_ps(*weight);
            for (at, acc) in acc.iter_mut().enumerate() {
                // SAFETY: the caller's bounds.
                let value =
                    unsafe { _mm512_loadu_ps(values.as_ptr().add(key * dim + column + at * 16)) };
                *acc = _mm512_add_ps(*acc, _mm512_mul_ps(weight, value));
            }
        }
        for (at, acc) in acc.into_iter().enumerate() {
            // SAFETY: the caller's bounds.
            unsafe { _mm512_storeu_ps(out.as_mut_ptr().add(column + at * 16), acc) };
        }
    }
}

#[cfg(target_arch = "x86_64")]
use avx512_attention as group_attention;
#[cfg(target_arch = "aarch64")]
use neon_attention as group_attention;

/// The keys query `query` attends to: all of them, or those within the sliding half-window.
#[inline]
fn key_range(query: usize, seq: usize, window: Option<usize>) -> (usize, usize) {
    match window {
        Some(window) => (query.saturating_sub(window), (query + window + 1).min(seq)),
        None => (0, seq),
    }
}

/// Attention of one head: `q`, `k`, `v` and `out` are `[seq][head_dim]` and `scores` holds at
/// least `TILE * seq` floats. Every query's output is bit-identical to scoring its keys with
/// [`dot_f32`], [`softmax`] and summing `weight * value` key by key from zero (the canister's
/// order), however the queries are grouped.
#[allow(clippy::too_many_arguments)]
fn attend_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    head_dim: usize,
    window: Option<usize>,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let seq = q.len() / head_dim;
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    let first = if group_attention::serves(head_dim) {
        attend_query_groups(q, k, v, head_dim, window, scale, scores, out)
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let first = 0;
    for query in first..seq {
        let (lo, hi) = key_range(query, seq, window);
        let scores = &mut scores[..hi - lo];
        attention_scores(
            &q[query * head_dim..(query + 1) * head_dim],
            &k[lo * head_dim..hi * head_dim],
            scale,
            scores,
        );
        softmax(scores);
        attention_values(
            scores,
            &v[lo * head_dim..hi * head_dim],
            &mut out[query * head_dim..(query + 1) * head_dim],
        );
    }
}

/// The queries of [`attend_head`] four at a time, so each key and value row read from memory
/// serves four queries; returns the first query left for the one-at-a-time loop. The four
/// queries score the union of their key ranges (extra scores are computed and ignored), and each
/// query's values still add only its own keys, in key order.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn attend_query_groups(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    head_dim: usize,
    window: Option<usize>,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) -> usize {
    let seq = q.len() / head_dim;
    let mut query = 0;
    while query + TILE <= seq {
        let spans: [(usize, usize); TILE] =
            std::array::from_fn(|lane| key_range(query + lane, seq, window));
        let lo = spans.iter().map(|span| span.0).min().unwrap_or(0);
        let hi = spans.iter().map(|span| span.1).max().unwrap_or(0);
        let count = hi - lo;
        let scores = &mut scores[..TILE * count];
        let queries = query * head_dim..(query + TILE) * head_dim;
        // SAFETY: `attend_head` checked that the CPU has what the kernels need; the slices have the
        // shapes they check.
        unsafe {
            group_attention::scores4(
                &q[queries.clone()],
                &k[lo * head_dim..hi * head_dim],
                scale,
                scores,
            )
        };
        let spans = spans.map(|(start, end)| (start - lo, end - lo));
        let mut rows = scores.chunks_exact_mut(count).zip(&spans);
        let mut row = || {
            rows.next()
                .map(|(row, &(start, end))| &mut row[start..end])
                .unwrap_or_default()
        };
        softmax4([row(), row(), row(), row()]);
        // SAFETY: as above.
        unsafe {
            group_attention::values4(
                scores,
                spans,
                &v[lo * head_dim..hi * head_dim],
                &mut out[queries],
            )
        };
        query += TILE;
    }
    query
}

/// Runs one encoder layer over `x` (`[seq][hidden]`) in place. The caller guarantees the shapes:
/// `x.len() == seq * hidden`, `rope` built for at least `seq` tokens, and projections of shapes
/// `[3h, h]`, `[h, h]`, `[2f, h]`, `[h, f]`.
pub fn run_layer(
    spec: &LayerSpec,
    layer: &LayerWeights<'_>,
    x: &mut [f32],
    seq: usize,
    rope: &Rope,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports AVX2 (checked above).
        unsafe { run_layer_avx2(spec, layer, x, seq, rope) };
        return;
    }
    run_layer_body(spec, layer, x, seq, rope);
}

/// [`run_layer_body`] compiled with AVX2 so a native client's f32 loops use 256-bit vectors.
/// Rust never fuses a multiply and an add, and each lane still computes the same operations in the
/// same order, so the result is bit-identical to the baseline build and to the canister.
///
/// # Safety
/// The CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_layer_avx2(
    spec: &LayerSpec,
    layer: &LayerWeights<'_>,
    x: &mut [f32],
    seq: usize,
    rope: &Rope,
) {
    run_layer_body(spec, layer, x, seq, rope);
}

#[inline(always)]
fn run_layer_body(
    spec: &LayerSpec,
    layer: &LayerWeights<'_>,
    x: &mut [f32],
    seq: usize,
    rope: &Rope,
) {
    let hidden = spec.hidden;
    let heads = spec.heads;
    let head_dim = spec.head_dim;
    let ffn = spec.ffn;
    let [wqkv, wo, wi, wo_mlp] = layer.projections;
    let mut scratch = TileScratch {
        quantized: vec![0i8; TILE * hidden.max(ffn)],
        scales: [1.0; TILE],
    };

    // Attention input: norm, QKV projection.
    let mut q = vec![0.0f32; seq * hidden];
    let mut k = vec![0.0f32; seq * hidden];
    let mut v = vec![0.0f32; seq * hidden];
    let mut tile_in = vec![0.0f32; TILE * hidden];
    let mut qkv4 = vec![0.0f32; TILE * 3 * hidden];
    for tile in (0..seq).step_by(TILE) {
        let valid = (seq - tile).min(TILE);
        for lane in 0..valid {
            let row = &mut tile_in[lane * hidden..(lane + 1) * hidden];
            row.copy_from_slice(&x[(tile + lane) * hidden..(tile + lane + 1) * hidden]);
            if let Some(norm) = layer.attn_norm {
                layer_norm(row, norm, spec.eps);
            }
        }
        wqkv.apply_tile(&tile_in, valid, &mut scratch, &mut qkv4);
        for lane in 0..valid {
            let token = tile + lane;
            let base = lane * 3 * hidden;
            q[token * hidden..(token + 1) * hidden].copy_from_slice(&qkv4[base..base + hidden]);
            k[token * hidden..(token + 1) * hidden]
                .copy_from_slice(&qkv4[base + hidden..base + 2 * hidden]);
            v[token * hidden..(token + 1) * hidden]
                .copy_from_slice(&qkv4[base + 2 * hidden..base + 3 * hidden]);
        }
    }
    rope.apply(&mut q, seq, heads);
    rope.apply(&mut k, seq, heads);

    // Head-major attention.
    let mut qh = vec![0.0f32; heads * seq * head_dim];
    let mut kh = vec![0.0f32; heads * seq * head_dim];
    let mut vh = vec![0.0f32; heads * seq * head_dim];
    for head in 0..heads {
        for token in 0..seq {
            let src = token * hidden + head * head_dim;
            let dst = (head * seq + token) * head_dim;
            qh[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
            kh[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
            vh[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
        }
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attn = vec![0.0f32; seq * hidden];
    let mut scores = vec![0.0f32; TILE * seq];
    let mut head_out = vec![0.0f32; seq * head_dim];
    for head in 0..heads {
        let span = head * seq * head_dim..(head + 1) * seq * head_dim;
        attend_head(
            &qh[span.clone()],
            &kh[span.clone()],
            &vh[span],
            head_dim,
            layer.window,
            scale,
            &mut scores,
            &mut head_out,
        );
        for (token, row) in head_out.chunks_exact(head_dim).enumerate() {
            let dst = token * hidden + head * head_dim;
            attn[dst..dst + head_dim].copy_from_slice(row);
        }
    }

    // Attention output projection + residual.
    let mut proj4 = vec![0.0f32; TILE * hidden];
    for tile in (0..seq).step_by(TILE) {
        let valid = (seq - tile).min(TILE);
        tile_in[..valid * hidden].copy_from_slice(&attn[tile * hidden..(tile + valid) * hidden]);
        wo.apply_tile(&tile_in, valid, &mut scratch, &mut proj4);
        for (dst, add) in x[tile * hidden..(tile + valid) * hidden]
            .iter_mut()
            .zip(&proj4[..valid * hidden])
        {
            *dst += add;
        }
    }

    // GLU MLP + residual.
    let mut up4 = vec![0.0f32; TILE * 2 * ffn];
    let mut gate4 = vec![0.0f32; TILE * ffn];
    let mut down4 = vec![0.0f32; TILE * hidden];
    for tile in (0..seq).step_by(TILE) {
        let valid = (seq - tile).min(TILE);
        for lane in 0..valid {
            let row = &mut tile_in[lane * hidden..(lane + 1) * hidden];
            row.copy_from_slice(&x[(tile + lane) * hidden..(tile + lane + 1) * hidden]);
            layer_norm(row, layer.mlp_norm, spec.eps);
        }
        wi.apply_tile(&tile_in, valid, &mut scratch, &mut up4);
        for lane in 0..valid {
            let up = &up4[lane * 2 * ffn..(lane + 1) * 2 * ffn];
            let (input, gate) = up.split_at(ffn);
            for ((slot, input), gate) in gate4[lane * ffn..(lane + 1) * ffn]
                .iter_mut()
                .zip(input)
                .zip(gate)
            {
                *slot = spec.activation.apply(*input) * gate;
            }
        }
        wo_mlp.apply_tile(&gate4, valid, &mut scratch, &mut down4);
        for (dst, add) in x[tile * hidden..(tile + valid) * hidden]
            .iter_mut()
            .zip(&down4[..valid * hidden])
        {
            *dst += add;
        }
    }
}

#[cfg(test)]
mod attention_tests {
    use super::{
        attend_head, attention_scores, attention_scores_portable, attention_values,
        attention_values_portable, key_range, softmax,
    };
    use crate::kernels::{axpy, dot_f32};

    type Scores = fn(&[f32], &[f32], f32, &mut [f32]);
    type Values = fn(&[f32], &[f32], &mut [f32]);

    fn values(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                match state % 64 {
                    // Signed zeros, subnormals and large magnitudes, so lane order and signs show.
                    0 => -0.0,
                    1 => 0.0,
                    2 => f32::from_bits(1 + (state >> 40) as u32 % 1000),
                    3 => -3.0e18,
                    _ => ((state % 20_001) as f32 - 10_000.0) / 3_333.0,
                }
            })
            .collect()
    }

    /// Every host loop (the one this target runs and the portable one) against the canister's
    /// per-key `dot_f32` and `axpy`, bit for bit, at key counts that leave every remainder of the
    /// key groups, and dims with and without a tail and a partial column block.
    #[test]
    fn host_attention_loops_match_the_per_key_kernels_bit_for_bit() {
        let kernels: [(&str, Scores, Values); 2] = [
            ("dispatched", attention_scores, attention_values),
            (
                "portable",
                attention_scores_portable,
                attention_values_portable,
            ),
        ];
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (name, scores_fn, values_fn) in kernels {
            for dim in [64, 128, 84, 68, 30, 16, 3] {
                for keys in [0, 1, 3, 4, 7, 15, 16, 17, 20, 33, 129, 512] {
                    let query = values(dim as u64 * 7 + 1, dim);
                    let key_rows = values(keys as u64 * 31 + dim as u64, keys * dim);
                    let mut scores = vec![0.0f32; keys];
                    scores_fn(&query, &key_rows, 0.125, &mut scores);
                    let expected: Vec<f32> = key_rows
                        .chunks_exact(dim)
                        .map(|row| dot_f32(&query, row) * 0.125)
                        .collect();
                    assert_eq!(
                        bits(&scores),
                        bits(&expected),
                        "{name} scores dim {dim} keys {keys}"
                    );
                    // Softmax-like weights in [0, 1], with exact zeros and negative zeros.
                    let weights: Vec<f32> = values(keys as u64 + 5, keys)
                        .iter()
                        .map(|v| {
                            if v.abs() > 3.0 {
                                v.signum() * 0.0
                            } else {
                                v.abs() / 3.0
                            }
                        })
                        .collect();
                    let mut out = vec![1.0f32; dim];
                    values_fn(&weights, &key_rows, &mut out);
                    let mut expected = vec![0.0f32; dim];
                    for (weight, row) in weights.iter().zip(key_rows.chunks_exact(dim)) {
                        axpy(*weight, row, &mut expected);
                    }
                    assert_eq!(
                        bits(&out),
                        bits(&expected),
                        "{name} values dim {dim} keys {keys}"
                    );
                }
            }
        }
    }

    /// A whole head (queries grouped four at a time where a kernel takes them) against the canister's per-query
    /// order: `dot_f32` scores, softmax, then `axpy` key by key. Sequence lengths leave every
    /// remainder of the query groups; windows cover global attention, windows narrower than a
    /// group (no key shared by all four queries) and windows clipped at both ends.
    #[test]
    fn attend_head_matches_the_per_query_kernels_bit_for_bit() {
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for head_dim in [64, 80, 32, 20, 3] {
            for seq in [1, 2, 4, 5, 7, 8, 13, 40, 130] {
                for window in [None, Some(0), Some(1), Some(2), Some(3), Some(5), Some(64)] {
                    let seed = (head_dim * 1000 + seq) as u64;
                    let q = values(seed, seq * head_dim);
                    let k = values(seed + 1, seq * head_dim);
                    let v = values(seed + 2, seq * head_dim);
                    let scale = 1.0 / (head_dim as f32).sqrt();
                    let mut scores = vec![0.0f32; 4 * seq];
                    let mut out = vec![f32::NAN; seq * head_dim];
                    attend_head(&q, &k, &v, head_dim, window, scale, &mut scores, &mut out);
                    let mut expected = vec![0.0f32; seq * head_dim];
                    for query in 0..seq {
                        let (lo, hi) = key_range(query, seq, window);
                        let q_row = &q[query * head_dim..(query + 1) * head_dim];
                        let mut weights: Vec<f32> = (lo..hi)
                            .map(|key| {
                                dot_f32(q_row, &k[key * head_dim..(key + 1) * head_dim]) * scale
                            })
                            .collect();
                        softmax(&mut weights);
                        let out_row = &mut expected[query * head_dim..(query + 1) * head_dim];
                        for (weight, key) in weights.iter().zip(lo..hi) {
                            axpy(*weight, &v[key * head_dim..(key + 1) * head_dim], out_row);
                        }
                    }
                    assert_eq!(
                        bits(&out),
                        bits(&expected),
                        "head_dim {head_dim} seq {seq} window {window:?}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod numerics_tests {
    use super::{Activation, LayerSpec, LayerWeights, Projection, Rope, run_layer};

    /// Output bits of a small layer (global and sliding) with synthetic weights. When this
    /// changes, the embeddings changed: bump [`crate::embedding::EMBEDDING_NUMERICS`] and update
    /// the expected checksums here.
    #[test]
    fn layer_output_bits_match_the_numerics_revision() {
        assert_eq!(crate::embedding::EMBEDDING_NUMERICS, 2);
        let (hidden, heads, head_dim, ffn, seq) = (64, 2, 32, 96, 37);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut projection = |rows: usize, cols: usize| {
            let values: Vec<i8> = (0..rows * cols)
                .map(|_| ((next() % 255) as i32 - 127) as i8)
                .collect();
            let scales: Vec<f32> = (0..rows)
                .map(|_| 0.002 + (next() % 100) as f32 / 100_000.0)
                .collect();
            Projection::int8(&values, &scales, rows, cols)
        };
        let projections = [
            projection(3 * hidden, hidden),
            projection(hidden, hidden),
            projection(2 * ffn, hidden),
            projection(hidden, ffn),
        ];
        let norm: Vec<f32> = (0..hidden).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let spec = LayerSpec {
            hidden,
            heads,
            head_dim,
            ffn,
            eps: 1e-5,
            activation: Activation::GeluErf,
        };
        let rope = Rope::new(seq, head_dim, 160_000.0);
        let input: Vec<f32> = (0..seq * hidden)
            .map(|i| ((i * 7919 % 2001) as f32 - 1000.0) / 500.0)
            .collect();
        let mut checksums = Vec::new();
        for window in [None, Some(8)] {
            let weights = LayerWeights {
                attn_norm: Some(&norm),
                mlp_norm: &norm,
                projections: &projections,
                window,
            };
            let mut x = input.clone();
            run_layer(&spec, &weights, &mut x, seq, &rope);
            checksums.push(x.iter().fold(0u64, |sum, value| {
                sum.rotate_left(5) ^ u64::from(value.to_bits())
            }));
        }
        assert_eq!(
            checksums,
            [15_137_976_838_418_593_522, 6_031_152_557_861_677_819],
            "output bits changed: bump EMBEDDING_NUMERICS"
        );
    }
}
