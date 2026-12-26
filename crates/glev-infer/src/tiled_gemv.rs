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

/// Host (non-wasm) version of the tiled reference, so native evaluation and client-side document
/// embedding over large corpora are practical. Integer accumulation makes every variant
/// bit-identical to the reference whatever the summation order: x86-64 uses the byte dot products
/// of AVX-512 VNNI when the CPU has them, otherwise `pmaddwd` (AVX2 when the CPU has it, otherwise
/// SSE2, which every x86-64 CPU has), aarch64 NEON widening multiplies,
/// and other hosts a loop the compiler vectorizes.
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
    assert!(
        packed.len() >= rows * cols
            && scales.len() >= rows
            && x.len() >= 4 * cols
            && x_scales.len() >= 4
            && out.len() >= 4 * rows,
        "gemv4 operands are shorter than rows x cols"
    );
    #[cfg(target_arch = "x86_64")]
    if host::x86::has_vnni() {
        // SAFETY: the CPU supports them (checked above), and the lengths are checked above.
        unsafe { host::x86::gemv4_vnni(packed, scales, x, x_scales, out, rows, cols) };
        return;
    }
    for block in 0..rows / 4 {
        let weights = &packed[block * chunks * 64..(block + 1) * chunks * 64];
        let sums = host::block_sums(weights, x, cols);
        for (token, sums) in sums.iter().enumerate() {
            for (lane, total) in sums.iter().enumerate() {
                let row = block * 4 + lane;
                out[token * rows + row] = *total as f32 * scales[row] * x_scales[token];
            }
        }
    }
}

/// Integer dot products of one packed 4-row block with the four token rows: `sums[token][lane]`.
/// `weights` is the block (`cols / 16` chunks of 4 x 16 bytes) and `x` is `[4][cols]`.
#[cfg(not(target_arch = "wasm32"))]
mod host {
    pub(super) fn block_sums(weights: &[i8], x: &[i8], cols: usize) -> [[i32; 4]; 4] {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the CPU supports AVX2 (checked above); `gemv4_host` checked the lengths.
                return unsafe { x86::block_sums_avx2(weights, x, cols) };
            }
            // SAFETY: SSE2 is part of the x86-64 baseline; `gemv4_host` checked the lengths.
            unsafe { x86::block_sums_sse2(weights, x, cols) }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: the CPU supports the dot product instructions (checked above);
                // `gemv4_host` checked the lengths.
                return unsafe { arm::block_sums_sdot(weights, x, cols) };
            }
            // SAFETY: NEON is part of the aarch64 baseline; `gemv4_host` checked the lengths.
            unsafe { arm::block_sums_neon(weights, x, cols) }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        portable(weights, x, cols)
    }

    #[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
    pub(super) fn portable(weights: &[i8], x: &[i8], cols: usize) -> [[i32; 4]; 4] {
        let mut sums = [[0i32; 4]; 4];
        for (token, sums) in sums.iter_mut().enumerate() {
            let x_row = &x[token * cols..(token + 1) * cols];
            for (lane, total) in sums.iter_mut().enumerate() {
                let mut acc = [0i32; 16];
                for (chunk, xs) in x_row.as_chunks::<16>().0.iter().enumerate() {
                    let base = chunk * 64 + lane * 16;
                    for ((slot, w), v) in acc.iter_mut().zip(&weights[base..base + 16]).zip(xs) {
                        *slot += i32::from(*w) * i32::from(*v);
                    }
                }
                *total = acc.iter().sum();
            }
        }
        sums
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) mod x86 {
        use std::arch::x86_64::*;

        /// Sign-extends the 16 bytes at `ptr` to two vectors of eight i16 (SSE2 only).
        #[inline(always)]
        unsafe fn widen(ptr: *const i8) -> (__m128i, __m128i) {
            // SAFETY: the caller guarantees 16 readable bytes at `ptr`.
            unsafe {
                let bytes = _mm_loadu_si128(ptr.cast());
                (
                    _mm_srai_epi16(_mm_unpacklo_epi8(bytes, bytes), 8),
                    _mm_srai_epi16(_mm_unpackhi_epi8(bytes, bytes), 8),
                )
            }
        }

        #[inline(always)]
        unsafe fn total(sum: __m128i) -> i32 {
            let mut lanes = [0i32; 4];
            // SAFETY: `lanes` is 16 writable bytes.
            unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast(), sum) };
            lanes[0]
                .wrapping_add(lanes[1])
                .wrapping_add(lanes[2])
                .wrapping_add(lanes[3])
        }

        /// # Safety
        /// `weights` holds `cols / 16 * 64` bytes and `x` holds `4 * cols` bytes.
        pub(in super::super) unsafe fn block_sums_sse2(
            weights: &[i8],
            x: &[i8],
            cols: usize,
        ) -> [[i32; 4]; 4] {
            let mut sums = [[0i32; 4]; 4];
            // SAFETY: every load reads 16 bytes inside `weights` or `x` (caller's lengths).
            unsafe {
                for pair in 0..2 {
                    let mut acc = [[_mm_setzero_si128(); 4]; 2];
                    for chunk in 0..cols / 16 {
                        let mut w = [(_mm_setzero_si128(), _mm_setzero_si128()); 4];
                        for (lane, w) in w.iter_mut().enumerate() {
                            *w = widen(weights.as_ptr().add(chunk * 64 + lane * 16));
                        }
                        for (slot, acc) in acc.iter_mut().enumerate() {
                            let token = 2 * pair + slot;
                            let (x_lo, x_hi) = widen(x.as_ptr().add(token * cols + chunk * 16));
                            for (acc, (w_lo, w_hi)) in acc.iter_mut().zip(&w) {
                                *acc = _mm_add_epi32(
                                    *acc,
                                    _mm_add_epi32(
                                        _mm_madd_epi16(*w_lo, x_lo),
                                        _mm_madd_epi16(*w_hi, x_hi),
                                    ),
                                );
                            }
                        }
                    }
                    for (slot, acc) in acc.iter().enumerate() {
                        for (lane, acc) in acc.iter().enumerate() {
                            sums[2 * pair + slot][lane] = total(*acc);
                        }
                    }
                }
            }
            sums
        }

        /// Whether the CPU has what [`gemv4_vnni`] needs.
        #[inline]
        pub(in super::super) fn has_vnni() -> bool {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vnni")
        }

        /// The whole GEMV with `vpdpbusd`: one instruction multiplies a chunk's 4 x 16 weights by
        /// one token's sixteen activations and adds the products of each row into its four i32
        /// lanes. It takes one side unsigned, so the activations go in as `x + 128`, and 128 times
        /// each row's weights, summed the same way, comes off at the end.
        ///
        /// Two blocks of rows go at once: the ten sums they keep are as many instructions as the
        /// CPU can start in the five cycles each takes, where one block's would wait on each other.
        ///
        /// # Safety
        /// The CPU supports AVX-512F and AVX-512 VNNI, and the slices have the lengths `gemv4_host`
        /// checks.
        #[target_feature(enable = "avx512f,avx512vnni")]
        pub(in super::super) unsafe fn gemv4_vnni(
            packed: &[i8],
            scales: &[f32],
            x: &[i8],
            x_scales: &[f32],
            out: &mut [f32],
            rows: usize,
            cols: usize,
        ) {
            let biased: Vec<u8> = x[..4 * cols]
                .iter()
                .map(|x| x.cast_unsigned() ^ 0x80)
                .collect();
            let blocks = rows / 4;
            let to = Output {
                scales: scales.as_ptr(),
                x_scales: [x_scales[0], x_scales[1], x_scales[2], x_scales[3]],
                out: out.as_mut_ptr(),
                rows,
            };
            // SAFETY: blocks below `blocks` lie in `packed`, `scales` and `out` (caller's lengths),
            // and `biased` holds four rows of `cols`.
            unsafe {
                for block in (0..blocks - blocks % 2).step_by(2) {
                    let sums = sums_vnni::<2>(packed.as_ptr(), &biased, block, cols);
                    for (at, sums) in sums.into_iter().enumerate() {
                        to.write(block + at, sums);
                    }
                }
                if !blocks.is_multiple_of(2) {
                    let [sums] = sums_vnni::<1>(packed.as_ptr(), &biased, blocks - 1, cols);
                    to.write(blocks - 1, sums);
                }
            }
        }

        /// The dot products of `N` blocks from `block` on: of each, four vectors, one for each
        /// token, whose four 128-bit lanes each hold a row's sum in four parts.
        ///
        /// # Safety
        /// The CPU supports AVX-512F and AVX-512 VNNI, the blocks lie in `packed`, and `biased`
        /// holds `4 * cols` bytes.
        #[inline]
        #[target_feature(enable = "avx512f,avx512vnni")]
        unsafe fn sums_vnni<const N: usize>(
            packed: *const i8,
            biased: &[u8],
            block: usize,
            cols: usize,
        ) -> [[__m512i; 4]; N] {
            let bias = _mm512_set1_epi8(i8::MIN);
            let mut acc = [[_mm512_setzero_si512(); 4]; N];
            let mut excess = [_mm512_setzero_si512(); N];
            let chunks = cols / 16;
            // SAFETY: every load reads 64 bytes of one of the blocks or 16 of `biased`.
            unsafe {
                for chunk in 0..chunks {
                    let weights: [__m512i; N] = std::array::from_fn(|at| {
                        let start = ((block + at) * chunks + chunk) * 64;
                        _mm512_loadu_si512(packed.add(start).cast())
                    });
                    for (excess, weights) in excess.iter_mut().zip(weights) {
                        *excess = _mm512_dpbusd_epi32(*excess, bias, weights);
                    }
                    for token in 0..4 {
                        let x = biased.as_ptr().add(token * cols + chunk * 16);
                        let x = _mm512_broadcast_i32x4(_mm_loadu_si128(x.cast()));
                        for (acc, weights) in acc.iter_mut().zip(weights) {
                            acc[token] = _mm512_dpbusd_epi32(acc[token], x, weights);
                        }
                    }
                }
            }
            for (acc, excess) in acc.iter_mut().zip(excess) {
                for acc in acc {
                    *acc = _mm512_sub_epi32(*acc, excess);
                }
            }
            acc
        }

        /// Where [`gemv4_vnni`] writes, and what it scales by.
        struct Output {
            scales: *const f32,
            x_scales: [f32; 4],
            out: *mut f32,
            rows: usize,
        }

        impl Output {
            /// Writes the four tokens' outputs for the rows of `block`, from its [`sums_vnni`].
            ///
            /// # Safety
            /// The CPU supports AVX-512F, `scales` holds `rows` floats and `out` four times as
            /// many, and the block's rows are below `rows`.
            #[inline]
            #[target_feature(enable = "avx512f")]
            unsafe fn write(&self, block: usize, sums: [__m512i; 4]) {
                // Adds the parts, so that each lane, a row's, has the sums of its four tokens.
                let [a, b, c, d] = sums;
                let add = |a, b| {
                    let low = _mm512_unpacklo_epi32(a, b);
                    _mm512_add_epi32(low, _mm512_unpackhi_epi32(a, b))
                };
                let (ab, cd) = (add(a, b), add(c, d));
                let by_row =
                    _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
                // Then a lane is a token's, with its four rows.
                let turn = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                let by_token = _mm512_cvtepi32_ps(_mm512_permutexvar_epi32(turn, by_row));
                let row = block * 4;
                // SAFETY: the block's four rows are inside `scales` and each quarter of `out`.
                unsafe {
                    let scales = _mm512_broadcast_f32x4(_mm_loadu_ps(self.scales.add(row)));
                    let x_scales = _mm512_castps128_ps512(_mm_loadu_ps(self.x_scales.as_ptr()));
                    let spread = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
                    let x_scales = _mm512_permutexvar_ps(spread, x_scales);
                    let scaled = _mm512_mul_ps(_mm512_mul_ps(by_token, scales), x_scales);
                    let to = |token: usize| self.out.add(token * self.rows + row);
                    _mm_storeu_ps(to(0), _mm512_extractf32x4_ps::<0>(scaled));
                    _mm_storeu_ps(to(1), _mm512_extractf32x4_ps::<1>(scaled));
                    _mm_storeu_ps(to(2), _mm512_extractf32x4_ps::<2>(scaled));
                    _mm_storeu_ps(to(3), _mm512_extractf32x4_ps::<3>(scaled));
                }
            }
        }

        /// # Safety
        /// The CPU supports AVX2, `weights` holds `cols / 16 * 64` bytes and `x` holds
        /// `4 * cols` bytes.
        #[target_feature(enable = "avx2")]
        pub(in super::super) unsafe fn block_sums_avx2(
            weights: &[i8],
            x: &[i8],
            cols: usize,
        ) -> [[i32; 4]; 4] {
            let mut acc = [[_mm256_setzero_si256(); 4]; 4];
            // SAFETY: every load reads 16 bytes inside `weights` or `x` (caller's lengths).
            unsafe {
                for chunk in 0..cols / 16 {
                    let mut w = [_mm256_setzero_si256(); 4];
                    for (lane, w) in w.iter_mut().enumerate() {
                        *w = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                            weights.as_ptr().add(chunk * 64 + lane * 16).cast(),
                        ));
                    }
                    for (token, acc) in acc.iter_mut().enumerate() {
                        let xv = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                            x.as_ptr().add(token * cols + chunk * 16).cast(),
                        ));
                        for (acc, w) in acc.iter_mut().zip(&w) {
                            *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(*w, xv));
                        }
                    }
                }
            }
            let mut sums = [[0i32; 4]; 4];
            for (sums, acc) in sums.iter_mut().zip(&acc) {
                for (total, acc) in sums.iter_mut().zip(acc) {
                    let halves = _mm_add_epi32(
                        _mm256_castsi256_si128(*acc),
                        _mm256_extracti128_si256(*acc, 1),
                    );
                    // SAFETY: SSE2 is available wherever AVX2 is.
                    *total = unsafe { super::x86::total(halves) };
                }
            }
            sums
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) mod arm {
        use std::arch::aarch64::*;

        /// `acc[i] += a[4i..4i + 4] · b[4i..4i + 4]` on signed bytes (`sdot`). `vdotq_s32` is not
        /// stable yet, so the instruction is written out.
        #[inline(always)]
        unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
            let mut acc = acc;
            // SAFETY: a pure register operation; the caller runs with `dotprod` enabled.
            unsafe {
                core::arch::asm!(
                    "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                    acc = inout(vreg) acc,
                    a = in(vreg) a,
                    b = in(vreg) b,
                    options(pure, nomem, nostack),
                );
            }
            acc
        }

        /// The block sums with `sdot`: one instruction does sixteen products and adds them into
        /// four i32 lanes, four times the work of the widening multiply pairs below. Integer sums
        /// are exact, so the result equals every other kernel's.
        ///
        /// # Safety
        /// The CPU supports `dotprod`, `weights` holds `cols / 16 * 64` bytes and `x` holds
        /// `4 * cols` bytes.
        #[target_feature(enable = "dotprod")]
        pub(in super::super) unsafe fn block_sums_sdot(
            weights: &[i8],
            x: &[i8],
            cols: usize,
        ) -> [[i32; 4]; 4] {
            let mut sums = [[0i32; 4]; 4];
            // SAFETY: every load reads 16 bytes inside `weights` or `x` (caller's lengths).
            unsafe {
                let mut acc = [[vdupq_n_s32(0); 4]; 4];
                for chunk in 0..cols / 16 {
                    let mut w = [vdupq_n_s8(0); 4];
                    for (lane, w) in w.iter_mut().enumerate() {
                        *w = vld1q_s8(weights.as_ptr().add(chunk * 64 + lane * 16));
                    }
                    for (token, acc) in acc.iter_mut().enumerate() {
                        let xv = vld1q_s8(x.as_ptr().add(token * cols + chunk * 16));
                        for (acc, w) in acc.iter_mut().zip(&w) {
                            *acc = sdot(*acc, *w, xv);
                        }
                    }
                }
                for (sums, acc) in sums.iter_mut().zip(&acc) {
                    let total = vpaddq_s32(vpaddq_s32(acc[0], acc[1]), vpaddq_s32(acc[2], acc[3]));
                    vst1q_s32(sums.as_mut_ptr(), total);
                }
            }
            sums
        }

        /// # Safety
        /// `weights` holds `cols / 16 * 64` bytes and `x` holds `4 * cols` bytes.
        pub(in super::super) unsafe fn block_sums_neon(
            weights: &[i8],
            x: &[i8],
            cols: usize,
        ) -> [[i32; 4]; 4] {
            let mut sums = [[0i32; 4]; 4];
            // SAFETY: every load reads 16 bytes inside `weights` or `x` (caller's lengths).
            unsafe {
                let mut acc = [[vdupq_n_s32(0); 4]; 4];
                for chunk in 0..cols / 16 {
                    let mut w = [vdupq_n_s8(0); 4];
                    for (lane, w) in w.iter_mut().enumerate() {
                        *w = vld1q_s8(weights.as_ptr().add(chunk * 64 + lane * 16));
                    }
                    for (token, acc) in acc.iter_mut().enumerate() {
                        let xv = vld1q_s8(x.as_ptr().add(token * cols + chunk * 16));
                        let x_lo = vget_low_s8(xv);
                        for (acc, w) in acc.iter_mut().zip(&w) {
                            // i8 x i8 products fit i16; pairs are widened into i32 before adding.
                            *acc = vpadalq_s16(*acc, vmull_s8(vget_low_s8(*w), x_lo));
                            *acc = vpadalq_s16(*acc, vmull_high_s8(*w, xv));
                        }
                    }
                }
                for (sums, acc) in sums.iter_mut().zip(&acc) {
                    for (total, acc) in sums.iter_mut().zip(acc) {
                        *total = vaddvq_s32(*acc);
                    }
                }
            }
            sums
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

    /// The host kernels against the scalar reference at the bekko shapes, extreme values included.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn host_kernel_is_bit_identical_to_the_reference() {
        let mut state = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for (rows, cols) in [
            (1152, 384),
            (384, 384),
            (2304, 384),
            (384, 1152),
            (4, 16),
            (12, 32),
        ] {
            let mut values: Vec<i8> = (0..rows * cols).map(|_| next() as i8).collect();
            let mut x: Vec<i8> = (0..4 * cols).map(|_| next() as i8).collect();
            // Worst case for 16-bit intermediates: every product is (-128) * (-128).
            values[..cols].fill(i8::MIN);
            x[..cols].fill(i8::MIN);
            let scales: Vec<f32> = (0..rows).map(|row| 0.001 + row as f32 * 1e-6).collect();
            let x_scales = [0.5f32, 0.031, 1.7, 0.0002];
            let packed = glev_kernels_pack::pack_rows_4(&values, rows, cols);
            let mut host = vec![0f32; 4 * rows];
            gemv4_host(&packed, &scales, &x, &x_scales, &mut host, rows, cols);
            let mut reference = vec![0f32; 4 * rows];
            glev_kernels_simd::gemv::gemv4_tiled_reference(
                &packed,
                &scales,
                &x,
                &x_scales,
                &mut reference,
                rows,
                cols,
            );
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&host), bits(&reference), "{rows}x{cols}");
            let block = &packed[..cols / 16 * 64];
            let portable = host::portable(block, &x, cols);
            assert_eq!(host::block_sums(block, &x, cols), portable, "{rows}x{cols}");
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: SSE2 is the x86-64 baseline; the block and `x` have the lengths.
                let sse2 = unsafe { host::x86::block_sums_sse2(block, &x, cols) };
                assert_eq!(sse2, portable, "sse2 {rows}x{cols}");
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the CPU supports AVX2 (checked above).
                    let avx2 = unsafe { host::x86::block_sums_avx2(block, &x, cols) };
                    assert_eq!(avx2, portable, "avx2 {rows}x{cols}");
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is the aarch64 baseline; the block and `x` have the lengths.
                let neon = unsafe { host::arm::block_sums_neon(block, &x, cols) };
                assert_eq!(neon, portable, "neon {rows}x{cols}");
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: the CPU supports `dotprod` (checked above).
                    let sdot = unsafe { host::arm::block_sums_sdot(block, &x, cols) };
                    assert_eq!(sdot, portable, "sdot {rows}x{cols}");
                }
            }
        }
    }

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
