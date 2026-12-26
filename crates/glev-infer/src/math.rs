//! Transcendental functions with one implementation on every target.
//!
//! `f32::exp` and friends call the platform libm on native targets but the compiler-builtins
//! port of musl libm on wasm32, so the canister and a native client disagree in the last ulp.
//! INT8 activation quantization can amplify that into visible embedding differences, so all
//! inference code goes through the `libm` crate here instead.

#[inline]
pub fn exp(value: f32) -> f32 {
    libm::expf(value)
}

#[inline]
pub fn exp_f64(value: f64) -> f64 {
    libm::exp(value)
}

#[inline]
pub fn tanh(value: f32) -> f32 {
    libm::tanhf(value)
}

#[inline]
pub fn powf(base: f32, exponent: f32) -> f32 {
    libm::powf(base, exponent)
}

#[inline]
pub fn sin(value: f32) -> f32 {
    libm::sinf(value)
}

#[inline]
pub fn cos(value: f32) -> f32 {
    libm::cosf(value)
}

/// `values[i] = exp(values[i])` for every element, bit-identical to [`exp`] on every input.
///
/// aarch64 hosts evaluate four lanes at once with NEON, and x86-64 ones with AVX2 eight, following
/// `libm::expf` (FreeBSD's `e_expf.c`) operation by operation in f32 without fused multiply-adds;
/// lanes outside its main range (`|x| >= 87.34`, NaN) go through [`exp`] itself. Other targets,
/// the canister included, call [`exp`] per element.
#[inline]
pub fn exp_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { neon_exp::exp_in_place(values) };
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports AVX2 (checked above).
        unsafe { avx2_exp::exp_in_place(values) };
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for value in values {
        *value = exp(*value);
    }
}

/// `libm::expf`'s constants.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[allow(clippy::excessive_precision)] // The literals are `libm::expf`'s, digit for digit.
mod expf {
    pub(super) const LN2_HI: f32 = 6.9314575195e-01;
    pub(super) const LN2_LO: f32 = 1.4286067653e-06;
    pub(super) const INV_LN2: f32 = 1.4426950216e+00;
    pub(super) const P1: f32 = 1.6666625440e-1;
    pub(super) const P2: f32 = -2.7667332906e-3;
    /// `|x|` bits from which `libm::expf` takes its overflow, underflow and NaN branches.
    pub(super) const SPECIAL: u32 = 0x42ae_ac50;
    /// `|x|` bits over which it takes a multiple of ln 2 from `x`: 0.5 ln 2.
    pub(super) const NEAR: u32 = 0x3eb1_7218;
    /// `|x|` bits over which it rounds to find which multiple: 1.5 ln 2.
    pub(super) const FAR: u32 = 0x3f85_1592;
    /// `|x|` bits up to which it answers `1 + x`: 2^-14.
    pub(super) const TINY: u32 = 0x3900_0000;
}

#[cfg(target_arch = "x86_64")]
mod avx2_exp {
    use std::arch::x86_64::*;

    use super::expf::{FAR, INV_LN2, LN2_HI, LN2_LO, NEAR, P1, P2, SPECIAL, TINY};

    /// # Safety
    /// The CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn exp_in_place(values: &mut [f32]) {
        let (chunks, tail) = values.as_chunks_mut::<8>();
        for chunk in chunks {
            let input = *chunk;
            // SAFETY: both pointers are to eight floats.
            let special = unsafe {
                let (y, special) = exp8(_mm256_loadu_ps(input.as_ptr()));
                _mm256_storeu_ps(chunk.as_mut_ptr(), y);
                _mm256_movemask_epi8(special) != 0
            };
            if special {
                for (value, input) in chunk.iter_mut().zip(input) {
                    if input.to_bits() & 0x7fff_ffff >= SPECIAL {
                        *value = super::exp(input);
                    }
                }
            }
        }
        for value in tail {
            *value = super::exp(*value);
        }
    }

    /// `libm::expf` on eight lanes for `|x| < 87.34`; the mask marks the other lanes, whose
    /// results are unspecified. The steps are those of `neon_exp::exp4`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn exp8(x: __m256) -> (__m256, __m256i) {
        let word = |bits: u32| _mm256_set1_epi32(bits.cast_signed());
        let bits = _mm256_castps_si256(x);
        // Without the sign bit, so a signed comparison orders them as an unsigned one would.
        let abs = _mm256_and_si256(bits, word(0x7fff_ffff));
        let over = |limit: u32| _mm256_cmpgt_epi32(abs, word(limit));
        let special = over(SPECIAL - 1);

        // The sign of `x` on one half, and on the integer 1.
        let sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0));
        let half = _mm256_or_ps(_mm256_set1_ps(0.5), sign);
        let scaled = _mm256_mul_ps(_mm256_set1_ps(INV_LN2), x);
        let k_far = _mm256_cvttps_epi32(_mm256_add_ps(scaled, half));
        let k_near = _mm256_or_si256(_mm256_srai_epi32::<31>(bits), _mm256_set1_epi32(1));
        let k = _mm256_blendv_epi8(k_near, k_far, over(FAR));
        let k = _mm256_and_si256(k, over(NEAR));

        let kf = _mm256_cvtepi32_ps(k);
        let hi = _mm256_sub_ps(x, _mm256_mul_ps(kf, _mm256_set1_ps(LN2_HI)));
        let lo = _mm256_mul_ps(kf, _mm256_set1_ps(LN2_LO));
        let r = _mm256_sub_ps(hi, lo);

        let rr = _mm256_mul_ps(r, r);
        let poly = _mm256_add_ps(_mm256_set1_ps(P1), _mm256_mul_ps(rr, _mm256_set1_ps(P2)));
        let c = _mm256_sub_ps(r, _mm256_mul_ps(rr, poly));
        let ratio = _mm256_div_ps(_mm256_mul_ps(r, c), _mm256_sub_ps(_mm256_set1_ps(2.0), c));
        let one = _mm256_set1_ps(1.0);
        let y = _mm256_add_ps(one, _mm256_add_ps(_mm256_sub_ps(ratio, lo), hi));
        let scale = _mm256_slli_epi32::<23>(_mm256_add_epi32(k, _mm256_set1_epi32(127)));
        let y = _mm256_mul_ps(y, _mm256_castsi256_ps(scale));

        let tiny = _mm256_add_ps(one, x);
        let y = _mm256_blendv_ps(tiny, y, _mm256_castsi256_ps(over(TINY)));
        (y, special)
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_exp {
    use std::arch::aarch64::*;

    use super::expf::{FAR, INV_LN2, LN2_HI, LN2_LO, NEAR, P1, P2, SPECIAL, TINY};

    /// # Safety
    /// NEON is available (aarch64 baseline).
    #[inline]
    pub(super) unsafe fn exp_in_place(values: &mut [f32]) {
        let (chunks, tail) = values.as_chunks_mut::<4>();
        for chunk in chunks {
            let input = *chunk;
            // SAFETY: `chunk` is four floats; NEON is available.
            let special = unsafe {
                let (y, special) = exp4(vld1q_f32(input.as_ptr()));
                vst1q_f32(chunk.as_mut_ptr(), y);
                vmaxvq_u32(special) != 0
            };
            if special {
                for (value, input) in chunk.iter_mut().zip(input) {
                    if input.to_bits() & 0x7fff_ffff >= SPECIAL {
                        *value = super::exp(input);
                    }
                }
            }
        }
        for value in tail {
            *value = super::exp(*value);
        }
    }

    /// `libm::expf` on four lanes for `|x| < 87.34`; the mask marks the other lanes, whose
    /// results are unspecified.
    ///
    /// # Safety
    /// NEON is available (aarch64 baseline).
    #[inline(always)]
    unsafe fn exp4(x: float32x4_t) -> (float32x4_t, uint32x4_t) {
        // SAFETY: register operations only.
        unsafe {
            let bits = vreinterpretq_u32_f32(x);
            let abs = vandq_u32(bits, vdupq_n_u32(0x7fff_ffff));
            let negative = vcltq_s32(vreinterpretq_s32_u32(bits), vdupq_n_s32(0));
            let special = vcgeq_u32(abs, vdupq_n_u32(SPECIAL));

            // k: |x| > 1.5 ln2 rounds INV_LN2 * x +- 0.5 toward zero; 0.5 ln2 < |x| <= 1.5 ln2
            // gives +-1; smaller |x| gives 0.
            let half = vbslq_f32(negative, vdupq_n_f32(-0.5), vdupq_n_f32(0.5));
            let k_far = vcvtq_s32_f32(vaddq_f32(vmulq_f32(vdupq_n_f32(INV_LN2), x), half));
            let k_near = vbslq_s32(negative, vdupq_n_s32(-1), vdupq_n_s32(1));
            let far = vcgtq_u32(abs, vdupq_n_u32(FAR));
            let near = vcgtq_u32(abs, vdupq_n_u32(NEAR));
            let k = vandq_s32(vbslq_s32(far, k_far, k_near), vreinterpretq_s32_u32(near));

            // With k = 0 these are hi = x - 0 = x, lo = 0 and x unchanged, the same values
            // `libm::expf` uses for 2^-14 < |x| <= 0.5 ln2.
            let kf = vcvtq_f32_s32(k);
            let hi = vsubq_f32(x, vmulq_f32(kf, vdupq_n_f32(LN2_HI)));
            let lo = vmulq_f32(kf, vdupq_n_f32(LN2_LO));
            let r = vsubq_f32(hi, lo);

            let rr = vmulq_f32(r, r);
            let poly = vaddq_f32(vdupq_n_f32(P1), vmulq_f32(rr, vdupq_n_f32(P2)));
            let c = vsubq_f32(r, vmulq_f32(rr, poly));
            let ratio = vdivq_f32(vmulq_f32(r, c), vsubq_f32(vdupq_n_f32(2.0), c));
            let y = vaddq_f32(vdupq_n_f32(1.0), vaddq_f32(vsubq_f32(ratio, lo), hi));
            // scalbnf(y, k) is one multiplication by 2^k for |k| <= 126; k = 0 multiplies by 1.
            let scale = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k, vdupq_n_s32(127))));
            let y = vmulq_f32(y, scale);

            // |x| <= 2^-14: 1 + x.
            let tiny = vcleq_u32(abs, vdupq_n_u32(TINY));
            let y = vbslq_f32(tiny, vaddq_f32(vdupq_n_f32(1.0), x), y);
            (y, special)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{exp, exp_in_place};

    fn check(inputs: &[f32]) {
        let mut values = inputs.to_vec();
        exp_in_place(&mut values);
        for (input, value) in inputs.iter().zip(&values) {
            assert_eq!(
                value.to_bits(),
                exp(*input).to_bits(),
                "exp({input:e}) bits {:#010x}",
                input.to_bits()
            );
        }
    }

    /// Branch edges, specials and a stride through every bit pattern.
    #[test]
    fn exp_in_place_matches_libm_on_edges_and_a_sample() {
        let mut inputs = vec![
            0.0f32,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
        ];
        for edge in [
            0x3900_0000u32,
            0x3eb1_7218,
            0x3f85_1592,
            0x42ae_ac50,
            0x42b1_7218,
            0x42cf_f1b5,
        ] {
            for bits in edge - 3..=edge + 3 {
                inputs.push(f32::from_bits(bits));
                inputs.push(-f32::from_bits(bits));
            }
        }
        inputs.extend((0..=u32::MAX).step_by(9_973).map(f32::from_bits));
        check(&inputs);
    }

    /// Every one of the 2^32 inputs (a few seconds on eight cores): `cargo test --release -p
    /// glev-infer exp_in_place_matches_libm_on_every_input -- --ignored`.
    #[test]
    #[ignore = "exhaustive; run by hand after changing exp_in_place"]
    fn exp_in_place_matches_libm_on_every_input() {
        const BLOCK: u64 = 1 << 16;
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
        let blocks = (1u64 << 32) / BLOCK;
        std::thread::scope(|scope| {
            for thread in 0..threads {
                scope.spawn(move || {
                    let mut inputs = vec![0.0f32; BLOCK as usize];
                    let mut values = vec![0.0f32; BLOCK as usize];
                    for block in (thread..blocks).step_by(threads as usize) {
                        for (offset, input) in inputs.iter_mut().enumerate() {
                            *input = f32::from_bits((block * BLOCK) as u32 + offset as u32);
                        }
                        values.copy_from_slice(&inputs);
                        exp_in_place(&mut values);
                        for (input, value) in inputs.iter().zip(&values) {
                            assert_eq!(
                                value.to_bits(),
                                exp(*input).to_bits(),
                                "bits {:#010x}",
                                input.to_bits()
                            );
                        }
                    }
                });
            }
        });
    }
}
