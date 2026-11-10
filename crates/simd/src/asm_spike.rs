//! Spike: hand-written Wasm SIMD inside a `#[unsafe(naked)]` Rust function (`naked_asm!`).
//! Nightly-only; compiled only for wasm32. Kept behind its own module so the portable kernel
//! path and tests build on stable hosts.

#![allow(unsafe_code)]

/// Returns `dot(weights[0..16], activations[0..16])` as i32.
///
/// # Safety
/// Both pointers must be valid for 16 i8 reads.
#[cfg(all(target_arch = "wasm32", feature = "asm-spike"))]
#[unsafe(naked)]
pub unsafe extern "C" fn dot16(weights: *const i8, activations: *const i8) -> i32 {
    core::arch::naked_asm!(
        // locals: x (v128), w (v128)
        "(local $x v128)",
        "(local $w v128)",
        "local.get 1",
        "v128.load",
        "local.set $x",
        "local.get 0",
        "v128.load",
        "local.set $w",
        "local.get $w",
        "i16x8.extend_low_i8x16_s",
        "local.get $x",
        "i16x8.extend_low_i8x16_s",
        "i32x4.dot_i16x8_s",
        "local.get $w",
        "i16x8.extend_high_i8x16_s",
        "local.get $x",
        "i16x8.extend_high_i8x16_s",
        "i32x4.dot_i16x8_s",
        "i32x4.add",
        "i32x4.extract_lane 0",
        "end",
    )
}
