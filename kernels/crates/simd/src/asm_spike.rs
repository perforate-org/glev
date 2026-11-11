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

/// Full 768-element INT8 dot product written as a Wasm assembly loop.
///
/// # Safety
/// Both pointers must be valid for 768 i8 reads.
#[cfg(all(target_arch = "wasm32", feature = "asm-spike"))]
#[unsafe(naked)]
pub unsafe extern "C" fn dot768(weights: *const i8, activations: *const i8) -> i32 {
    core::arch::naked_asm!(
        "(local $w i32)",
        "(local $x i32)",
        "(local $i i32)",
        "(local $acc v128)",
        "(local $sum i32)",
        "local.get 0",
        "local.set $w",
        "local.get 1",
        "local.set $x",
        "i32.const 0",
        "local.set $i",
        "i32.const 0",
        "i32x4.splat",
        "local.set $acc",
        "block $done",
        "  loop $loop",
        "    local.get $i",
        "i32.const 768",
        "i32.ge_u",
        "br_if $done",
        // weights[i..i+16] widened, dotted with activations[i..i+16]
        "    local.get $w",
        "local.get $i",
        "i32.add",
        "v128.load",
        "    i16x8.extend_low_i8x16_s",
        "    local.get $x",
        "local.get $i",
        "i32.add",
        "v128.load",
        "    i16x8.extend_low_i8x16_s",
        "    i32x4.dot_i16x8_s",
        "    local.get $acc",
        "i32x4.add",
        "local.set $acc",
        "    local.get $w",
        "local.get $i",
        "i32.add",
        "v128.load",
        "    i16x8.extend_high_i8x16_s",
        "    local.get $x",
        "local.get $i",
        "i32.add",
        "v128.load",
        "    i16x8.extend_high_i8x16_s",
        "    i32x4.dot_i16x8_s",
        "    local.get $acc",
        "i32x4.add",
        "local.set $acc",
        "    local.get $i",
        "i32.const 16",
        "i32.add",
        "local.set $i",
        "    br $loop",
        "  end",
        "end",
        "local.get $acc",
        "i32x4.extract_lane 0",
        "local.set $sum",
        "local.get $sum",
        "local.get $acc",
        "i32x4.extract_lane 1",
        "i32.add",
        "local.set $sum",
        "local.get $sum",
        "local.get $acc",
        "i32x4.extract_lane 2",
        "i32.add",
        "local.set $sum",
        "local.get $sum",
        "local.get $acc",
        "i32x4.extract_lane 3",
        "i32.add",
        "local.set $sum",
        "local.get $sum",
        "end",
    )
}
