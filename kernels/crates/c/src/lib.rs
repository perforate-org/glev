//! Clang-built Wasm SIMD kernels, linked through this crate's `links` metadata.
#![allow(unsafe_code)]

/// Packed INT8 GEMV, four output rows per pass.
///
/// # Safety
/// `packed` is `rows*cols` bytes in the 4-row interleaved layout, `x` has `cols` bytes,
/// `scales` has `rows` entries, and `out` has `rows` entries.
#[cfg(target_arch = "wasm32")]
pub unsafe fn gemv4(
    packed: &[i8],
    x: &[i8],
    scales: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    x_scale: f32,
) {
    #[link(name = "gleaphgemv", kind = "static")]
    unsafe extern "C" {
        fn gleaph_gemv4(
            packed: *const i8,
            x: *const i8,
            scales: *const f32,
            out: *mut f32,
            rows: i32,
            cols: i32,
            x_scale: f32,
        );
    }
    unsafe {
        gleaph_gemv4(
            packed.as_ptr(),
            x.as_ptr(),
            scales.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            cols as i32,
            x_scale,
        )
    }
}

/// Four tokens x four rows packed GEMV: `x` is `[4][cols]`, `out` is `[4][rows]`.
///
/// # Safety
/// Same layout contract as [`gemv4`], with four token rows.
#[cfg(target_arch = "wasm32")]
pub unsafe fn gemv4x4(
    packed: &[i8],
    x: &[i8],
    x_scales: &[f32],
    scales: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) {
    #[link(name = "gleaphgemv", kind = "static")]
    unsafe extern "C" {
        fn gleaph_gemv4x4(
            packed: *const i8,
            x: *const i8,
            x_scales: *const f32,
            scales: *const f32,
            out: *mut f32,
            rows: i32,
            cols: i32,
        );
    }
    unsafe {
        gleaph_gemv4x4(
            packed.as_ptr(),
            x.as_ptr(),
            x_scales.as_ptr(),
            scales.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            cols as i32,
        );
    }
}
