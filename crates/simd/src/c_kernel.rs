//! Clang-built Wasm SIMD kernel (see `c/gemv4.c` and `build.rs`).
#![allow(unsafe_code)]

/// Packed INT8 GEMV: `packed[block][chunk][row_in_block][16]`, four rows per pass.
///
/// # Safety
/// `packed` must hold `rows * cols` bytes in the packed layout, `x` must hold `cols` bytes,
/// `scales` must hold `rows` f32, and `out` must hold `rows` f32.
#[cfg(all(target_arch = "wasm32", feature = "c-kernel"))]
pub unsafe fn gemv4(
    packed: &[i8],
    x: &[i8],
    scales: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    x_scale: f32,
) {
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
        );
    }
}


/// Four tokens x four rows packed GEMV: `x` is `[4][cols]`, `out` is `[4][rows]`.
///
/// # Safety
/// `packed` must be the packed layout for `rows*cols`, `x` 4*cols bytes, `scales` rows,
/// `x_scales` 4, `out` 4*rows f32.
#[cfg(all(target_arch = "wasm32", feature = "c-kernel"))]
pub unsafe fn gemv4x4(
    packed: &[i8],
    x: &[i8],
    x_scales: &[f32],
    scales: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) {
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


/// Eight tokens x four rows packed GEMV: `x` is `[8][cols]`, `out` is `[8][rows]`.
///
/// # Safety
/// Same layout contract as [`gemv4x4`], with eight token rows.
#[cfg(all(target_arch = "wasm32", feature = "c-kernel"))]
pub unsafe fn gemv8x4(
    packed: &[i8],
    x: &[i8],
    x_scales: &[f32],
    scales: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) {
    unsafe extern "C" {
        fn gleaph_gemv8x4(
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
        gleaph_gemv8x4(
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
