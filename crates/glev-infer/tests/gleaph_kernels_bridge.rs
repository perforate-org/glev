//! Bridge test: the runtime crate consumes the separate kernel project's packed layout and tiled
//! oracle. This is the first integration step toward the 4-token forward.

#[test]
fn packed_layout_and_tiled_oracle_are_reachable_from_the_runtime() {
    let rows = 8usize;
    let cols = 32usize;
    let mut state = 0xDEAD_BEEF_CAFE_1234u64;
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
    assert_eq!(packed.len(), rows * cols);

    let mut x = vec![0i8; 4 * cols];
    for token in 0..4 {
        for col in 0..cols {
            x[token * cols + col] = ((next() % 251) as i32 - 125) as i8;
        }
    }
    let x_scales = vec![0.5f32; 4];
    let mut out = vec![0f32; 4 * rows];
    glev_kernels_simd::gemv::gemv4_tiled_reference(
        &packed, &scales, &x, &x_scales, &mut out, rows, cols,
    );

    for token in 0..4 {
        for row in 0..rows {
            let mut expected = 0f32;
            for col in 0..cols {
                expected += f32::from(values[row * cols + col]) * f32::from(x[token * cols + col]);
            }
            expected *= scales[row] * x_scales[token];
            assert!(
                (out[token * rows + row] - expected).abs() < 1e-3,
                "token {token} row {row}"
            );
        }
    }
}
