//! canbench harness: packed INT8 GEMV at model20's projection shape.

use std::hint::black_box;
use std::sync::OnceLock;

use canbench_rs::bench;

use crate::PackedMatrix;

struct Fixture {
    values: Vec<i8>,
    scales: Vec<f32>,
    x: Vec<i8>,
    out: Vec<f32>,
}

static FIXTURE: OnceLock<Fixture> = OnceLock::new();

fn fixture() -> &'static Fixture {
    FIXTURE.get_or_init(|| {
        let rows = 2304usize;
        let cols = 768usize;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let values = (0..rows * cols)
            .map(|_| ((next() % 251) as i32 - 125) as i8)
            .collect();
        let scales = (0..rows)
            .map(|_| 0.01 + (next() % 100) as f32 / 10_000.0)
            .collect();
        let x = (0..cols)
            .map(|_| ((next() % 251) as i32 - 125) as i8)
            .collect();
        Fixture {
            values,
            scales,
            x,
            out: vec![0.0; rows],
        }
    })
}

#[bench(raw)]
fn bench_gemv_2304x768() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let matrix = PackedMatrix {
        values: &fixture.values,
        scales: &fixture.scales,
        rows: 2304,
        cols: 768,
    };
    let mut out = black_box(fixture.out.clone());
    canbench_rs::bench_fn(move || {
        crate::gemv::gemv(&matrix, &fixture.x, 0.5, &mut out);
        black_box(out.first().copied());
    })
}

#[cfg(all(target_arch = "wasm32", feature = "c-kernel"))]
#[bench(raw)]
fn bench_c_gemv_2304x768() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let rows = 2304usize;
    let cols = 768usize;
    let chunks = cols / 16;
    let mut packed = vec![0i8; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let offset = ((row / 4 * chunks + col / 16) * 4 + row % 4) * 16 + col % 16;
            packed[offset] = fixture.values[row * cols + col];
        }
    }
    let mut out = black_box(fixture.out.clone());
    canbench_rs::bench_fn(move || {
        unsafe {
            crate::c_kernel::gemv4(
                &packed,
                &fixture.x,
                &fixture.scales,
                &mut out,
                rows,
                cols,
                0.5,
            );
        }
        black_box(out.first().copied());
    })
}

#[cfg(all(target_arch = "wasm32", feature = "c-kernel"))]
#[bench(raw)]
fn bench_c_gemv4x4_2304x768() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let rows = 2304usize;
    let cols = 768usize;
    let chunks = cols / 16;
    let mut packed = vec![0i8; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let offset = ((row / 4 * chunks + col / 16) * 4 + row % 4) * 16 + col % 16;
            packed[offset] = fixture.values[row * cols + col];
        }
    }
    let mut x = vec![0i8; 4 * cols];
    for t in 0..4 {
        x[t * cols..(t + 1) * cols].copy_from_slice(&fixture.x);
    }
    let x_scales = black_box(vec![0.5f32; 4]);
    let mut out = vec![0f32; 4 * rows];
    canbench_rs::bench_fn(move || {
        unsafe {
            crate::c_kernel::gemv4x4(
                &packed,
                &x,
                &x_scales,
                &fixture.scales,
                &mut out,
                rows,
                cols,
            );
        }
        black_box(out[0]);
    })
}

#[cfg(all(target_arch = "wasm32", feature = "c-kernel"))]
#[bench(raw)]
fn bench_c_gemv8x4_2304x768() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let rows = 2304usize;
    let cols = 768usize;
    let chunks = cols / 16;
    let mut packed = vec![0i8; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let offset = ((row / 4 * chunks + col / 16) * 4 + row % 4) * 16 + col % 16;
            packed[offset] = fixture.values[row * cols + col];
        }
    }
    let mut x = vec![0i8; 8 * cols];
    for t in 0..8 {
        x[t * cols..(t + 1) * cols].copy_from_slice(&fixture.x);
    }
    let x_scales = black_box(vec![0.5f32; 8]);
    let mut out = vec![0f32; 8 * rows];
    canbench_rs::bench_fn(move || {
        unsafe {
            crate::c_kernel::gemv8x4(
                &packed,
                &x,
                &x_scales,
                &fixture.scales,
                &mut out,
                rows,
                cols,
            );
        }
        black_box(out[0]);
    })
}

/// The Rust `simd128` 4-token kernel at the same shape. Checks it against the scalar reference
/// first, so a canbench run also proves the wasm kernel bit-identical.
#[bench(raw)]
fn bench_gemv4_tiled_2304x768() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let rows = 2304usize;
    let cols = 768usize;
    let packed = glev_kernels_pack::pack_rows_4(&fixture.values, rows, cols);
    let mut x = vec![0i8; 4 * cols];
    for (t, row) in x.chunks_mut(cols).enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = fixture.x[(c + t * 97) % cols];
        }
    }
    let x_scales = black_box(vec![0.5f32, 0.25, 0.125, 1.0]);
    let mut expected = vec![0f32; 4 * rows];
    crate::gemv::gemv4_tiled_reference(
        &packed,
        &fixture.scales,
        &x,
        &x_scales,
        &mut expected,
        rows,
        cols,
    );
    let mut out = vec![0f32; 4 * rows];
    crate::gemv::gemv4_tiled(
        &packed,
        &fixture.scales,
        &x,
        &x_scales,
        &mut out,
        rows,
        cols,
    );
    assert!(
        out.iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "gemv4_tiled differs from the reference"
    );
    canbench_rs::bench_fn(move || {
        crate::gemv::gemv4_tiled(
            &packed,
            &fixture.scales,
            &x,
            &x_scales,
            &mut out,
            rows,
            cols,
        );
        black_box(out[0]);
    })
}

/// The scalar reference at the same shape, for comparison.
#[bench(raw)]
fn bench_gemv4_tiled_reference_2304x768() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let rows = 2304usize;
    let cols = 768usize;
    let packed = glev_kernels_pack::pack_rows_4(&fixture.values, rows, cols);
    let x = fixture.x.repeat(4);
    let x_scales = black_box(vec![0.5f32; 4]);
    let mut out = vec![0f32; 4 * rows];
    canbench_rs::bench_fn(move || {
        crate::gemv::gemv4_tiled_reference(
            &packed,
            &fixture.scales,
            &x,
            &x_scales,
            &mut out,
            rows,
            cols,
        );
        black_box(out[0]);
    })
}
