//! Native wall-clock speed of one bekko-a8m-shaped encoder layer (hidden 384, 6 heads of 64,
//! GLU FFN 1152) over a 512-token passage, global and 64-token sliding attention, with
//! deterministic synthetic INT8 weights. Prints the time per layer and per a8m passage
//! (2 global + 2 sliding layers) plus a checksum, so a speed change can be checked for
//! bit-identical output: `cargo run --release -p glev-infer --example native_layer_speed`.

use std::time::Instant;

use glev_infer::encoder::{Activation, LayerSpec, LayerWeights, Projection, Rope, run_layer};

const HIDDEN: usize = 384;
const HEADS: usize = 6;
const HEAD_DIM: usize = 64;
const FFN: usize = 1152;
const SEQ: usize = 512;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn projection(&mut self, rows: usize, cols: usize) -> Projection {
        let values: Vec<i8> = (0..rows * cols)
            .map(|_| ((self.next() % 255) as i32 - 127) as i8)
            .collect();
        let scales: Vec<f32> = (0..rows)
            .map(|_| 0.0004 + (self.next() % 100) as f32 / 1_000_000.0)
            .collect();
        Projection::int8(&values, &scales, rows, cols)
    }
}

fn main() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let projections = [
        rng.projection(3 * HIDDEN, HIDDEN),
        rng.projection(HIDDEN, HIDDEN),
        rng.projection(2 * FFN, HIDDEN),
        rng.projection(HIDDEN, FFN),
    ];
    let norm: Vec<f32> = (0..HIDDEN).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let spec = LayerSpec {
        hidden: HIDDEN,
        heads: HEADS,
        head_dim: HEAD_DIM,
        ffn: FFN,
        eps: 1e-5,
        activation: Activation::GeluErf,
    };
    let rope = Rope::new(SEQ, HEAD_DIM, 160_000.0);
    let input: Vec<f32> = (0..SEQ * HIDDEN)
        .map(|_| ((rng.next() % 2001) as f32 - 1000.0) / 500.0)
        .collect();
    let rounds = std::env::args()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(10u32);
    let mut checksum = 0u64;
    let mut timings = Vec::new();
    for window in [None, Some(64)] {
        let weights = LayerWeights {
            attn_norm: Some(&norm),
            mlp_norm: &norm,
            projections: &projections,
            window,
        };
        let mut x = input.clone();
        run_layer(&spec, &weights, &mut x, SEQ, &rope);
        for value in &x {
            checksum = checksum.rotate_left(5) ^ u64::from(value.to_bits());
        }
        let start = Instant::now();
        for _ in 0..rounds {
            let mut x = input.clone();
            run_layer(&spec, &weights, &mut x, SEQ, &rope);
            std::hint::black_box(&x);
        }
        let per_layer = start.elapsed().as_secs_f64() / f64::from(rounds);
        println!(
            "{}: {:.2} ms per layer",
            if window.is_some() {
                "sliding 64"
            } else {
                "global"
            },
            per_layer * 1e3
        );
        timings.push(per_layer);
    }
    println!(
        "a8m passage (2 global + 2 sliding layers): {:.1} ms",
        2.0 * (timings[0] + timings[1]) * 1e3
    );
    println!("checksum {checksum:016x}");
    gemv_only(&mut rng, rounds);
    erf_only(rounds);
    exp_only(rounds);
    round_only(rounds);
}

/// The softmax exponentials of one global layer alone (6 heads x 512 x 512).
fn exp_only(rounds: u32) {
    let mut values: Vec<f32> = (0..HEADS * SEQ * SEQ)
        .map(|i| -((i % 3000) as f32) / 300.0)
        .collect();
    let start = Instant::now();
    for _ in 0..rounds {
        for value in &mut values {
            *value = glev_infer::math::exp(*value) - 1.0;
        }
        std::hint::black_box(&values);
    }
    println!(
        "softmax exp only (global, scalar): {:.2} ms per layer",
        start.elapsed().as_secs_f64() / f64::from(rounds) * 1e3
    );
    let inputs: Vec<f32> = (0..HEADS * SEQ * SEQ)
        .map(|i| -((i % 3000) as f32) / 300.0)
        .collect();
    let start = Instant::now();
    for _ in 0..rounds {
        values.copy_from_slice(&inputs);
        glev_infer::math::exp_in_place(&mut values);
        std::hint::black_box(&values);
    }
    println!(
        "softmax exp only (global, exp_in_place): {:.2} ms per layer",
        start.elapsed().as_secs_f64() / f64::from(rounds) * 1e3
    );
}

/// The activation quantization of one layer alone.
fn round_only(rounds: u32) {
    let values: Vec<f32> = (0..SEQ * (3 * HIDDEN + FFN))
        .map(|i| (i % 2000) as f32 / 7.0 - 140.0)
        .collect();
    let mut out = vec![0i8; values.len()];
    let start = Instant::now();
    for _ in 0..rounds {
        for chunk in 0..values.len() / HIDDEN {
            glev_infer::kernels::quantize_row(
                &values[chunk * HIDDEN..(chunk + 1) * HIDDEN],
                &mut out[chunk * HIDDEN..(chunk + 1) * HIDDEN],
            );
        }
        std::hint::black_box(&out);
    }
    println!(
        "quantize only: {:.2} ms per layer",
        start.elapsed().as_secs_f64() / f64::from(rounds) * 1e3
    );
}

/// The four projections of one layer alone, through the packed 4-token GEMV.
fn gemv_only(rng: &mut Rng, rounds: u32) {
    use glev_infer::tiled_gemv::PackedDense;
    let shapes = [
        (3 * HIDDEN, HIDDEN),
        (HIDDEN, HIDDEN),
        (2 * FFN, HIDDEN),
        (HIDDEN, FFN),
    ];
    let packed: Vec<(PackedDense, Vec<i8>)> = shapes
        .iter()
        .map(|&(rows, cols)| {
            let values: Vec<i8> = (0..rows * cols).map(|_| (rng.next() % 255) as i8).collect();
            let x: Vec<i8> = (0..4 * cols).map(|_| (rng.next() % 255) as i8).collect();
            (PackedDense::new(&values, &vec![0.001; rows], rows, cols), x)
        })
        .collect();
    let mut out = vec![0.0f32; 4 * 2 * FFN];
    let start = Instant::now();
    for _ in 0..rounds {
        for (dense, x) in &packed {
            for _ in 0..SEQ / 4 {
                dense.gemv4(x, &[1.0; 4], &mut out[..4 * dense.rows()]);
                std::hint::black_box(&out);
            }
        }
    }
    println!(
        "projections only: {:.2} ms per layer",
        start.elapsed().as_secs_f64() / f64::from(rounds) * 1e3
    );
}

/// The GELU activations of one layer alone.
fn erf_only(rounds: u32) {
    let mut values: Vec<f32> = (0..SEQ * FFN)
        .map(|i| (i % 2000) as f32 / 400.0 - 2.5)
        .collect();
    let start = Instant::now();
    for _ in 0..rounds {
        for value in &mut values {
            *value = glev_infer::kernels::gelu_erf(*value) * 0.999 + 0.001;
        }
        std::hint::black_box(&values);
    }
    println!(
        "gelu only: {:.2} ms per layer",
        start.elapsed().as_secs_f64() / f64::from(rounds) * 1e3
    );
}
