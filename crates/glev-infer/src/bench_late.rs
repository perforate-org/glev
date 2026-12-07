//! Canbench for `RERANK`'s late-interaction scoring in the inference canister: projecting a
//! query's tokens and scoring stored 2-bit tails by MaxSim. The weights are synthetic (the cost
//! does not depend on their values); shapes are the shipped head's (384 → 64, 1,024 centroids,
//! 128 vectors per passage).

use std::hint::black_box;

use canbench_rs::{bench, bench_fn};

use crate::late::{LateConfig, LateInteraction};

const HIDDEN: usize = 384;
const DIMS: usize = 64;
const QUERY_TOKENS: usize = 16;

/// A deterministic value in [-1, 1).
fn noise(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn values(n: usize, state: &mut u64) -> Vec<f32> {
    (0..n).map(|_| noise(state)).collect()
}

fn model() -> LateInteraction {
    let mut state = 7;
    let mut centroids = values(1024 * DIMS, &mut state);
    for c in centroids.chunks_exact_mut(DIMS) {
        let norm = c.iter().map(|x| x * x).sum::<f32>().sqrt();
        c.iter_mut().for_each(|x| *x /= norm);
    }
    LateInteraction::new(
        LateConfig {
            dims: DIMS,
            centroids: 1024,
            bits: 2,
            cap: 128,
        },
        HIDDEN,
        values(HIDDEN * DIMS, &mut state),
        centroids,
        &[-0.06, 0.0, 0.06],
        &[-0.11, -0.03, 0.03, 0.11],
    )
    .expect("late model")
}

/// Query tokens, projected, and `passages` packed tails of 128 vectors each.
fn fixture(passages: usize) -> (LateInteraction, Vec<f32>, Vec<Vec<u32>>) {
    let late = model();
    let mut state = 11;
    let query = late.project(&values(QUERY_TOKENS * HIDDEN, &mut state));
    let tails = (0..passages)
        .map(|_| late.pack(&late.project(&values(128 * HIDDEN, &mut state))))
        .collect();
    (late, query, tails)
}

fn score(passages: usize) -> canbench_rs::BenchResult {
    let (late, query, tails) = fixture(passages);
    bench_fn(|| {
        for tail in &tails {
            black_box(late.score(black_box(&query), tail).expect("score"));
        }
    })
}

/// One `LIMIT 50` window at 2 passages per hit.
#[bench(raw)]
fn bench_late_score_100_passages() -> canbench_rs::BenchResult {
    score(100)
}

/// The most one query reads (Gleaph caps `RERANK` at 400 passages).
#[bench(raw)]
fn bench_late_score_400_passages() -> canbench_rs::BenchResult {
    score(400)
}

/// Projecting a 16-token query (after the encoder's forward pass).
#[bench(raw)]
fn bench_late_project_query() -> canbench_rs::BenchResult {
    let late = model();
    let mut state = 13;
    let tokens = values(QUERY_TOKENS * HIDDEN, &mut state);
    bench_fn(|| {
        black_box(late.project(black_box(&tokens)));
    })
}

/// Decoding 100 tails alone: the part of scoring that does not depend on the query.
#[bench(raw)]
fn bench_late_unpack_100_passages() -> canbench_rs::BenchResult {
    let (late, _, tails) = fixture(100);
    bench_fn(|| {
        for tail in &tails {
            black_box(late.unpack(tail).expect("unpack"));
        }
    })
}
