//! Parity with the Python late-interaction run that chose RERANK's defaults
//! (`experiments/decision_rag/late-v1`): Ward capping, the 2-bit residual codes and MaxSim.

use std::path::PathBuf;

use glev_infer::late::{LateConfig, LateInteraction, maxsim, ward_reduce};
use serde_json::Value;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../experiments/decision_rag/late-v1")
}

fn f32s(name: &str) -> Vec<f32> {
    std::fs::read(dir().join(name))
        .expect("read artifact")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("array")
        .iter()
        .flat_map(|row| row.as_array().expect("row").iter())
        .map(|x| x.as_f64().expect("number") as f32)
        .collect()
}

fn model() -> LateInteraction {
    let quant: Value =
        serde_json::from_slice(&std::fs::read(dir().join("quant.json")).expect("quant"))
            .expect("json");
    let list = |k: &str| -> Vec<f32> {
        quant[k]
            .as_array()
            .expect("list")
            .iter()
            .map(|x| x.as_f64().expect("number") as f32)
            .collect()
    };
    let n = |k: &str| quant[k].as_u64().expect("int") as usize;
    LateInteraction::new(
        LateConfig {
            dims: n("dims"),
            centroids: n("centroids"),
            bits: n("bits"),
            cap: n("cap"),
        },
        n("hidden"),
        f32s("head.f32"),
        f32s("centroids.f32"),
        &list("cutoffs"),
        &list("weights"),
    )
    .expect("late model")
}

fn pairs() -> Vec<Value> {
    let fixture: Value =
        serde_json::from_slice(&std::fs::read(dir().join("fixture.json")).expect("fixture"))
            .expect("json");
    fixture["pairs"].as_array().expect("pairs").clone()
}

fn close(a: f32, b: f64, tol: f64, what: &str) {
    assert!(
        (f64::from(a) - b).abs() <= tol,
        "{what}: rust {a} vs python {b}"
    );
}

/// Rows of `a` and `b` as sets: every row of one has a row of the other within `tol`.
fn same_rows(a: &[f32], b: &[f32], dims: usize, tol: f32) -> bool {
    let near = |x: &[f32], ys: &[f32]| {
        ys.chunks_exact(dims)
            .any(|y| x.iter().zip(y).all(|(p, q)| (p - q).abs() <= tol))
    };
    a.len() == b.len()
        && a.chunks_exact(dims).all(|x| near(x, b))
        && b.chunks_exact(dims).all(|y| near(y, a))
}

#[test]
fn float_maxsim_and_ward_cap_match_python() {
    let late = model();
    let dims = late.config().dims;
    for pair in pairs() {
        let lang = pair["lang"].as_str().expect("lang");
        let query = floats(&pair["query_vectors"]);
        let doc = floats(&pair["doc_vectors"]);
        let tol = 1e-3;
        close(
            maxsim(&query, &doc, dims),
            pair["maxsim_float_uncapped"].as_f64().expect("score"),
            tol,
            &format!("{lang} uncapped"),
        );
        if pair["capped"].as_bool().expect("capped") {
            let capped = ward_reduce(&doc, dims, late.config().cap);
            let want = floats(&pair["doc_vectors_capped"]);
            assert!(
                same_rows(&capped, &want, dims, 1e-4),
                "{lang}: Ward clusters differ from scipy"
            );
            close(
                maxsim(&query, &capped, dims),
                pair["maxsim_float_capped"].as_f64().expect("score"),
                tol,
                &format!("{lang} capped"),
            );
        }
    }
}

#[test]
fn residual_codes_and_score_match_python() {
    let late = model();
    for pair in pairs() {
        let lang = pair["lang"].as_str().expect("lang");
        let query = floats(&pair["query_vectors"]);
        let doc = floats(&pair["doc_vectors"]);
        let tail = late.pack(&doc);
        assert_eq!(tail.len(), late.tail_words());
        let n = tail[0] as usize;
        let ids = pair["centroid_ids"].as_array().expect("ids");
        assert_eq!(n, ids.len(), "{lang}: vectors kept");
        let unpacked = late.unpack(&tail).expect("unpack");
        let dims = late.config().dims;
        let codes_at = 1 + late.config().cap.div_ceil(2);
        let words = (2 * dims).div_ceil(32);
        let buckets = pair["buckets"].as_array().expect("buckets");
        let (mut id_flips, mut bucket_flips) = (0, 0);
        for (t, (id, row)) in ids.iter().zip(buckets).enumerate() {
            let got = (tail[1 + t / 2] >> (16 * (t % 2))) & 0xFFFF;
            if u64::from(got) != id.as_u64().expect("id") {
                id_flips += 1;
                continue;
            }
            let code = &tail[codes_at + t * words..][..words];
            for (d, want) in row.as_array().expect("row").iter().enumerate() {
                let b = (code[2 * d / 32] >> (2 * d % 32)) & 3;
                if u64::from(b) != want.as_u64().expect("bucket") {
                    bucket_flips += 1;
                }
            }
        }
        assert_eq!((id_flips, bucket_flips), (0, 0), "{lang}: codes differ");
        assert_eq!(unpacked.len(), n * dims);
        let score = late.score(&query, &tail).expect("score");
        close(
            score,
            pair["maxsim_residual"].as_f64().expect("score"),
            1e-4,
            &format!("{lang} residual"),
        );
    }
}
