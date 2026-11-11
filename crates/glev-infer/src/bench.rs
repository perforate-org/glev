//! Canbench harness: ONE encoder layer at L=141 (measured worst case), plus stage breakdowns.

use std::hint::black_box;
use std::sync::{Mutex, OnceLock};

use canbench_rs::bench;

use crate::layer::{LayerShape, LayerWeights, Workspace, synthetic_weights};
use crate::model::{Model, ModelConfig};

struct Fixture {
    weights: LayerWeights,
    /// Dequantized FP32 mirror of the QKV projection (install-time dequant experiment).
    wqkv_f32: Vec<f32>,
    workspace: Mutex<Workspace>,
    initial_input: Vec<f32>,
}

static FIXTURE: OnceLock<Fixture> = OnceLock::new();

fn fixture() -> &'static Fixture {
    FIXTURE.get_or_init(|| {
        #[cfg(target_family = "wasm")]
        assert!(
            cfg!(all(target_arch = "wasm32", target_feature = "simd128")),
            "canbench build is missing +simd128: kernel measurements would be scalar"
        );
        let shape = LayerShape::model20();
        let weights = synthetic_weights(shape);
        let workspace = Workspace::new(shape);
        let mut initial_input = vec![0.0f32; shape.seq_len * shape.hidden];
        for (index, value) in initial_input.iter_mut().enumerate() {
            *value = ((index * 37 % 101) as f32 - 50.0) / 50.0;
        }
        let mut wqkv_f32 = vec![0.0f32; 2304 * 768];
        for row in 0..2304 {
            for col in 0..768 {
                wqkv_f32[row * 768 + col] =
                    weights.wqkv[row * 768 + col] as f32 * weights.wqkv_scales[row];
            }
        }
        Fixture {
            weights,
            wqkv_f32,
            workspace: Mutex::new(workspace),
            initial_input,
        }
    })
}

#[bench(raw)]
fn bench_layer_l141() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let mut workspace = fixture.workspace.lock().expect("workspace lock");
    let weights = black_box(&fixture.weights);
    canbench_rs::bench_fn(move || {
        let mut input = fixture.initial_input.clone();
        workspace.run_layer(weights, &mut input);
        black_box(input.first().copied());
    })
}

#[bench(raw)]
fn bench_stage_qkv_l141() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let mut workspace = fixture.workspace.lock().expect("workspace lock");
    let weights = black_box(&fixture.weights);
    canbench_rs::bench_fn(move || {
        let mut input = fixture.initial_input.clone();
        workspace.stage_qkv(weights, &mut input);
        black_box(workspace.q.first().copied());
    })
}

#[bench(raw)]
fn bench_stage_attention_l141() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let mut workspace = fixture.workspace.lock().expect("workspace lock");
    let weights = black_box(&fixture.weights);
    let mut input = fixture.initial_input.clone();
    workspace.stage_qkv(weights, &mut input);
    canbench_rs::bench_fn(move || {
        workspace.stage_attention(weights);
        black_box(workspace.attn.first().copied());
    })
}

#[bench(raw)]
fn bench_stage_attn_out_l141() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let mut workspace = fixture.workspace.lock().expect("workspace lock");
    let weights = black_box(&fixture.weights);
    let mut input = fixture.initial_input.clone();
    workspace.stage_qkv(weights, &mut input);
    workspace.stage_attention(weights);
    canbench_rs::bench_fn(move || {
        let mut input = fixture.initial_input.clone();
        workspace.stage_attn_out(weights, &mut input);
        black_box(input.first().copied());
    })
}

#[bench(raw)]
fn bench_stage_mlp_l141() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let mut workspace = fixture.workspace.lock().expect("workspace lock");
    let weights = black_box(&fixture.weights);
    canbench_rs::bench_fn(move || {
        let mut input = fixture.initial_input.clone();
        workspace.stage_mlp(weights, &mut input);
        black_box(input.first().copied());
    })
}

#[bench(raw)]
fn bench_gemv_qkv_one_token() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let weights = black_box(&fixture.weights);
    let x = vec![1i8; 768];
    let x = black_box(x);
    let mut out = vec![0f32; 2304];
    canbench_rs::bench_fn(move || {
        crate::kernels::gemv_i8(
            &weights.wqkv,
            2304,
            768,
            &weights.wqkv_scales,
            &x,
            1.0,
            &mut out,
        );
        black_box(out.first().copied());
    })
}

#[bench(raw)]
fn bench_quantize_row_768() -> canbench_rs::BenchResult {
    let values = black_box(vec![0.37f32; 768]);
    let mut out = vec![0i8; 768];
    canbench_rs::bench_fn(move || {
        let scale = crate::kernels::quantize_row(&values, &mut out);
        black_box(scale);
    })
}

#[bench(raw)]
fn bench_gemv_qkv_one_token_f32() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let weights = black_box(&fixture.wqkv_f32);
    let x = black_box(vec![0.37f32; 768]);
    let mut out = vec![0f32; 2304];
    canbench_rs::bench_fn(move || {
        crate::kernels::gemv_f32_blocked(weights, 2304, 768, &x, &mut out);
        black_box(out.first().copied());
    })
}

#[bench(raw)]
fn bench_gemv_qkv_one_token_8rows() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let weights = black_box(&fixture.weights);
    let x = black_box(vec![1i8; 768]);
    let mut out = vec![0f32; 2304];
    canbench_rs::bench_fn(move || {
        crate::kernels::gemv_i8_8rows(
            &weights.wqkv,
            2304,
            768,
            &weights.wqkv_scales,
            &x,
            1.0,
            &mut out,
        );
        black_box(out.first().copied());
    })
}

#[bench(raw)]
fn bench_gemv_qkv_one_token_unrolled() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let weights = black_box(&fixture.weights);
    let x = black_box(vec![1i8; 768]);
    let mut out = vec![0f32; 2304];
    canbench_rs::bench_fn(move || {
        crate::kernels::gemv_i8_unrolled(
            &weights.wqkv,
            2304,
            768,
            &weights.wqkv_scales,
            &x,
            1.0,
            &mut out,
        );
        black_box(out.first().copied());
    })
}

fn full_model_config() -> ModelConfig {
    let layer_types = (0..14)
        .map(|index| {
            if index % 3 == 0 {
                "full_attention".to_string()
            } else {
                "sliding_attention".to_string()
            }
        })
        .collect();
    ModelConfig {
        hidden: 768,
        ffn: 1152,
        heads: 12,
        head_dim: 64,
        layers: 14,
        layer_types,
        hidden_eps: 1e-5,
        head_layers: 2,
        head_ffn: 3072,
        rope_theta: 160_000.0,
        // Small vocabulary: embedding *lookup* cost is per token, independent of table size.
        vocab: 1024,
    }
}

static FULL_MODEL: OnceLock<Model> = OnceLock::new();

#[bench(raw)]
fn bench_full_model_l141() -> canbench_rs::BenchResult {
    let model = black_box(FULL_MODEL.get_or_init(|| Model::synthetic(full_model_config())));
    let ids: Vec<u32> = (0..141).map(|index| ((index * 37) % 1024) as u32).collect();
    let markers = vec![12usize, 30, 48, 66, 84, 102];
    canbench_rs::bench_fn(move || {
        black_box(model.forward(&ids, &markers));
    })
}

#[bench(raw)]
fn bench_gemv_qkv_one_token_unroll2() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let weights = black_box(&fixture.weights);
    let x = black_box(vec![1i8; 768]);
    let mut out = vec![0f32; 2304];
    canbench_rs::bench_fn(move || {
        crate::kernels::gemv_i8_unroll2(
            &weights.wqkv,
            2304,
            768,
            &weights.wqkv_scales,
            &x,
            1.0,
            &mut out,
        );
        black_box(out.first().copied());
    })
}

#[bench(raw)]
fn bench_gemv_qkv_batch2() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let weights = black_box(&fixture.weights);
    let x = black_box(vec![1i8; 2 * 768]);
    let x_scales = black_box(vec![0.5f32; 2]);
    let mut out = vec![0f32; 2 * 2304];
    canbench_rs::bench_fn(move || {
        crate::kernels::gemv_i8_batch2(
            &weights.wqkv,
            2304,
            768,
            &fixture.weights.wqkv_scales,
            &x,
            &x_scales,
            &mut out,
        );
        black_box(out.first().copied());
    })
}

#[bench(raw)]
fn bench_gemv_qkv_batch2_explicit() -> canbench_rs::BenchResult {
    let fixture = black_box(fixture());
    let weights = black_box(&fixture.weights);
    let x = black_box(vec![1i8; 2 * 768]);
    let x_scales = black_box(vec![0.5f32; 2]);
    let mut out = vec![0f32; 2 * 2304];
    canbench_rs::bench_fn(move || {
        crate::kernels::gemv_i8_batch2_explicit(
            &weights.wqkv,
            2304,
            768,
            &fixture.weights.wqkv_scales,
            &x,
            &x_scales,
            &mut out,
        );
        black_box(out.first().copied());
    })
}

#[bench(raw)]
fn bench_attn_qk_l141() -> canbench_rs::BenchResult {
    let heads = 12usize;
    let seq = 141usize;
    let head_dim = 64usize;
    let q = vec![0.37f32; heads * seq * head_dim];
    let k = vec![0.41f32; heads * seq * head_dim];
    let mut scores = vec![0.0f32; seq];
    canbench_rs::bench_fn(move || {
        for head in 0..heads {
            let base = head * seq * head_dim;
            for query in 0..seq {
                let q_row = &q[base + query * head_dim..base + (query + 1) * head_dim];
                let mut scale_total = 0.0f32;
                for key in 0..seq {
                    let k_row = &k[base + key * head_dim..base + (key + 1) * head_dim];
                    scores[key] = crate::kernels::dot_f32(q_row, k_row) * 0.125;
                    scale_total += scores[key];
                }
                black_box(scale_total);
            }
        }
    })
}

#[bench(raw)]
fn bench_attn_av_l141() -> canbench_rs::BenchResult {
    let heads = 12usize;
    let seq = 141usize;
    let head_dim = 64usize;
    let v = vec![0.37f32; heads * seq * head_dim];
    let scores = vec![0.007f32; seq];
    let mut out = vec![0.0f32; head_dim];
    canbench_rs::bench_fn(move || {
        for head in 0..heads {
            let base = head * seq * head_dim;
            for _query in 0..seq {
                out.fill(0.0);
                for key in 0..seq {
                    let v_row = &v[base + key * head_dim..base + (key + 1) * head_dim];
                    crate::kernels::axpy(scores[key], v_row, &mut out);
                }
                black_box(out[0]);
            }
        }
    })
}

#[bench(raw)]
fn bench_attn_qk_scalar_l141() -> canbench_rs::BenchResult {
    let heads = 12usize;
    let seq = 141usize;
    let head_dim = 64usize;
    let q = vec![0.37f32; heads * seq * head_dim];
    let k = vec![0.41f32; heads * seq * head_dim];
    let mut scores = vec![0.0f32; seq];
    canbench_rs::bench_fn(move || {
        for head in 0..heads {
            let base = head * seq * head_dim;
            for query in 0..seq {
                let q_row = &q[base + query * head_dim..base + (query + 1) * head_dim];
                for key in 0..seq {
                    let k_row = &k[base + key * head_dim..base + (key + 1) * head_dim];
                    let mut total = 0.0f32;
                    for dim in 0..head_dim {
                        total += q_row[dim] * k_row[dim];
                    }
                    scores[key] = total * 0.125;
                }
                black_box(&scores);
            }
        }
    })
}

#[bench(raw)]
fn bench_attn_qk_i8_l141() -> canbench_rs::BenchResult {
    let heads = 12usize;
    let seq = 141usize;
    let head_dim = 64usize;
    let q = vec![7i8; heads * seq * head_dim];
    let k = vec![-5i8; heads * seq * head_dim];
    let mut scores = vec![0.0f32; seq];
    canbench_rs::bench_fn(move || {
        for head in 0..heads {
            let base = head * seq * head_dim;
            for query in 0..seq {
                let q_row = &q[base + query * head_dim..base + (query + 1) * head_dim];
                for key in 0..seq {
                    let k_row = &k[base + key * head_dim..base + (key + 1) * head_dim];
                    scores[key] = crate::kernels::dot_i8(q_row, k_row) as f32 * 0.125;
                }
                black_box(&scores);
            }
        }
    })
}
