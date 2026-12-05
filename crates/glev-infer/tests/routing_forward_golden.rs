//! Pins the routing `Model` forward on a tiny deterministic pack, so refactors of the shared
//! ModernBERT encoder (also used by the embedding model) cannot silently change routing outputs.

use glev_infer::model::Model;
use glev_infer::pack::Pack;
use glev_kernels_pack::{DTYPE_F32, DTYPE_INT8, Tensor, build};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next() % 2001) as f32 - 1000.0) / 1000.0
    }
}

fn f32_tensor(rng: &mut Rng, shape: &[usize], base: f32, spread: f32) -> Tensor {
    let count: usize = shape.iter().product();
    let data = (0..count)
        .flat_map(|_| (base + spread * rng.unit()).to_le_bytes())
        .collect();
    Tensor {
        dtype: DTYPE_F32,
        shape: shape.to_vec(),
        data,
        scales: Vec::new(),
    }
}

fn i8_tensor(rng: &mut Rng, rows: usize, cols: usize) -> Tensor {
    let data = (0..rows * cols)
        .map(|_| ((rng.next() % 255) as i32 - 127) as i8 as u8)
        .collect();
    let scales = (0..rows)
        .map(|_| 0.002 + 0.001 * rng.unit().abs())
        .collect();
    Tensor {
        dtype: DTYPE_INT8,
        shape: vec![rows, cols],
        data,
        scales,
    }
}

fn tiny_pack() -> Vec<u8> {
    let (hidden, ffn, vocab) = (32usize, 48usize, 50usize);
    let config = serde_json::json!({
        "hidden": hidden, "ffn": ffn, "heads": 2, "head_dim": 16, "layers": 2,
        "layer_types": ["full_attention", "sliding_attention"], "hidden_eps": 1e-5,
        "head_layers": 0, "head_ffn": 0, "rope_theta": 160000.0, "vocab": vocab,
    });
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut tensors = Vec::new();
    for layer in 0..2 {
        let base = format!("encoder.layers.{layer}");
        if layer > 0 {
            tensors.push((
                format!("{base}.attn_norm.weight"),
                f32_tensor(&mut rng, &[hidden], 1.0, 0.2),
            ));
        }
        tensors.push((
            format!("{base}.mlp_norm.weight"),
            f32_tensor(&mut rng, &[hidden], 1.0, 0.2),
        ));
        tensors.push((
            format!("{base}.attn.Wqkv.weight"),
            i8_tensor(&mut rng, 3 * hidden, hidden),
        ));
        tensors.push((
            format!("{base}.attn.Wo.weight"),
            i8_tensor(&mut rng, hidden, hidden),
        ));
        tensors.push((
            format!("{base}.mlp.Wi.weight"),
            i8_tensor(&mut rng, 2 * ffn, hidden),
        ));
        tensors.push((
            format!("{base}.mlp.Wo.weight"),
            i8_tensor(&mut rng, hidden, ffn),
        ));
    }
    tensors.push((
        "encoder.embeddings.tok_embeddings.weight".into(),
        i8_tensor(&mut rng, vocab, hidden),
    ));
    for name in [
        "encoder.embeddings.norm.weight",
        "encoder.final_norm.weight",
    ] {
        tensors.push((name.into(), f32_tensor(&mut rng, &[hidden], 1.0, 0.2)));
    }
    tensors.push((
        "type_emb.weight".into(),
        f32_tensor(&mut rng, &[3, hidden], 0.0, 0.1),
    ));
    tensors.push((
        "scorer.0.weight".into(),
        f32_tensor(&mut rng, &[hidden], 1.0, 0.2),
    ));
    tensors.push((
        "scorer.0.bias".into(),
        f32_tensor(&mut rng, &[hidden], 0.0, 0.1),
    ));
    tensors.push((
        "scorer.1.weight".into(),
        f32_tensor(&mut rng, &[hidden, hidden], 0.0, 0.3),
    ));
    tensors.push((
        "scorer.1.bias".into(),
        f32_tensor(&mut rng, &[hidden], 0.0, 0.1),
    ));
    tensors.push((
        "scorer.3.weight".into(),
        f32_tensor(&mut rng, &[1, hidden], 0.0, 0.5),
    ));
    tensors.push(("scorer.3.bias".into(), f32_tensor(&mut rng, &[1], 0.0, 0.1)));
    build(config.to_string().as_bytes(), tensors)
}

#[test]
fn routing_forward_is_unchanged() {
    let bytes = tiny_pack();
    let pack = Pack::parse(&bytes).expect("parse tiny pack");
    let model = Model::from_pack(&pack).expect("build tiny model");
    // 80 tokens: longer than the sliding window, so the local layer's mask is exercised.
    let ids: Vec<u32> = (0..80u32).map(|index| (index * 7 + 3) % 50).collect();
    let probabilities = model.forward(&ids, &[3, 40, 79]);
    let expected = [0.827954f32, 0.04541783, 0.12662815];
    for (got, want) in probabilities.iter().zip(expected) {
        assert!(
            (got - want).abs() < 1e-6,
            "routing forward changed: {probabilities:?}"
        );
    }
}
