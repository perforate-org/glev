//! One ModernBERT layer forward at model20's shape, with INT8 projections.

use crate::kernels::{axpy, dot_f32, gelu, gemv_i8, layer_norm, quantize_row, row_scales, softmax};

/// One encoder layer's shape plus the benchmark sequence length.
#[derive(Clone, Copy, Debug)]
pub struct LayerShape {
    pub seq_len: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub rope_theta: f32,
}

impl LayerShape {
    /// model20 (ModernBERT): hidden 768, 12 heads of 64, FFN 1152, RoPE theta 160000, and the
    /// measured worst-case routing sequence length (dev max 156; blind/hand max 141).
    pub fn model20() -> Self {
        Self {
            seq_len: 141,
            hidden: 768,
            heads: 12,
            head_dim: 64,
            ffn: 1152,
            rope_theta: 160_000.0,
        }
    }

    fn qkv_rows(&self) -> usize {
        3 * self.hidden
    }

    fn mlp_rows(&self) -> usize {
        2 * self.ffn
    }
}

/// One layer's INT8 projection weights (values are synthetic; instruction cost is value-independent).
pub struct LayerWeights {
    pub shape: LayerShape,
    pub attn_norm: Vec<f32>,
    pub mlp_norm: Vec<f32>,
    pub wqkv: Vec<i8>,
    pub wqkv_scales: Vec<f32>,
    pub wo: Vec<i8>,
    pub wo_scales: Vec<f32>,
    pub wi: Vec<i8>,
    pub wi_scales: Vec<f32>,
    pub wo_mlp: Vec<i8>,
    pub wo_mlp_scales: Vec<f32>,
}

/// Reusable activation buffers (the canister runtime also reuses buffers between calls).
pub struct Workspace {
    pub shape: LayerShape,
    pub input: Vec<f32>,
    normed: Vec<f32>,
    activation_i8: Vec<i8>,
    qkv: Vec<f32>,
    pub(crate) q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    pub(crate) attn: Vec<f32>,
    scores: Vec<f32>,
    out: Vec<f32>,
    mlp: Vec<f32>,
    mlp_i8: Vec<i8>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    q_head: Vec<f32>,
    k_head: Vec<f32>,
    v_head: Vec<f32>,
    attn_head: Vec<f32>,
}

impl Workspace {
    pub fn new(shape: LayerShape) -> Self {
        let hidden = shape.hidden;
        let seq = shape.seq_len;
        Self {
            shape,
            input: vec![0.0; seq * hidden],
            normed: vec![0.0; hidden],
            activation_i8: vec![0; hidden],
            qkv: vec![0.0; seq * shape.qkv_rows()],
            q: vec![0.0; seq * hidden],
            k: vec![0.0; seq * hidden],
            v: vec![0.0; seq * hidden],
            attn: vec![0.0; seq * hidden],
            scores: vec![0.0; shape.heads * seq * seq],
            out: vec![0.0; seq * hidden],
            mlp: vec![0.0; seq * shape.mlp_rows()],
            mlp_i8: vec![0; shape.ffn],
            rope_cos: {
                let mut table = vec![0.0; seq * (shape.head_dim / 2)];
                for token in 0..seq {
                    for pair in 0..shape.head_dim / 2 {
                        let theta = 1.0
                            / crate::math::powf(
                                shape.rope_theta,
                                (2 * pair) as f32 / shape.head_dim as f32,
                            );
                        table[token * (shape.head_dim / 2) + pair] =
                            crate::math::cos(token as f32 * theta);
                    }
                }
                table
            },
            rope_sin: {
                let mut table = vec![0.0; seq * (shape.head_dim / 2)];
                for token in 0..seq {
                    for pair in 0..shape.head_dim / 2 {
                        let theta = 1.0
                            / crate::math::powf(
                                shape.rope_theta,
                                (2 * pair) as f32 / shape.head_dim as f32,
                            );
                        table[token * (shape.head_dim / 2) + pair] =
                            crate::math::sin(token as f32 * theta);
                    }
                }
                table
            },
            q_head: vec![0.0; shape.heads * seq * shape.head_dim],
            k_head: vec![0.0; shape.heads * seq * shape.head_dim],
            v_head: vec![0.0; shape.heads * seq * shape.head_dim],
            attn_head: vec![0.0; shape.heads * seq * shape.head_dim],
        }
    }

    /// Runs one encoder layer in place over `self.input` (`seq_len x hidden`).
    pub fn run_layer(&mut self, weights: &LayerWeights, input: &mut [f32]) {
        self.stage_qkv(weights, input);
        self.stage_attention(weights);
        self.stage_attn_out(weights, input);
        self.stage_mlp(weights, input);
    }

    /// Pre-attention norm + INT8 QKV projection (+ RoPE), populating q/k/v.
    pub fn stage_qkv(&mut self, weights: &LayerWeights, input: &mut [f32]) {
        let shape = self.shape;
        let hidden = shape.hidden;
        let seq = shape.seq_len;

        // Pre-attention norm + INT8 QKV projection.
        for token in 0..seq {
            let row = &mut input[token * hidden..(token + 1) * hidden];
            self.normed.copy_from_slice(row);
            layer_norm(&mut self.normed, &weights.attn_norm, 1e-5);
            let x_scale = quantize_row(&self.normed, &mut self.activation_i8);
            gemv_i8(
                &weights.wqkv,
                shape.qkv_rows(),
                hidden,
                &weights.wqkv_scales,
                &self.activation_i8,
                x_scale,
                &mut self.qkv[token * shape.qkv_rows()..(token + 1) * shape.qkv_rows()],
            );
        }
        // Split Q/K/V, apply RoPE to Q and K.
        for token in 0..seq {
            let base = token * shape.qkv_rows();
            self.q[token * hidden..(token + 1) * hidden]
                .copy_from_slice(&self.qkv[base..base + hidden]);
            self.k[token * hidden..(token + 1) * hidden]
                .copy_from_slice(&self.qkv[base + hidden..base + 2 * hidden]);
            self.v[token * hidden..(token + 1) * hidden]
                .copy_from_slice(&self.qkv[base + 2 * hidden..base + 3 * hidden]);
        }
        apply_rope(&mut self.q, shape, &self.rope_cos, &self.rope_sin);
        apply_rope(&mut self.k, shape, &self.rope_cos, &self.rope_sin);

        // Head-major contiguous copies: attention then reads 64-dim rows with no stride.
        let head_dim = shape.head_dim;
        for head in 0..shape.heads {
            for token in 0..seq {
                let src = token * hidden + head * head_dim;
                let dst = (head * seq + token) * head_dim;
                self.q_head[dst..dst + head_dim].copy_from_slice(&self.q[src..src + head_dim]);
                self.k_head[dst..dst + head_dim].copy_from_slice(&self.k[src..src + head_dim]);
                self.v_head[dst..dst + head_dim].copy_from_slice(&self.v[src..src + head_dim]);
            }
        }
    }

    /// Scaled dot-product attention over the precomputed q/k/v (full attention).
    pub fn stage_attention(&mut self, _weights: &LayerWeights) {
        let shape = self.shape;
        let hidden = shape.hidden;
        let seq = shape.seq_len;
        let head_dim = shape.head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for head in 0..shape.heads {
            let head_base = head * seq * head_dim;
            for query in 0..seq {
                let q_row =
                    &self.q_head[head_base + query * head_dim..head_base + (query + 1) * head_dim];
                let score_base = (head * seq + query) * seq;
                for key in 0..seq {
                    let k_row =
                        &self.k_head[head_base + key * head_dim..head_base + (key + 1) * head_dim];
                    self.scores[score_base + key] = dot_f32(q_row, k_row) * scale;
                }
                softmax(&mut self.scores[score_base..score_base + seq]);
                let out_base = head_base + query * head_dim;
                let out_row = &mut self.attn_head[out_base..out_base + head_dim];
                out_row.fill(0.0);
                for key in 0..seq {
                    let weight = self.scores[score_base + key];
                    let v_row =
                        &self.v_head[head_base + key * head_dim..head_base + (key + 1) * head_dim];
                    axpy(weight, v_row, out_row);
                }
            }
        }
        // Scatter head-major attention output back to token-major.
        for head in 0..shape.heads {
            for token in 0..seq {
                let src = (head * seq + token) * head_dim;
                let dst = token * hidden + head * head_dim;
                self.attn[dst..dst + head_dim]
                    .copy_from_slice(&self.attn_head[src..src + head_dim]);
            }
        }
    }

    /// Attention output projection + residual add.
    pub fn stage_attn_out(&mut self, weights: &LayerWeights, input: &mut [f32]) {
        let shape = self.shape;
        let hidden = shape.hidden;
        let seq = shape.seq_len;
        // Attention output projection + residual.
        for token in 0..seq {
            let row = &mut self.attn[token * hidden..(token + 1) * hidden];
            let x_scale = quantize_row(row, &mut self.activation_i8);
            gemv_i8(
                &weights.wo,
                hidden,
                hidden,
                &weights.wo_scales,
                &self.activation_i8,
                x_scale,
                &mut self.out[token * hidden..(token + 1) * hidden],
            );
            for dim in 0..hidden {
                input[token * hidden + dim] += self.out[token * hidden + dim];
            }
        }
    }

    /// MLP norm + INT8 GLU up-projection + down-projection + residual.
    pub fn stage_mlp(&mut self, weights: &LayerWeights, input: &mut [f32]) {
        let shape = self.shape;
        let hidden = shape.hidden;
        let seq = shape.seq_len;
        // MLP norm + INT8 up-projection (GLU gate/up), activation, down-projection, residual.
        for token in 0..seq {
            let row = &mut input[token * hidden..(token + 1) * hidden];
            self.normed.copy_from_slice(row);
            layer_norm(&mut self.normed, &weights.mlp_norm, 1e-5);
            let x_scale = quantize_row(&self.normed, &mut self.activation_i8);
            gemv_i8(
                &weights.wi,
                shape.mlp_rows(),
                hidden,
                &weights.wi_scales,
                &self.activation_i8,
                x_scale,
                &mut self.mlp[token * shape.mlp_rows()..(token + 1) * shape.mlp_rows()],
            );
        }
        // gate = gelu(first ffn), up = second ffn; elementwise product is the MLP activation.
        for token in 0..seq {
            let base = token * shape.mlp_rows();
            for index in 0..shape.ffn {
                let gate = gelu(self.mlp[base + index]);
                let up = self.mlp[base + shape.ffn + index];
                self.mlp[base + index] = gate * up;
            }
            let row = &mut self.mlp[base..base + shape.ffn];
            let x_scale = quantize_row(row, &mut self.mlp_i8);
            gemv_i8(
                &weights.wo_mlp,
                hidden,
                shape.ffn,
                &weights.wo_mlp_scales,
                &self.mlp_i8,
                x_scale,
                &mut self.out[token * hidden..(token + 1) * hidden],
            );
            for dim in 0..hidden {
                input[token * hidden + dim] += self.out[token * hidden + dim];
            }
        }
    }
}

fn apply_rope(values: &mut [f32], shape: LayerShape, cos: &[f32], sin: &[f32]) {
    let hidden = shape.hidden;
    let half = shape.head_dim / 2;
    for token in 0..shape.seq_len {
        for head in 0..shape.heads {
            let base = token * hidden + head * shape.head_dim;
            for pair in 0..half {
                let cos = cos[token * half + pair];
                let sin = sin[token * half + pair];
                let first = values[base + pair];
                let second = values[base + pair + half];
                values[base + pair] = first * cos - second * sin;
                values[base + pair + half] = first * sin + second * cos;
            }
        }
    }
}

/// Deterministic synthetic INT8 weights (xorshift32); see the module-level note on why values do
/// not affect the measured instruction count.
pub fn synthetic_weights(shape: LayerShape) -> LayerWeights {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut make_matrix = |rows: usize, cols: usize| {
        let floats: Vec<f32> = (0..rows * cols)
            .map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0)
            .collect();
        row_scales(&floats, rows, cols)
    };
    let hidden = shape.hidden;
    let (wqkv, wqkv_scales) = make_matrix(shape.qkv_rows(), hidden);
    let (wo, wo_scales) = make_matrix(hidden, hidden);
    let (wi, wi_scales) = make_matrix(shape.mlp_rows(), hidden);
    let (wo_mlp, wo_mlp_scales) = make_matrix(hidden, shape.ffn);
    LayerWeights {
        shape,
        attn_norm: vec![1.0; hidden],
        mlp_norm: vec![1.0; hidden],
        wqkv,
        wqkv_scales,
        wo,
        wo_scales,
        wi,
        wi_scales,
        wo_mlp,
        wo_mlp_scales,
    }
}
