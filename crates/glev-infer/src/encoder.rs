//! One ModernBERT encoder layer (pre-norm attention with RoPE, optional sliding window, GLU MLP),
//! shared by the routing [`crate::model::Model`] and the [`crate::embedding::EmbeddingModel`].
//!
//! Tokens are processed in tiles of four so INT8 projections run through the packed 4x4 GEMV
//! kernel; activations are quantized per token row (dynamic symmetric INT8). An F32 projection is
//! also available, so a pack with unquantized layers can separate implementation error from
//! quantization error.

use crate::kernels::{axpy, dot_f32, gelu, gelu_erf, gemv_f32_blocked, layer_norm, quantize_row};
use crate::tiled_gemv::PackedDense;

/// Tokens per projection tile (the packed GEMV kernel's batch).
const TILE: usize = 4;

/// The GLU activation applied to the first half of `Wi`'s output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// tanh approximation (the routing model's validated path).
    GeluTanh,
    /// Exact erf GELU (`ACT2FN["gelu"]`, what Hugging Face ModernBERT uses for `"gelu"`).
    GeluErf,
}

impl Activation {
    fn apply(self, value: f32) -> f32 {
        match self {
            Self::GeluTanh => gelu(value),
            Self::GeluErf => gelu_erf(value),
        }
    }
}

/// Shape and numerics shared by every layer of one encoder.
#[derive(Clone, Copy, Debug)]
pub struct LayerSpec {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    pub activation: Activation,
}

/// A linear projection without bias: `out[rows] = W[rows][cols] · x[cols]`.
pub enum Projection {
    /// Per-row symmetric INT8 weights in the packed 4-row layout.
    Int8(PackedDense),
    /// Row-major F32 weights.
    F32 {
        rows: usize,
        cols: usize,
        weights: Vec<f32>,
    },
}

impl Projection {
    pub fn int8(values: &[i8], scales: &[f32], rows: usize, cols: usize) -> Self {
        Self::Int8(PackedDense::new(values, scales, rows, cols))
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Int8(packed) => packed.rows(),
            Self::F32 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Int8(packed) => packed.cols(),
            Self::F32 { cols, .. } => *cols,
        }
    }

    /// Projects one tile: `x` is `[TILE][cols]`, `out` is `[TILE][rows]`. Lanes at or after
    /// `valid` are padding; their outputs are unspecified.
    fn apply_tile(&self, x: &[f32], valid: usize, scratch: &mut TileScratch, out: &mut [f32]) {
        match self {
            Self::Int8(packed) => {
                let cols = packed.cols();
                let quantized = &mut scratch.quantized[..TILE * cols];
                for lane in 0..TILE {
                    let row = &mut quantized[lane * cols..(lane + 1) * cols];
                    if lane < valid {
                        scratch.scales[lane] =
                            quantize_row(&x[lane * cols..(lane + 1) * cols], row);
                    } else {
                        row.fill(0);
                        scratch.scales[lane] = 1.0;
                    }
                }
                packed.gemv4(quantized, &scratch.scales, out);
            }
            Self::F32 {
                rows,
                cols,
                weights,
            } => {
                for lane in 0..valid {
                    gemv_f32_blocked(
                        weights,
                        *rows,
                        *cols,
                        &x[lane * cols..(lane + 1) * cols],
                        &mut out[lane * rows..(lane + 1) * rows],
                    );
                }
            }
        }
    }
}

struct TileScratch {
    quantized: Vec<i8>,
    scales: [f32; TILE],
}

/// Weights of one layer, borrowed from whichever model owns them.
pub struct LayerWeights<'a> {
    /// `None` for ModernBERT's layer 0, whose pre-attention norm is `nn.Identity`.
    pub attn_norm: Option<&'a [f32]>,
    pub mlp_norm: &'a [f32],
    /// `[Wqkv, Wo, Wi, Wo_mlp]`.
    pub projections: &'a [Projection; 4],
    /// Sliding attention half-window: a query attends to keys at distance `<= window`. `None` is
    /// global attention.
    pub window: Option<usize>,
}

/// Rotary position tables for one sequence length: `[seq][head_dim / 2]` cosines and sines.
pub struct Rope {
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    pub fn new(seq: usize, head_dim: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; seq * half];
        let mut sin = vec![0.0f32; seq * half];
        for token in 0..seq {
            for pair in 0..half {
                let inverse = 1.0 / crate::math::powf(theta, (2 * pair) as f32 / head_dim as f32);
                let angle = token as f32 * inverse;
                cos[token * half + pair] = crate::math::cos(angle);
                sin[token * half + pair] = crate::math::sin(angle);
            }
        }
        Self { half, cos, sin }
    }

    /// Rotates every head of `values` (`[seq][heads * head_dim]`) in place (half-split pairs).
    fn apply(&self, values: &mut [f32], seq: usize, heads: usize) {
        let half = self.half;
        let head_dim = 2 * half;
        for token in 0..seq {
            for head in 0..heads {
                let base = token * heads * head_dim + head * head_dim;
                for pair in 0..half {
                    let c = self.cos[token * half + pair];
                    let s = self.sin[token * half + pair];
                    let first = values[base + pair];
                    let second = values[base + pair + half];
                    values[base + pair] = first * c - second * s;
                    values[base + pair + half] = first * s + second * c;
                }
            }
        }
    }
}

/// In-place softmax (divides by the sum; the routing model's validated variant).
pub(crate) fn softmax(row: &mut [f32]) {
    let max = row
        .iter()
        .fold(f32::NEG_INFINITY, |acc, value| acc.max(*value));
    let mut sum = 0.0;
    for value in row.iter_mut() {
        *value = crate::math::exp(*value - max);
        sum += *value;
    }
    for value in row.iter_mut() {
        *value /= sum;
    }
}

/// Runs one encoder layer over `x` (`[seq][hidden]`) in place. The caller guarantees the shapes:
/// `x.len() == seq * hidden`, `rope` built for at least `seq` tokens, and projections of shapes
/// `[3h, h]`, `[h, h]`, `[2f, h]`, `[h, f]`.
pub fn run_layer(
    spec: &LayerSpec,
    layer: &LayerWeights<'_>,
    x: &mut [f32],
    seq: usize,
    rope: &Rope,
) {
    let hidden = spec.hidden;
    let heads = spec.heads;
    let head_dim = spec.head_dim;
    let ffn = spec.ffn;
    let [wqkv, wo, wi, wo_mlp] = layer.projections;
    let mut scratch = TileScratch {
        quantized: vec![0i8; TILE * hidden.max(ffn)],
        scales: [1.0; TILE],
    };

    // Attention input: norm, QKV projection.
    let mut q = vec![0.0f32; seq * hidden];
    let mut k = vec![0.0f32; seq * hidden];
    let mut v = vec![0.0f32; seq * hidden];
    let mut tile_in = vec![0.0f32; TILE * hidden];
    let mut qkv4 = vec![0.0f32; TILE * 3 * hidden];
    for tile in (0..seq).step_by(TILE) {
        let valid = (seq - tile).min(TILE);
        for lane in 0..valid {
            let row = &mut tile_in[lane * hidden..(lane + 1) * hidden];
            row.copy_from_slice(&x[(tile + lane) * hidden..(tile + lane + 1) * hidden]);
            if let Some(norm) = layer.attn_norm {
                layer_norm(row, norm, spec.eps);
            }
        }
        wqkv.apply_tile(&tile_in, valid, &mut scratch, &mut qkv4);
        for lane in 0..valid {
            let token = tile + lane;
            let base = lane * 3 * hidden;
            q[token * hidden..(token + 1) * hidden].copy_from_slice(&qkv4[base..base + hidden]);
            k[token * hidden..(token + 1) * hidden]
                .copy_from_slice(&qkv4[base + hidden..base + 2 * hidden]);
            v[token * hidden..(token + 1) * hidden]
                .copy_from_slice(&qkv4[base + 2 * hidden..base + 3 * hidden]);
        }
    }
    rope.apply(&mut q, seq, heads);
    rope.apply(&mut k, seq, heads);

    // Head-major attention.
    let mut qh = vec![0.0f32; heads * seq * head_dim];
    let mut kh = vec![0.0f32; heads * seq * head_dim];
    let mut vh = vec![0.0f32; heads * seq * head_dim];
    for head in 0..heads {
        for token in 0..seq {
            let src = token * hidden + head * head_dim;
            let dst = (head * seq + token) * head_dim;
            qh[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
            kh[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
            vh[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
        }
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attn = vec![0.0f32; seq * hidden];
    let mut scores = vec![0.0f32; seq];
    let mut out_row = vec![0.0f32; head_dim];
    for head in 0..heads {
        let base = head * seq * head_dim;
        for query in 0..seq {
            let q_row = &qh[base + query * head_dim..base + (query + 1) * head_dim];
            let (lo, hi) = match layer.window {
                Some(window) => (query.saturating_sub(window), (query + window + 1).min(seq)),
                None => (0, seq),
            };
            for key in lo..hi {
                let k_row = &kh[base + key * head_dim..base + (key + 1) * head_dim];
                scores[key - lo] = dot_f32(q_row, k_row) * scale;
            }
            softmax(&mut scores[..hi - lo]);
            out_row.fill(0.0);
            for key in lo..hi {
                let v_row = &vh[base + key * head_dim..base + (key + 1) * head_dim];
                axpy(scores[key - lo], v_row, &mut out_row);
            }
            let dst = query * hidden + head * head_dim;
            attn[dst..dst + head_dim].copy_from_slice(&out_row);
        }
    }

    // Attention output projection + residual.
    let mut proj4 = vec![0.0f32; TILE * hidden];
    for tile in (0..seq).step_by(TILE) {
        let valid = (seq - tile).min(TILE);
        tile_in[..valid * hidden].copy_from_slice(&attn[tile * hidden..(tile + valid) * hidden]);
        wo.apply_tile(&tile_in, valid, &mut scratch, &mut proj4);
        for (dst, add) in x[tile * hidden..(tile + valid) * hidden]
            .iter_mut()
            .zip(&proj4[..valid * hidden])
        {
            *dst += add;
        }
    }

    // GLU MLP + residual.
    let mut up4 = vec![0.0f32; TILE * 2 * ffn];
    let mut gate4 = vec![0.0f32; TILE * ffn];
    let mut down4 = vec![0.0f32; TILE * hidden];
    for tile in (0..seq).step_by(TILE) {
        let valid = (seq - tile).min(TILE);
        for lane in 0..valid {
            let row = &mut tile_in[lane * hidden..(lane + 1) * hidden];
            row.copy_from_slice(&x[(tile + lane) * hidden..(tile + lane + 1) * hidden]);
            layer_norm(row, layer.mlp_norm, spec.eps);
        }
        wi.apply_tile(&tile_in, valid, &mut scratch, &mut up4);
        for lane in 0..valid {
            let up = &up4[lane * 2 * ffn..(lane + 1) * 2 * ffn];
            let (input, gate) = up.split_at(ffn);
            for ((slot, input), gate) in gate4[lane * ffn..(lane + 1) * ffn]
                .iter_mut()
                .zip(input)
                .zip(gate)
            {
                *slot = spec.activation.apply(*input) * gate;
            }
        }
        wo_mlp.apply_tile(&gate4, valid, &mut scratch, &mut down4);
        for (dst, add) in x[tile * hidden..(tile + valid) * hidden]
            .iter_mut()
            .zip(&down4[..valid * hidden])
        {
            *dst += add;
        }
    }
}
