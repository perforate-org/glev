//! Sentence embeddings from a ModernBERT encoder pack (bekko-embedding-v1): token embedding with
//! LayerNorm, the encoder layers, the final norm, mean pooling over every token (the model's
//! `<bos>` and `<eos>` included, as sentence-transformers does) and L2 normalization.
//!
//! The pack is written by `examples/export_embedding_pack.rs`. Layer projections are per-row
//! symmetric INT8 (or F32 for a fidelity reference); the token table is INT8, INT4 or F32.
//! Tokenization is the caller's job (see `crate::text` behind the `tokenizer` feature).

use serde::Deserialize;

use crate::encoder::{Activation, LayerSpec, LayerWeights, Projection, Rope, run_layer};
use crate::kernels::layer_norm;
use crate::late::{LateConfig, LateInteraction};
use crate::pack::{Pack, Tensor};

/// Revision of the forward pass's numerics. Two runtimes with the same revision and the same pack
/// produce bit-identical embeddings on every target (native and wasm); a change that moves any
/// output bit bumps it, so a vector index can tell vectors of the old runtime from the new.
///
/// - 1: erf in f64 with libm `exp` (through glev 073b00b).
/// - 2: erf as XLA's f32 rational approximation (glev #16).
pub const EMBEDDING_NUMERICS: u32 = 2;

const DTYPE_F32: u8 = 0;
const DTYPE_INT8: u8 = 1;
const DTYPE_INT4: u8 = 3;

/// The `__config__` of an embedding pack.
#[derive(Clone, Debug, Deserialize)]
pub struct EmbeddingConfig {
    /// Marks the pack's kind; must be `"embedding"`.
    pub kind: String,
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    /// Per layer: `"full_attention"` or `"sliding_attention"`.
    pub layer_types: Vec<String>,
    pub norm_eps: f32,
    pub global_rope_theta: f32,
    pub local_rope_theta: f32,
    /// Sliding layers attend to keys at distance `<= sliding_window` (half of ModernBERT's
    /// `local_attention`).
    pub sliding_window: usize,
    /// `"gelu"` (exact) or `"gelu_tanh"`.
    pub activation: String,
    pub vocab: usize,
    /// Longest accepted input in tokens (the model's position limit).
    pub max_tokens: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    /// The late-interaction head and codebook for `RERANK`, when the pack carries them.
    #[serde(default)]
    pub late_interaction: Option<LateConfig>,
}

/// The token embedding table in whichever precision the pack stores.
enum TokenTable {
    F32(Vec<f32>),
    /// Row-major INT8 bytes with one F32 scale per row.
    Int8 {
        data: Vec<u8>,
        scales: Vec<f32>,
    },
    /// Two signed nibbles per byte (low nibble first) with one F32 scale per row.
    Int4 {
        data: Vec<u8>,
        scales: Vec<f32>,
    },
}

impl TokenTable {
    /// Dequantizes row `row` into `out` (`hidden` values). `row` is checked by the caller.
    fn row_into(&self, row: usize, out: &mut [f32]) {
        let hidden = out.len();
        match self {
            Self::F32(data) => out.copy_from_slice(&data[row * hidden..(row + 1) * hidden]),
            Self::Int8 { data, scales } => {
                let scale = scales[row];
                for (slot, byte) in out.iter_mut().zip(&data[row * hidden..(row + 1) * hidden]) {
                    *slot = f32::from(*byte as i8) * scale;
                }
            }
            Self::Int4 { data, scales } => {
                let scale = scales[row];
                let bytes = &data[row * hidden / 2..(row + 1) * hidden / 2];
                for (pair, byte) in out.as_chunks_mut::<2>().0.iter_mut().zip(bytes) {
                    // Sign-extend each nibble: move it to the top of an i8, then shift back.
                    pair[0] = f32::from(((byte << 4) as i8) >> 4) * scale;
                    pair[1] = f32::from((*byte as i8) >> 4) * scale;
                }
            }
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::F32(data) => data.len() * 4,
            Self::Int8 { data, scales } | Self::Int4 { data, scales } => {
                data.len() + scales.len() * 4
            }
        }
    }
}

struct Layer {
    attn_norm: Option<Vec<f32>>,
    mlp_norm: Vec<f32>,
    projections: [Projection; 4],
    sliding: bool,
}

/// A loaded embedding model.
pub struct EmbeddingModel {
    cfg: EmbeddingConfig,
    spec: LayerSpec,
    table: TokenTable,
    emb_norm: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    late: Option<LateInteraction>,
}

fn take(pack: &mut Pack, name: &str) -> Result<Tensor, String> {
    pack.tensors
        .remove(name)
        .ok_or_else(|| format!("pack has no {name}"))
}

pub(crate) fn take_vector(pack: &mut Pack, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let values = take(pack, name)?
        .f32()
        .ok_or_else(|| format!("{name}: expected F32"))?;
    if values.len() != len {
        return Err(format!(
            "{name}: expected {len} values, found {}",
            values.len()
        ));
    }
    Ok(values)
}

fn take_projection(
    pack: &mut Pack,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Projection, String> {
    let tensor = take(pack, name)?;
    if tensor.shape != [rows, cols] {
        return Err(format!(
            "{name}: expected shape [{rows}, {cols}], found {:?}",
            tensor.shape
        ));
    }
    match tensor.dtype {
        DTYPE_INT8 => {
            let (values, scales) = tensor.i8().ok_or_else(|| format!("{name}: not INT8"))?;
            if values.len() != rows * cols || scales.len() != rows {
                return Err(format!("{name}: INT8 payload does not match its shape"));
            }
            Ok(Projection::int8(values, scales, rows, cols))
        }
        DTYPE_F32 => {
            let weights = tensor.f32().ok_or_else(|| format!("{name}: not F32"))?;
            if weights.len() != rows * cols {
                return Err(format!("{name}: F32 payload does not match its shape"));
            }
            Ok(Projection::F32 {
                rows,
                cols,
                weights,
            })
        }
        other => Err(format!("{name}: unsupported projection dtype {other}")),
    }
}

fn take_table(pack: &mut Pack, vocab: usize, hidden: usize) -> Result<TokenTable, String> {
    let name = "encoder.embeddings.tok_embeddings.weight";
    let tensor = take(pack, name)?;
    if tensor.shape != [vocab, hidden] {
        return Err(format!(
            "{name}: expected shape [{vocab}, {hidden}], found {:?}",
            tensor.shape
        ));
    }
    let table = match tensor.dtype {
        DTYPE_F32 => TokenTable::F32(tensor.f32().ok_or_else(|| format!("{name}: not F32"))?),
        DTYPE_INT8 => TokenTable::Int8 {
            data: tensor.data,
            scales: tensor.scales,
        },
        DTYPE_INT4 if hidden.is_multiple_of(2) => TokenTable::Int4 {
            data: tensor.data,
            scales: tensor.scales,
        },
        other => return Err(format!("{name}: unsupported table dtype {other}")),
    };
    let (values, scale_count) = match &table {
        TokenTable::F32(data) => (data.len(), vocab),
        TokenTable::Int8 { data, scales } => (data.len(), scales.len()),
        TokenTable::Int4 { data, scales } => (data.len() * 2, scales.len()),
    };
    if values != vocab * hidden || scale_count != vocab {
        return Err(format!("{name}: payload does not match its shape"));
    }
    Ok(table)
}

impl EmbeddingModel {
    /// Builds the model from a parsed pack, moving the large tensors out of it.
    pub fn from_pack(mut pack: Pack) -> Result<Self, String> {
        let cfg: EmbeddingConfig = serde_json::from_slice(pack.config_bytes()?)
            .map_err(|error| format!("config: {error}"))?;
        if cfg.kind != "embedding" {
            return Err(format!("not an embedding pack (kind {:?})", cfg.kind));
        }
        if cfg.heads * cfg.head_dim != cfg.hidden || !cfg.head_dim.is_multiple_of(2) {
            return Err("config: heads * head_dim must equal hidden, head_dim even".into());
        }
        if cfg.layer_types.len() != cfg.layers {
            return Err("config: layer_types must list every layer".into());
        }
        let activation = match cfg.activation.as_str() {
            "gelu" => Activation::GeluErf,
            "gelu_tanh" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            other => return Err(format!("config: unsupported activation {other}")),
        };
        let (hidden, ffn) = (cfg.hidden, cfg.ffn);
        let mut layers = Vec::with_capacity(cfg.layers);
        for (index, kind) in cfg.layer_types.iter().enumerate() {
            let base = format!("encoder.layers.{index}");
            let sliding = match kind.as_str() {
                "sliding_attention" => true,
                "full_attention" => false,
                other => return Err(format!("config: unknown layer type {other}")),
            };
            // ModernBERT layer 0 uses nn.Identity for the pre-attention norm.
            let attn_norm = if index == 0 {
                None
            } else {
                Some(take_vector(
                    &mut pack,
                    &format!("{base}.attn_norm.weight"),
                    hidden,
                )?)
            };
            let mlp_norm = take_vector(&mut pack, &format!("{base}.mlp_norm.weight"), hidden)?;
            let projections = [
                take_projection(
                    &mut pack,
                    &format!("{base}.attn.Wqkv.weight"),
                    3 * hidden,
                    hidden,
                )?,
                take_projection(&mut pack, &format!("{base}.attn.Wo.weight"), hidden, hidden)?,
                take_projection(&mut pack, &format!("{base}.mlp.Wi.weight"), 2 * ffn, hidden)?,
                take_projection(&mut pack, &format!("{base}.mlp.Wo.weight"), hidden, ffn)?,
            ];
            layers.push(Layer {
                attn_norm,
                mlp_norm,
                projections,
                sliding,
            });
        }
        let table = take_table(&mut pack, cfg.vocab, hidden)?;
        let emb_norm = take_vector(&mut pack, "encoder.embeddings.norm.weight", hidden)?;
        let final_norm = take_vector(&mut pack, "encoder.final_norm.weight", hidden)?;
        let late = cfg
            .late_interaction
            .clone()
            .map(|late| LateInteraction::from_pack(&mut pack, late, hidden))
            .transpose()?;
        let spec = LayerSpec {
            hidden,
            heads: cfg.heads,
            head_dim: cfg.head_dim,
            ffn,
            eps: cfg.norm_eps,
            activation,
        };
        Ok(Self {
            cfg,
            spec,
            table,
            emb_norm,
            layers,
            final_norm,
            late,
        })
    }

    pub fn config(&self) -> &EmbeddingConfig {
        &self.cfg
    }

    /// Output dimensions.
    pub fn dims(&self) -> usize {
        self.cfg.hidden
    }

    /// Bytes held by the token table (the dominant part of the model's heap).
    pub fn table_bytes(&self) -> usize {
        self.table.bytes()
    }

    /// The late-interaction head, when the pack carries one.
    pub fn late(&self) -> Option<&LateInteraction> {
        self.late.as_ref()
    }

    /// Embeds one tokenized text (special tokens included, e.g. `<bos> ... <eos>`) into an
    /// L2-normalized vector of [`Self::dims`] values.
    pub fn embed_ids(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        self.pool(&self.token_vectors(ids)?)
    }

    /// One forward pass giving both the pooled vector ([`Self::embed_ids`]) and the projected
    /// late-interaction vectors (`ids.len() x dims` of the head, uncapped). `Err` when the pack
    /// carries no late-interaction head.
    pub fn embed_ids_with_late(&self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let late = self
            .late
            .as_ref()
            .ok_or("this embedding pack has no late-interaction head")?;
        let x = self.token_vectors(ids)?;
        Ok((self.pool(&x)?, late.project(&x)))
    }

    fn pool(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let hidden = self.cfg.hidden;
        let mut pooled = vec![0.0f32; hidden];
        for row in x.chunks_exact(hidden) {
            for (sum, value) in pooled.iter_mut().zip(row.iter()) {
                *sum += value;
            }
        }
        // Mean pooling then L2 normalization; the 1/seq factor cancels in the normalization.
        let norm = pooled.iter().map(|value| value * value).sum::<f32>().sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return Err("degenerate embedding".into());
        }
        for value in &mut pooled {
            *value /= norm;
        }
        Ok(pooled)
    }

    /// The final token vectors of one tokenized text (`ids.len() x hidden`, row-major, after the
    /// final norm): what [`Self::embed_ids`] pools and late interaction projects.
    pub fn token_vectors(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let hidden = self.cfg.hidden;
        let seq = ids.len();
        if seq == 0 {
            return Err("no tokens".into());
        }
        if seq > self.cfg.max_tokens {
            return Err(format!(
                "{seq} tokens exceed the limit of {}",
                self.cfg.max_tokens
            ));
        }
        if let Some(id) = ids.iter().find(|id| **id as usize >= self.cfg.vocab) {
            return Err(format!("token id {id} is outside the vocabulary"));
        }
        let mut x = vec![0.0f32; seq * hidden];
        for (row, id) in x.chunks_exact_mut(hidden).zip(ids) {
            self.table.row_into(*id as usize, row);
            layer_norm(row, &self.emb_norm, self.cfg.norm_eps);
        }
        let global = Rope::new(seq, self.cfg.head_dim, self.cfg.global_rope_theta);
        let local = (self.cfg.local_rope_theta != self.cfg.global_rope_theta)
            .then(|| Rope::new(seq, self.cfg.head_dim, self.cfg.local_rope_theta));
        for layer in &self.layers {
            let weights = LayerWeights {
                attn_norm: layer.attn_norm.as_deref(),
                mlp_norm: &layer.mlp_norm,
                projections: &layer.projections,
                window: layer.sliding.then_some(self.cfg.sliding_window),
            };
            let rope = match (&local, layer.sliding) {
                (Some(local), true) => local,
                _ => &global,
            };
            run_layer(&self.spec, &weights, &mut x, seq, rope);
        }
        for row in x.chunks_exact_mut(hidden) {
            layer_norm(row, &self.final_norm, self.cfg.norm_eps);
        }
        Ok(x)
    }
}
