//! Sentence embeddings from a ModernBERT encoder pack (bekko-embedding-v1): token embedding with
//! LayerNorm, the encoder layers, the final norm, mean pooling over every token (the model's
//! `<bos>` and `<eos>` included, as sentence-transformers does) and L2 normalization.
//!
//! The pack is written by `examples/export_embedding_pack.rs`. Layer projections are per-row
//! symmetric INT8 (or F32 for a fidelity reference); the token table is INT8, INT4 or F32.
//! Tokenization is the caller's job (see `crate::text` behind the `tokenizer` feature).

use serde::Deserialize;

use crate::late::{LateConfig, LateInteraction};
use crate::pack::Pack;
use crate::stack::{Stack, StackConfig};

/// Revision of the forward pass's numerics. Two runtimes with the same revision and the same pack
/// produce bit-identical embeddings on every target (native and wasm); a change that moves any
/// output bit bumps it, so a vector index can tell vectors of the old runtime from the new.
///
/// - 1: erf in f64 with libm `exp` (through glev 073b00b).
/// - 2: erf as XLA's f32 rational approximation (glev #16).
pub const EMBEDDING_NUMERICS: u32 = 2;

/// The `__config__` of an embedding pack.
#[derive(Clone, Debug, Deserialize)]
pub struct EmbeddingConfig {
    /// Marks the pack's kind; must be `"embedding"`.
    pub kind: String,
    #[serde(flatten)]
    pub stack: StackConfig,
    /// The late-interaction head and codebook for `RERANK`, when the pack carries them.
    #[serde(default)]
    pub late_interaction: Option<LateConfig>,
}

/// A loaded embedding model.
pub struct EmbeddingModel {
    stack: Stack,
    late: Option<LateInteraction>,
}

impl EmbeddingModel {
    /// Builds the model from a parsed pack, moving the large tensors out of it.
    pub fn from_pack(mut pack: Pack) -> Result<Self, String> {
        let cfg: EmbeddingConfig = serde_json::from_slice(pack.config_bytes()?)
            .map_err(|error| format!("config: {error}"))?;
        if cfg.kind != "embedding" {
            return Err(format!("not an embedding pack (kind {:?})", cfg.kind));
        }
        let hidden = cfg.stack.hidden;
        let stack = Stack::from_pack(&mut pack, cfg.stack)?;
        let late = cfg
            .late_interaction
            .map(|late| LateInteraction::from_pack(&mut pack, late, hidden))
            .transpose()?;
        Ok(Self { stack, late })
    }

    /// The encoder's configuration.
    pub fn config(&self) -> &StackConfig {
        self.stack.config()
    }

    /// Output dimensions.
    pub fn dims(&self) -> usize {
        self.config().hidden
    }

    /// Bytes held by the token table (the dominant part of the model's heap).
    pub fn table_bytes(&self) -> usize {
        self.stack.table_bytes()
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
        let hidden = self.config().hidden;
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

    /// What [`Self::embed_ids`] pools and late interaction projects
    /// ([`Stack::token_vectors`]).
    pub fn token_vectors(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        self.stack.token_vectors(ids)
    }
}
