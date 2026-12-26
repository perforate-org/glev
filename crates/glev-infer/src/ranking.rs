//! How well a passage answers a query, from a ModernBERT cross-encoder (hs-rerank-1): one forward
//! pass over the query and the passage together, whose first token's vector (or the mean of all)
//! goes through a dense layer and one more to a logit.
//!
//! The pack is written by `examples/export_embedding_pack.rs` from a model with a classifier
//! (transformers' `ModernBertForSequenceClassification` with one label). Tokenization is the
//! caller's job (see [`crate::text::TextRanker`] behind the `tokenizer` feature).

use serde::Deserialize;

use crate::encoder::Activation;
use crate::kernels::{dot_f32, layer_norm};
use crate::pack::Pack;
use crate::stack::{Stack, StackConfig, activation, take_vector};

/// Which token vectors the head reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pooling {
    /// The first token's.
    Cls,
    /// The mean of every token's, special tokens included.
    Mean,
}

/// The `__config__` of a ranking pack.
#[derive(Clone, Debug, Deserialize)]
pub struct RankingConfig {
    /// Marks the pack's kind; must be `"ranking"`.
    pub kind: String,
    #[serde(flatten)]
    pub stack: StackConfig,
    pub pooling: Pooling,
    /// The head's activation, named as the encoder's.
    pub head_activation: String,
}

/// The layers over the pooled vector: `out · norm(activation(dense · x)) + bias`.
struct Head {
    pooling: Pooling,
    activation: Activation,
    /// `hidden x hidden`, row-major.
    dense: Vec<f32>,
    norm: Vec<f32>,
    out: Vec<f32>,
    bias: f32,
    eps: f32,
}

impl Head {
    fn from_pack(pack: &mut Pack, cfg: &RankingConfig) -> Result<Self, String> {
        let hidden = cfg.stack.hidden;
        let bias = take_vector(pack, "classifier.bias", 1)?;
        Ok(Self {
            pooling: cfg.pooling,
            activation: activation(&cfg.head_activation)?,
            dense: take_vector(pack, "head.dense.weight", hidden * hidden)?,
            norm: take_vector(pack, "head.norm.weight", hidden)?,
            out: take_vector(pack, "classifier.weight", hidden)?,
            bias: bias.first().copied().unwrap_or_default(),
            eps: cfg.stack.norm_eps,
        })
    }

    fn pool(&self, tokens: &[f32]) -> Vec<f32> {
        let hidden = self.out.len();
        match self.pooling {
            Pooling::Cls => tokens.iter().take(hidden).copied().collect(),
            Pooling::Mean => {
                let mut mean = vec![0.0f32; hidden];
                for row in tokens.chunks_exact(hidden) {
                    for (sum, value) in mean.iter_mut().zip(row) {
                        *sum += value;
                    }
                }
                let count = (tokens.len() / hidden) as f32;
                for value in &mut mean {
                    *value /= count;
                }
                mean
            }
        }
    }

    fn logit(&self, tokens: &[f32]) -> f32 {
        let pooled = self.pool(tokens);
        let mut x: Vec<f32> = self
            .dense
            .chunks_exact(self.out.len())
            .map(|row| self.activation.apply(dot_f32(row, &pooled)))
            .collect();
        layer_norm(&mut x, &self.norm, self.eps);
        dot_f32(&self.out, &x) + self.bias
    }
}

/// A loaded ranking model.
pub struct RankingModel {
    stack: Stack,
    head: Head,
}

impl RankingModel {
    /// Builds the model from a parsed pack, moving the large tensors out of it.
    pub fn from_pack(mut pack: Pack) -> Result<Self, String> {
        let cfg: RankingConfig = serde_json::from_slice(pack.config_bytes()?)
            .map_err(|error| format!("config: {error}"))?;
        if cfg.kind != "ranking" {
            return Err(format!("not a ranking pack (kind {:?})", cfg.kind));
        }
        let head = Head::from_pack(&mut pack, &cfg)?;
        let stack = Stack::from_pack(&mut pack, cfg.stack)?;
        Ok(Self { stack, head })
    }

    /// The encoder's configuration.
    pub fn config(&self) -> &StackConfig {
        self.stack.config()
    }

    /// The logit of one tokenized pair (`<bos> query <eos> passage <eos>`): the higher, the better
    /// the passage answers.
    pub fn score_ids(&self, ids: &[u32]) -> Result<f32, String> {
        let logit = self.head.logit(&self.stack.token_vectors(ids)?);
        if logit.is_finite() {
            Ok(logit)
        } else {
            Err("degenerate score".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Head, Pooling};
    use crate::encoder::Activation;
    use crate::kernels::gelu_erf;

    fn head(pooling: Pooling) -> Head {
        Head {
            pooling,
            activation: Activation::GeluErf,
            // Swaps the two values.
            dense: vec![0.0, 1.0, 1.0, 0.0],
            norm: vec![2.0, 3.0],
            out: vec![0.5, 1.0],
            bias: 0.25,
            eps: 0.0,
        }
    }

    /// Worked by hand: the norm of any two distinct values is -1 and 1, times its weights.
    #[test]
    fn the_head_reads_the_vector_its_pooling_gives() {
        // First token (3, 1): swapped to (1, 3), the first the lower: -2 * 0.5 + 3 * 1 + 0.25.
        let tokens = [3.0, 1.0, -9.0, 5.0];
        assert!(gelu_erf(1.0) < gelu_erf(3.0));
        assert!((head(Pooling::Cls).logit(&tokens) - 2.25).abs() < 1e-5);
        // The mean (-3, 3): swapped to (3, -3), the first the higher: 2 * 0.5 - 3 * 1 + 0.25.
        assert_eq!(head(Pooling::Mean).pool(&tokens), [-3.0, 3.0]);
        assert!((head(Pooling::Mean).logit(&tokens) + 1.75).abs() < 1e-5);
    }
}
