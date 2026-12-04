//! Mean-pooled static embeddings compared by cosine.
//!
//! A text's vector is the mean of the table rows of its tokens; tokens without a row (pruned
//! scripts) and `[UNK]` are skipped, and a text with no row gets the zero vector (cosine 0).
//! The mean of INT8 rows is computed as an exact integer sum: the cosine does not depend on the
//! scale or the count, so neither is applied.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::wordpiece::WordPiece;

/// How many card vectors are cached before the cache is cleared.
pub const CARD_CACHE_LIMIT: usize = 4096;

/// A unit vector (or the zero vector for a text with no row).
pub type Vector = Arc<[f64]>;

/// A static embedding: tokenizer, INT8 table and the weight of its cosine in routing.
pub struct StaticEmbedding {
    model_version: u32,
    tokenizer: WordPiece,
    table: Vec<i8>,
    dim: usize,
    scale: f32,
    weight: f32,
    tokenizer_sha256: [u8; 32],
    /// Card vectors by SHA-256 of the card text.
    cards: Mutex<HashMap<[u8; 32], Vector>>,
}

impl std::fmt::Debug for StaticEmbedding {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StaticEmbedding")
            .field("model_version", &self.model_version)
            .field("vocab", &self.tokenizer.vocab_len())
            .field("rows", &self.rows())
            .field("dim", &self.dim)
            .field("weight", &self.weight)
            .finish_non_exhaustive()
    }
}

impl StaticEmbedding {
    pub(crate) fn new(
        model_version: u32,
        tokenizer: WordPiece,
        table: Vec<i8>,
        dim: usize,
        scale: f32,
        weight: f32,
        tokenizer_sha256: [u8; 32],
    ) -> Self {
        Self {
            model_version,
            tokenizer,
            table,
            dim,
            scale,
            weight,
            tokenizer_sha256,
            cards: Mutex::new(HashMap::new()),
        }
    }

    pub fn model_version(&self) -> u32 {
        self.model_version
    }

    pub fn tokenizer(&self) -> &WordPiece {
        &self.tokenizer
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn rows(&self) -> usize {
        self.table.len() / self.dim.max(1)
    }

    /// The dequantization scale (`value = int8 * scale`).
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// The weight `w` of the cosine in the routing score `log p + w · cos`.
    pub fn weight(&self) -> f32 {
        self.weight
    }

    /// SHA-256 of the `tokenizer.json` the vocabulary was taken from.
    pub fn tokenizer_sha256(&self) -> &[u8; 32] {
        &self.tokenizer_sha256
    }

    /// The unit mean vector of `text` (zero when no token has a row).
    pub fn vector(&self, text: &str) -> Vector {
        let mut sum = vec![0i32; self.dim];
        let unk = self.tokenizer.unk_id();
        for piece in self.tokenizer.encode(text) {
            let Some(row) = piece.row.filter(|_| piece.id != unk) else {
                continue;
            };
            let start = row as usize * self.dim;
            if let Some(values) = self.table.get(start..start + self.dim) {
                for (total, value) in sum.iter_mut().zip(values) {
                    *total += i32::from(*value);
                }
            }
        }
        let norm = sum
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            .sqrt();
        if norm == 0.0 {
            return vec![0.0; self.dim].into();
        }
        sum.iter().map(|value| f64::from(*value) / norm).collect()
    }

    /// The vector of a card text, cached by the text's SHA-256 (cards repeat across questions).
    pub fn card_vector(&self, text: &str) -> Vector {
        let key: [u8; 32] = Sha256::digest(text.as_bytes()).into();
        let mut cards = self
            .cards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(vector) = cards.get(&key) {
            return Arc::clone(vector);
        }
        let vector = self.vector(text);
        if cards.len() >= CARD_CACHE_LIMIT {
            cards.clear();
        }
        cards.insert(key, Arc::clone(&vector));
        vector
    }

    /// Number of cached card vectors.
    pub fn cached_cards(&self) -> usize {
        self.cards
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Cosine of the question with each card text, in card order.
    pub fn cosines<'t>(
        &self,
        question: &str,
        cards: impl IntoIterator<Item = &'t str>,
    ) -> Vec<f64> {
        let question = self.vector(question);
        cards
            .into_iter()
            .map(|card| cosine(&question, &self.card_vector(card)))
            .collect()
    }
}

/// Dot product of two unit (or zero) vectors.
pub fn cosine(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}
