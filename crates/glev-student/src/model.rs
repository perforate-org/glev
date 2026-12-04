//! The student: the frozen router's feature logit plus a hashed n-gram two-tower match.
//!
//! For a question `q` and an operation card `c`, the logit is
//! `base · features(q, c) + query(q) · card(c)`, where `query` and `card` pool the rows of two
//! embedding tables over the grams of the question and of the card text (sum / sqrt(count)).
//! The probabilities are the softmax over the context's cards, as in the frozen router.

use glev_general_router::{OperationCard, RoutingContext, context_features, softmax};

use crate::grams::grams;

/// The model name answers carry.
pub const STUDENT_MODEL: &str = "glev-student";

/// The shape of a student: hashed rows, embedding width and the feature-logit width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub buckets: u32,
    pub dim: u32,
    pub features: u32,
}

impl Shape {
    /// Number of `f32` values in one embedding table.
    pub fn table_len(&self) -> usize {
        usize::try_from(u64::from(self.buckets) * u64::from(self.dim)).unwrap_or(usize::MAX)
    }
}

/// A trained student. Built by [`crate::train::train`] or read by [`Student::from_bytes`].
#[derive(Clone, Debug, PartialEq)]
pub struct Student {
    pub(crate) model_version: u32,
    pub(crate) shape: Shape,
    pub(crate) base: Vec<f64>,
    pub(crate) query: Vec<f32>,
    pub(crate) card: Vec<f32>,
}

/// Sum of the rows of `table` named by `rows`, scaled by 1/sqrt(count).
pub(crate) fn pool(table: &[f32], dim: usize, rows: &[u32]) -> Vec<f64> {
    let mut pooled = vec![0.0f64; dim];
    for &row in rows {
        let start = row as usize * dim;
        if let Some(values) = table.get(start..start + dim) {
            for (total, value) in pooled.iter_mut().zip(values) {
                *total += f64::from(*value);
            }
        }
    }
    if !rows.is_empty() {
        let scale = 1.0 / (rows.len() as f64).sqrt();
        pooled.iter_mut().for_each(|value| *value *= scale);
    }
    pooled
}

pub(crate) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

/// The text the card tower reads for one card (the reranker's card text).
pub fn card_text(card: &OperationCard) -> String {
    RoutingContext::operation_text(card)
}

impl Student {
    pub fn model_version(&self) -> u32 {
        self.model_version
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// The feature-logit weights (the frozen router's weights at initialisation).
    pub fn base(&self) -> &[f64] {
        &self.base
    }

    /// The probability of each operation card of `context` answering `question`, in card order.
    pub fn probabilities(&self, question: &str, context: &RoutingContext) -> Vec<(String, f64)> {
        let (ids, vectors) = context_features(question, context);
        let logits = self.logits(question, context, &vectors);
        ids.into_iter().zip(softmax(&logits)).collect()
    }

    /// The student's logit for each card, given the cards' feature vectors (computed once and
    /// shared with the frozen router by [`crate::Hybrid`]).
    pub(crate) fn logits(
        &self,
        question: &str,
        context: &RoutingContext,
        vectors: &[Vec<f64>],
    ) -> Vec<f64> {
        let dim = self.shape.dim as usize;
        let query = pool(&self.query, dim, &grams(question, self.shape.buckets));
        context
            .operations
            .iter()
            .zip(vectors)
            .map(|(card, features)| {
                let card_vector = pool(
                    &self.card,
                    dim,
                    &grams(&card_text(card), self.shape.buckets),
                );
                dot(&self.base, features) + dot(&query, &card_vector)
            })
            .collect()
    }
}
