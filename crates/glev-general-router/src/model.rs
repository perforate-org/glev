//! Conditional-logit scoring over operation-card feature vectors.

use crate::artifact::Artifact;
use crate::context::RoutingContext;
use crate::features::context_features;

#[derive(Clone, Debug)]
pub struct Router {
    artifact: Artifact,
    weights: Vec<f64>,
}

impl Router {
    pub fn new(artifact: Artifact) -> Self {
        let weights = artifact
            .schema_conditioned
            .weights_hex
            .iter()
            .map(|hex| f64::from_bits(u64::from_str_radix(hex, 16).expect("validated weight bits")))
            .collect();
        Self { artifact, weights }
    }

    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    pub fn artifact(&self) -> &Artifact {
        &self.artifact
    }

    pub fn probabilities(&self, question: &str, context: &RoutingContext) -> Vec<(String, f64)> {
        let (ids, vectors) = context_features(question, context);
        let weights = &self.weights;
        let logits = vectors
            .iter()
            .map(|vector| {
                weights
                    .iter()
                    .zip(vector)
                    .map(|(weight, value)| weight * value)
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let probabilities = softmax(&logits);
        ids.into_iter().zip(probabilities).collect()
    }

    pub fn predict(&self, question: &str, context: &RoutingContext) -> (Vec<String>, f64) {
        let mut values = self.probabilities(question, context);
        let maximum = values
            .iter()
            .map(|(_, probability)| *probability)
            .fold(f64::NEG_INFINITY, f64::max);
        values.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.0.cmp(&right.0))
        });
        (values.into_iter().map(|(id, _)| id).collect(), maximum)
    }
}

pub fn softmax(logits: &[f64]) -> Vec<f64> {
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exponents = logits
        .iter()
        .map(|value| (value - maximum).exp())
        .collect::<Vec<_>>();
    let total: f64 = exponents.iter().sum();
    exponents.into_iter().map(|value| value / total).collect()
}
