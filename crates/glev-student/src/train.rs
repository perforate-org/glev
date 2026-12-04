//! Training: softmax cross-entropy against a mixed target, AdaGrad, deterministic for a seed.
//!
//! The target of each question is `alpha * one_hot(expected) + (1 - alpha) * teacher`, where the
//! teacher distribution is renormalised over the context's cards (the teacher's abstain option is
//! dropped: out of scope stays with the rules). With no teacher row the target is the one-hot.

use glev_general_router::{FEATURE_NAMES, RoutingContext, context_features, softmax};

use crate::grams::grams;
use crate::model::{Shape, Student, card_text, dot, pool};

/// One training question, already hashed and featurised.
#[derive(Clone, Debug)]
pub struct Example {
    question: Vec<u32>,
    cards: Vec<Vec<u32>>,
    features: Vec<Vec<f64>>,
    target: Vec<f64>,
}

impl Example {
    /// Hashes and featurises a question against its context, with `target` over the cards in
    /// context order. Returns `None` when the target does not fit the cards or sums to zero.
    pub fn new(
        question: &str,
        context: &RoutingContext,
        target: Vec<f64>,
        buckets: u32,
    ) -> Option<Self> {
        let total: f64 = target.iter().sum();
        if target.len() != context.operations.len()
            || !total.is_finite()
            || total <= 0.0
            || target.iter().any(|value| *value < 0.0)
        {
            return None;
        }
        let (_, features) = context_features(question, context);
        Some(Self {
            question: grams(question, buckets),
            cards: context
                .operations
                .iter()
                .map(|card| grams(&card_text(card), buckets))
                .collect(),
            features,
            target: target.into_iter().map(|value| value / total).collect(),
        })
    }
}

/// Hyperparameters. Every run with the same config and examples gives the same bits.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub model_version: u32,
    pub buckets: u32,
    pub dim: u32,
    pub epochs: u32,
    pub learning_rate: f64,
    /// Learning rate of the feature-logit weights; 0 keeps the frozen router's weights.
    pub base_learning_rate: f64,
    pub l2: f64,
    pub init_scale: f64,
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_version: 1,
            buckets: 1 << 14,
            dim: 32,
            epochs: 12,
            learning_rate: 0.05,
            base_learning_rate: 0.01,
            l2: 1e-6,
            init_scale: 0.05,
            seed: 7,
        }
    }
}

/// SplitMix64: a small deterministic generator for initialisation and shuffling.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    /// Uniform in [-1, 1).
    fn signed_unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next() % (bound.max(1) as u64)).unwrap_or(0)
    }
}

const EPSILON: f64 = 1e-8;

struct Adagrad {
    accumulated: Vec<f64>,
}

impl Adagrad {
    fn new(len: usize) -> Self {
        Self {
            accumulated: vec![0.0; len],
        }
    }

    fn step_f64(&mut self, weights: &mut [f64], index: usize, gradient: f64, rate: f64) {
        if let (Some(weight), Some(total)) =
            (weights.get_mut(index), self.accumulated.get_mut(index))
        {
            *total += gradient * gradient;
            *weight -= rate * gradient / (total.sqrt() + EPSILON);
        }
    }

    fn step_f32(&mut self, weights: &mut [f32], index: usize, gradient: f64, rate: f64) {
        if let (Some(weight), Some(total)) =
            (weights.get_mut(index), self.accumulated.get_mut(index))
        {
            *total += gradient * gradient;
            *weight -= (rate * gradient / (total.sqrt() + EPSILON)) as f32;
        }
    }
}

/// Applies `gradient` (a pooled-vector gradient) to every row named by `rows`.
fn step_rows(
    table: &mut [f32],
    optimizer: &mut Adagrad,
    rows: &[u32],
    gradient: &[f64],
    config: &Config,
) {
    if rows.is_empty() {
        return;
    }
    let dim = gradient.len();
    let scale = 1.0 / (rows.len() as f64).sqrt();
    for &row in rows {
        let start = row as usize * dim;
        for (offset, value) in gradient.iter().enumerate() {
            let index = start + offset;
            let weight = table.get(index).copied().map_or(0.0, f64::from);
            optimizer.step_f32(
                table,
                index,
                value * scale + config.l2 * weight,
                config.learning_rate,
            );
        }
    }
}

/// Trains a student from `base` (the frozen router's weights) on `examples`.
pub fn train(examples: &[Example], base: &[f64], config: &Config) -> Student {
    let shape = Shape {
        buckets: config.buckets.max(1),
        dim: config.dim.max(1),
        features: u32::try_from(FEATURE_NAMES.len()).unwrap_or(u32::MAX),
    };
    let dim = shape.dim as usize;
    let mut random = SplitMix(config.seed);
    let mut init = |len: usize| -> Vec<f32> {
        (0..len)
            .map(|_| (random.signed_unit() * config.init_scale) as f32)
            .collect()
    };
    let mut query = init(shape.table_len());
    let mut card = init(shape.table_len());
    let mut base = base.to_vec();
    let mut base_optimizer = Adagrad::new(base.len());
    let mut query_optimizer = Adagrad::new(query.len());
    let mut card_optimizer = Adagrad::new(card.len());
    let mut order = (0..examples.len()).collect::<Vec<_>>();

    for _ in 0..config.epochs {
        for index in (1..order.len()).rev() {
            let other = random.below(index + 1);
            order.swap(index, other);
        }
        for &index in &order {
            let Some(example) = examples.get(index) else {
                continue;
            };
            let question = pool(&query, dim, &example.question);
            let cards = example
                .cards
                .iter()
                .map(|rows| pool(&card, dim, rows))
                .collect::<Vec<_>>();
            let logits = example
                .features
                .iter()
                .zip(&cards)
                .map(|(features, vector)| dot(&base, features) + dot(&question, vector))
                .collect::<Vec<_>>();
            let errors = softmax(&logits)
                .into_iter()
                .zip(&example.target)
                .map(|(probability, target)| probability - target)
                .collect::<Vec<_>>();

            if config.base_learning_rate > 0.0 {
                for position in 0..base.len() {
                    let gradient = errors
                        .iter()
                        .zip(&example.features)
                        .map(|(error, features)| {
                            error * features.get(position).copied().unwrap_or(0.0)
                        })
                        .sum::<f64>();
                    base_optimizer.step_f64(
                        &mut base,
                        position,
                        gradient,
                        config.base_learning_rate,
                    );
                }
            }
            let mut question_gradient = vec![0.0; dim];
            for (error, vector) in errors.iter().zip(&cards) {
                for (total, value) in question_gradient.iter_mut().zip(vector) {
                    *total += error * value;
                }
            }
            for (error, rows) in errors.iter().zip(&example.cards) {
                let gradient = question
                    .iter()
                    .map(|value| error * value)
                    .collect::<Vec<_>>();
                step_rows(&mut card, &mut card_optimizer, rows, &gradient, config);
            }
            step_rows(
                &mut query,
                &mut query_optimizer,
                &example.question,
                &question_gradient,
                config,
            );
        }
    }
    Student {
        model_version: config.model_version,
        shape,
        base,
        query,
        card,
    }
}
