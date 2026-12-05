//! The production pairing: the student orders the cards, the frozen router says how sure.
//!
//! The student ranks better but is confident on out-of-scope questions the rule misses, where the
//! frozen router stays near uniform. So the hybrid gives the frozen router's probabilities,
//! sorted, to the cards in the student's order: the top probability (what the per-graph abstain
//! threshold and its calibration read) is exactly the frozen router's, and the chosen card is the
//! student's. Existing thresholds therefore keep their meaning.
//!
//! With a static embedding ([`Hybrid::with_embedding`]), the cards are ordered by
//! `ln p_student + w · cos(question, card)` instead of `p_student` alone, `w` being the
//! embedding artifact's weight; the confidence is unchanged.

use glev_decide::{DecideError, Decider, ModelVersion, Request, Response};
use glev_general_router::{
    Router, RoutingContext, RoutingState, answer_routing, context_features, softmax,
};

use glev_embed::StaticEmbedding;

use crate::model::{Student, card_text, dot};

/// How far below the previous rank a tied confidence value is moved (far inside the 1e-6 total
/// tolerance of a distribution, so the values still sum to one).
const TIE_STEP: f64 = 1e-12;

/// Floor of the student probability under the logarithm (as the offline probe computed it).
const PROBABILITY_FLOOR: f64 = 1e-12;

/// The model name hybrid answers carry.
pub const HYBRID_MODEL: &str = "glev-hybrid";

/// The frozen router's confidence over the student's ranking.
#[derive(Clone, Copy, Debug)]
pub struct Hybrid<'a> {
    student: &'a Student,
    router: &'a Router,
    embedding: Option<&'a StaticEmbedding>,
}

/// Orders `(id, probability)` by descending probability, ties by id.
fn ranked(mut values: Vec<(String, f64)>) -> Vec<(String, f64)> {
    values.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    values
}

impl<'a> Hybrid<'a> {
    /// The student's ranking alone (`glev-hybrid` v2 with the shipped student).
    pub fn new(student: &'a Student, router: &'a Router) -> Self {
        Self {
            student,
            router,
            embedding: None,
        }
    }

    /// The student's distribution with the embedding's cosine as a tie-breaker.
    pub fn with_embedding(
        student: &'a Student,
        router: &'a Router,
        embedding: &'a StaticEmbedding,
    ) -> Self {
        Self {
            student,
            router,
            embedding: Some(embedding),
        }
    }

    /// The version answers carry: the student's version plus one (so it never equals a frozen
    /// router version, 1), plus the embedding's version when there is one (`glev-hybrid` v4 for
    /// student v1 with embedding v2).
    pub fn version(&self) -> u32 {
        self.student
            .model_version()
            .saturating_add(1)
            .saturating_add(self.embedding.map_or(0, StaticEmbedding::model_version))
    }

    /// The score each card is ranked by: the student's probability, or with an embedding
    /// `ln p + w · cos` (the softmax of it ranks the same way).
    fn ranking_scores(
        &self,
        question: &str,
        context: &RoutingContext,
        student: Vec<f64>,
    ) -> Vec<f64> {
        let Some(embedding) = self.embedding else {
            return student;
        };
        let weight = f64::from(embedding.weight());
        let texts = context.operations.iter().map(card_text).collect::<Vec<_>>();
        let cosines = embedding.cosines(question, texts.iter().map(String::as_str));
        student
            .into_iter()
            .zip(cosines)
            .map(|(probability, cosine)| probability.max(PROBABILITY_FLOOR).ln() + weight * cosine)
            .collect()
    }

    /// The frozen router's probabilities, largest first, assigned to the cards in the ranking's
    /// order. Returned in card order. The card features are computed once for both models.
    pub fn probabilities(&self, question: &str, context: &RoutingContext) -> Vec<(String, f64)> {
        let (ids, vectors) = context_features(question, context);
        let student = softmax(&self.student.logits(question, context, &vectors));
        let scores = self.ranking_scores(question, context, student);
        let order = ranked(ids.iter().cloned().zip(scores).collect());
        let frozen = vectors
            .iter()
            .map(|features| dot(self.router.weights(), features))
            .collect::<Vec<_>>();
        let mut confidence = softmax(&frozen);
        confidence.sort_by(|left, right| right.total_cmp(left));
        // The frozen router often ties cards (equal features give equal logits). A tie would let
        // the id tie-break, not the student, pick among them, so each later value sits at least
        // TIE_STEP below the one before; the top value, which the threshold reads, is unchanged.
        for index in 1..confidence.len() {
            let ceiling = (confidence[index - 1] - TIE_STEP).max(0.0);
            if confidence[index] > ceiling {
                confidence[index] = ceiling;
            }
        }
        let assigned = order
            .into_iter()
            .zip(confidence)
            .map(|((id, _), probability)| (id, probability))
            .collect::<Vec<_>>();
        context
            .operations
            .iter()
            .filter_map(|card| assigned.iter().find(|(id, _)| *id == card.id).cloned())
            .collect()
    }

    /// The cards from most to least likely and the top probability, like [`Router::predict`].
    pub fn predict(&self, question: &str, context: &RoutingContext) -> (Vec<String>, f64) {
        let ordered = ranked(self.probabilities(question, context));
        let maximum = ordered.first().map_or(0.0, |(_, probability)| *probability);
        (ordered.into_iter().map(|(id, _)| id).collect(), maximum)
    }
}

impl Decider for Hybrid<'_> {
    type State = RoutingState;

    fn model(&self) -> ModelVersion {
        ModelVersion::new(HYBRID_MODEL, self.version())
    }

    fn decide(&self, request: &Request<RoutingState>) -> Result<Response, DecideError> {
        answer_routing(Decider::model(self), request, |question, context| {
            self.probabilities(question, context)
        })
    }
}
