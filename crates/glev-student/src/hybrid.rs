//! The production pairing: the student orders the cards, the frozen router says how sure.
//!
//! The student ranks better but is confident on out-of-scope questions the rule misses, where the
//! frozen router stays near uniform. So the hybrid gives the frozen router's probabilities,
//! sorted, to the cards in the student's order: the top probability (what the per-graph abstain
//! threshold and its calibration read) is exactly the frozen router's, and the chosen card is the
//! student's. Existing thresholds therefore keep their meaning.

use glev_decide::{DecideError, Decider, ModelVersion, Request, Response};
use glev_general_router::{
    Router, RoutingContext, RoutingState, answer_routing, context_features, softmax,
};

use crate::model::{Student, dot};

/// How far below the previous rank a tied confidence value is moved (far inside the 1e-6 total
/// tolerance of a distribution, so the values still sum to one).
const TIE_STEP: f64 = 1e-12;

/// The model name hybrid answers carry.
pub const HYBRID_MODEL: &str = "glev-hybrid";

/// The frozen router's confidence over the student's ranking.
#[derive(Clone, Copy, Debug)]
pub struct Hybrid<'a> {
    student: &'a Student,
    router: &'a Router,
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
    pub fn new(student: &'a Student, router: &'a Router) -> Self {
        Self { student, router }
    }

    /// The version answers carry: the student's version, offset so it never equals a frozen
    /// router version (1).
    pub fn version(&self) -> u32 {
        self.student.model_version().saturating_add(1)
    }

    /// The frozen router's probabilities, largest first, assigned to the cards in the student's
    /// order. Returned in card order. The card features are computed once for both models.
    pub fn probabilities(&self, question: &str, context: &RoutingContext) -> Vec<(String, f64)> {
        let (ids, vectors) = context_features(question, context);
        let student = softmax(&self.student.logits(question, context, &vectors));
        let order = ranked(ids.iter().cloned().zip(student).collect());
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
