//! The Gleaph routing student.
//!
//! The frozen router's feature logit plus a hashed character/word n-gram two-tower match between
//! the question and each operation card, distilled from a teacher decision model's distributions
//! mixed with the expected operation. It answers the same routing request as the frozen router
//! (see [`glev_general_router::route_request`]), so `glev-eval` scores both the same way.
//! No tokenizer asset: the grams are hashed ([`grams`]).

pub mod artifact;
pub mod grams;
pub mod model;
pub mod train;

use glev_decide::{DecideError, Decider, ModelVersion, Request, Response};
use glev_general_router::{RoutingState, answer_routing};

pub use artifact::ArtifactError;
pub use model::{STUDENT_MODEL, Shape, Student};
pub use train::{Config, Example, train};

impl Decider for Student {
    type State = RoutingState;

    fn model(&self) -> ModelVersion {
        ModelVersion::new(STUDENT_MODEL, self.model_version())
    }

    fn decide(&self, request: &Request<RoutingState>) -> Result<Response, DecideError> {
        answer_routing(Decider::model(self), request, |question, context| {
            self.probabilities(question, context)
        })
    }
}
