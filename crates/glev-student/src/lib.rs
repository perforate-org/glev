//! The Gleaph routing student.
//!
//! The frozen router's feature logit plus a hashed character/word n-gram two-tower match between
//! the question and each operation card, distilled from a teacher decision model's distributions
//! mixed with the expected operation. It answers the same routing request as the frozen router
//! (see [`glev_general_router::route_request`]), so `glev-eval` scores both the same way.
//! No tokenizer asset: the grams are hashed ([`grams`]).

pub mod artifact;
pub mod grams;
pub mod hybrid;
pub mod model;
pub mod train;

use glev_decide::{DecideError, Decider, ModelVersion, Request, Response};
use glev_general_router::{RoutingState, answer_routing};

pub use artifact::ArtifactError;
pub use hybrid::{HYBRID_MODEL, Hybrid};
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

/// The student checked into this crate (`artifacts/student-v1.json` records how it was trained).
/// The checksum and shape checks run on first use.
pub fn frozen_student() -> Result<&'static Student, ArtifactError> {
    static STUDENT: std::sync::OnceLock<Result<Student, ArtifactError>> =
        std::sync::OnceLock::new();
    STUDENT
        .get_or_init(|| Student::from_bytes(include_bytes!("../artifacts/student-v1.bin")))
        .as_ref()
        .map_err(Clone::clone)
}

/// Why the shipped hybrid could not be loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HybridError {
    Student(ArtifactError),
    Router(glev_general_router::artifact::ArtifactError),
    Embedding(glev_embed::ArtifactError),
}

impl std::fmt::Display for HybridError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Student(error) => write!(formatter, "invalid student artifact: {error}"),
            Self::Router(error) => error.fmt(formatter),
            Self::Embedding(error) => write!(formatter, "invalid embedding artifact: {error}"),
        }
    }
}

impl std::error::Error for HybridError {}

/// The margin of the "none of these" card in [`frozen_hybrid`], chosen on the dev splits for the
/// shipped embedding (`experiments/static_embed/README.md`).
pub const NONE_CARD_MARGIN: f64 = 0.1;

/// The production route (`glev-hybrid` v6): the shipped student's distribution with the shipped
/// static embedding (fine-tuned table, model version 4) as a tie-breaker, the frozen router's
/// confidence, and abstention when the question is nearer the "none of these" card than every
/// operation card by more than [`NONE_CARD_MARGIN`].
pub fn frozen_hybrid() -> Result<Hybrid<'static>, HybridError> {
    frozen_hybrid_with(frozen_student().map_err(HybridError::Student)?)
}

/// The production route of [`frozen_hybrid`] with another student in place of the shipped one
/// (to score a retrained student the way it would ship).
pub fn frozen_hybrid_with(student: &Student) -> Result<Hybrid<'_>, HybridError> {
    let router = glev_general_router::frozen_router().map_err(HybridError::Router)?;
    let embedding = glev_embed::frozen_embedding().map_err(HybridError::Embedding)?;
    Ok(Hybrid::with_embedding(student, router, embedding).with_none_card(NONE_CARD_MARGIN))
}

/// The previous production route (`glev-hybrid` v2): the shipped student's ranking alone with
/// the frozen router's confidence. Kept for comparison.
pub fn frozen_hybrid_v2() -> Result<Hybrid<'static>, HybridError> {
    let student = frozen_student().map_err(HybridError::Student)?;
    let router = glev_general_router::frozen_router().map_err(HybridError::Router)?;
    Ok(Hybrid::new(student, router))
}
