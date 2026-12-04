//! The decider trait every Glev model implements.

use std::fmt;

use crate::answer::{ModelVersion, Response};
use crate::question::{QuestionId, Request};

/// Why a decider could not answer a request.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecideError {
    /// The decider cannot answer this question (a kind or a shape it was not trained for).
    Unsupported {
        question: QuestionId,
        reason: String,
    },
    /// The state is not one the decider accepts.
    InvalidState(String),
    /// The model produced an answer that does not fit the question; nothing may act on it.
    InvalidAnswer(String),
}

impl fmt::Display for DecideError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { question, reason } => {
                write!(formatter, "question {question} is not supported: {reason}")
            }
            Self::InvalidState(reason) => write!(formatter, "invalid state: {reason}"),
            Self::InvalidAnswer(reason) => write!(formatter, "invalid answer: {reason}"),
        }
    }
}

impl std::error::Error for DecideError {}

/// A model that answers typed questions about a state.
///
/// Implementations return a [`Response`] built with [`Response::checked`], so a caller never
/// sees an answer that does not fit its questions. Deciders are deterministic for a given model
/// version and request.
pub trait Decider {
    /// The state this decider reads.
    type State;

    /// The model and artifact version that answers.
    fn model(&self) -> ModelVersion;

    /// Answers every question of the request, or fails without a partial answer.
    fn decide(&self, request: &Request<Self::State>) -> Result<Response, DecideError>;
}
