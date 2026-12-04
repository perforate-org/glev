//! The typed decision contract every Glev model answers.
//!
//! A request is a shared state plus typed questions, after the decision-model shape (Jev, and
//! DecisionRAG's per-candidate judgements): `noul` asks for the probability that a statement is
//! true, `choice` for a distribution over keyed options and `score` for a distribution over ordered
//! levels. Models never generate text. A [`Decider`] answers every question of a request; its
//! [`Response`] is checked against the questions before anyone reads it, because model output is
//! untrusted.
//!
//! The state type belongs to the decider: the general router reads a graph routing context, a
//! text model reads a string. The questions and answers are the same for all of them.

mod answer;
mod decider;
mod question;

pub use answer::{
    AbstainReason, Answer, Distribution, Judgement, LevelDistribution, ModelVersion, Probability,
    Response, Threshold,
};
pub use decider::{DecideError, Decider};
pub use question::{
    ChoiceOption, Levels, MAX_CHOICE_OPTIONS, MAX_SCORE_LEVELS, OptionKey, Options, Question,
    QuestionId, QuestionKind, Questions, Request, SpecError,
};
