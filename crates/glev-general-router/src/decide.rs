//! The general router as a [`Decider`]: one `choice` question over the graph's operation cards.
//!
//! [`route_request`] builds the only request shape this decider answers, so the options always
//! come from the routing context. The answer is the same distribution [`Router::probabilities`]
//! returns; the versioned out-of-scope rule ([`rule_abstain`]) marks the judgement as abstaining.
//! The per-graph abstain threshold and slot extraction stay with the caller.

use glev_decide::{
    AbstainReason, Answer, ChoiceOption, DecideError, Decider, Distribution, Judgement,
    ModelVersion, OptionKey, Options, Probability, Question, QuestionId, Questions, Request,
    Response, SpecError,
};

use crate::context::{ContextError, RoutingContext};
use crate::model::Router;
use crate::oos::rule_abstain;

/// The id of the routing question in a request built by [`route_request`].
pub const ROUTE_QUESTION_ID: &str = "operation";

const ROUTE_INSTRUCTIONS: &str =
    "Which of the graph's operations answers the question? Abstain when none does.";

/// The routing state: a user's question and the validated context of the graph it targets.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutingState {
    question: String,
    context: RoutingContext,
}

impl RoutingState {
    /// Validates the context fail-closed before it can reach the model.
    pub fn new(question: impl Into<String>, context: RoutingContext) -> Result<Self, ContextError> {
        context.validate()?;
        Ok(Self {
            question: question.into(),
            context,
        })
    }

    pub fn question(&self) -> &str {
        &self.question
    }

    pub fn context(&self) -> &RoutingContext {
        &self.context
    }
}

/// Why a routing request could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RouteRequestError {
    Context(ContextError),
    Spec(SpecError),
}

impl std::fmt::Display for RouteRequestError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Context(error) => error.fmt(formatter),
            Self::Spec(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for RouteRequestError {}

impl From<ContextError> for RouteRequestError {
    fn from(error: ContextError) -> Self {
        Self::Context(error)
    }
}

impl From<SpecError> for RouteRequestError {
    fn from(error: SpecError) -> Self {
        Self::Spec(error)
    }
}

/// The routing question for a context: a `choice` whose options are the operation cards, in
/// catalog order, described by the card text the reranker reads.
fn route_question(context: &RoutingContext) -> Result<Question, SpecError> {
    let options = context
        .operations
        .iter()
        .map(|card| {
            OptionKey::new(card.id.clone())
                .map(|key| ChoiceOption::new(key, RoutingContext::operation_text(card)))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Question::choice(ROUTE_INSTRUCTIONS, Options::new(options)?))
}

/// Builds the routing request for a question against a graph's context.
pub fn route_request(
    question: impl Into<String>,
    context: RoutingContext,
) -> Result<Request<RoutingState>, RouteRequestError> {
    let state = RoutingState::new(question, context)?;
    let questions = Questions::new(vec![(
        QuestionId::new(ROUTE_QUESTION_ID)?,
        route_question(state.context())?,
    )])?;
    Ok(Request::new(state, questions))
}

/// Answers a routing request with `probabilities`, the distribution a routing model gives over a
/// context's operation cards. Every routing decider shares this: only the routing choice is
/// supported, and the versioned out-of-scope rule marks the judgement as abstaining.
pub fn answer_routing<F>(
    model: ModelVersion,
    request: &Request<RoutingState>,
    probabilities: F,
) -> Result<Response, DecideError>
where
    F: Fn(&str, &RoutingContext) -> Vec<(String, f64)>,
{
    answer_routing_with(model, request, |question, context| {
        (probabilities(question, context), false)
    })
}

/// [`answer_routing`] for a model with its own out-of-scope signal: `route` returns the
/// distribution and whether the model abstains. The rule takes precedence
/// ([`AbstainReason::OutOfScopeRule`]); otherwise a model abstention is
/// [`AbstainReason::OutOfScopeModel`].
pub fn answer_routing_with<F>(
    model: ModelVersion,
    request: &Request<RoutingState>,
    route: F,
) -> Result<Response, DecideError>
where
    F: Fn(&str, &RoutingContext) -> (Vec<(String, f64)>, bool),
{
    let state = request.state();
    let expected = route_question(state.context())
        .map_err(|error| DecideError::InvalidState(error.to_string()))?;
    let mut judgements = Vec::with_capacity(request.questions().len());
    for (id, question) in request.questions().iter() {
        // Only the routing choice over this context's cards is a question the routing models
        // were trained for; anything else fails closed.
        if question.kind() != expected.kind() {
            return Err(DecideError::Unsupported {
                question: id.clone(),
                reason: "a routing model answers only the routing choice over the context's \
                         operation cards"
                    .to_owned(),
            });
        }
        let (distribution, model_abstains) = route(state.question(), state.context());
        let entries = distribution
            .into_iter()
            .map(|(id, probability)| {
                let key = OptionKey::new(id)
                    .map_err(|error| DecideError::InvalidAnswer(error.to_string()))?;
                Ok((key, Probability::new(probability)?))
            })
            .collect::<Result<Vec<_>, DecideError>>()?;
        let answer = Answer::Choice(Distribution::new(entries)?);
        let judgement = if rule_abstain(state.question()) {
            Judgement::abstaining(answer, AbstainReason::OutOfScopeRule)
        } else if model_abstains {
            Judgement::abstaining(answer, AbstainReason::OutOfScopeModel)
        } else {
            Judgement::new(answer)
        };
        judgements.push((id.clone(), judgement));
    }
    Response::checked(model, judgements, request.questions())
}

impl Decider for Router {
    type State = RoutingState;

    fn model(&self) -> ModelVersion {
        let artifact = self.artifact();
        ModelVersion::new(artifact.model.clone(), artifact.model_version)
    }

    fn decide(&self, request: &Request<RoutingState>) -> Result<Response, DecideError> {
        answer_routing(Decider::model(self), request, |question, context| {
            self.probabilities(question, context)
        })
    }
}
