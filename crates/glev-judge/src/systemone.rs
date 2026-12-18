//! A request as llama.cpp's `POST /v1/systemone` takes it, and its answer.
//!
//! ```json
//! {"model": "..", "state": "..", "questions": {"c1": {"type": "noul", "instructions": ".."},
//!                                              "best": {"type": "choice", "instructions": "..",
//!                                                       "criteria": {"1": null, "2": null}}}}
//! {"answers": {"c1": {"noul": 0.83}, "best": {"probabilities": {"1": 0.7, "2": 0.3}}}}
//! ```
//!
//! The model reads a request's questions, and a choice's options, in the order written, and its
//! probabilities move with that order, so they are written in the order asked (`c1`, `c2`, …,
//! `c10`), never sorted as a JSON map would sort them (`c1`, `c10`, `c11`, …, `c2`).

use glev_decide::{
    Answer, DecideError, Distribution, Judgement, ModelVersion, OptionKey, Probability, QuestionId,
    QuestionKind, Request, Response,
};
use serde_json::Value;

/// The body of `request` to the model served as `model`.
///
/// # Errors
///
/// For a `score` question, which this endpoint does not take.
pub fn body(model: &str, request: &Request<String>) -> Result<String, DecideError> {
    let questions = request
        .questions()
        .iter()
        .map(|(id, question)| {
            let instructions = Value::from(question.instructions());
            let asked = match question.kind() {
                QuestionKind::Noul => format!(r#"{{"type":"noul","instructions":{instructions}}}"#),
                QuestionKind::Choice(options) => {
                    let criteria = ordered(options.iter().map(|option| {
                        let description = match option.description() {
                            "" => Value::Null,
                            description => Value::from(description),
                        };
                        (option.key().as_str(), description.to_string())
                    }));
                    format!(
                        r#"{{"type":"choice","instructions":{instructions},"criteria":{criteria}}}"#
                    )
                }
                _ => {
                    return Err(DecideError::Unsupported {
                        question: id.clone(),
                        reason: "the endpoint takes noul and choice questions".to_owned(),
                    });
                }
            };
            Ok((id.as_str(), asked))
        })
        .collect::<Result<Vec<_>, DecideError>>()?;
    Ok(format!(
        r#"{{"model":{},"state":{},"questions":{}}}"#,
        Value::from(model),
        Value::from(request.state().as_str()),
        ordered(questions)
    ))
}

/// The answer `answered` (the body of the endpoint's answer) to `request`, from `model`.
///
/// # Errors
///
/// When it is not JSON, or does not answer each question as asked.
pub fn answer(
    model: ModelVersion,
    request: &Request<String>,
    answered: &[u8],
) -> Result<Response, DecideError> {
    let malformed = |why: &str| DecideError::InvalidAnswer(why.to_owned());
    let answered: Value =
        serde_json::from_slice(answered).map_err(|_| malformed("the answer is not JSON"))?;
    let answers = answered
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| malformed("no answers"))?;
    let judgements = answers
        .iter()
        .map(|(id, answer)| {
            let id = QuestionId::new(id.as_str())
                .map_err(|error| DecideError::InvalidAnswer(error.to_string()))?;
            let answer = match (answer.get("noul"), answer.get("probabilities")) {
                (Some(noul), None) => Answer::Noul(probability(noul)?),
                (None, Some(Value::Object(options))) => Answer::Choice(distribution(options)?),
                _ => return Err(malformed("an answer is neither a noul nor a choice")),
            };
            Ok((id, Judgement::new(answer)))
        })
        .collect::<Result<Vec<_>, DecideError>>()?;
    Response::checked(model, judgements, request.questions())
}

/// `value` as a probability.
fn probability(value: &Value) -> Result<Probability, DecideError> {
    let value = value
        .as_f64()
        .ok_or_else(|| DecideError::InvalidAnswer("a probability is not a number".to_owned()))?;
    Probability::new(value)
}

/// `options` as a distribution, scaled to sum to 1: the server writes each probability rounded,
/// so they stray from 1 by a little, and scaling keeps their order. None may be negative, and
/// they may not all be 0.
fn distribution(options: &serde_json::Map<String, Value>) -> Result<Distribution, DecideError> {
    let entries = options
        .iter()
        .map(|(key, value)| {
            let key = OptionKey::new(key.as_str())
                .map_err(|error| DecideError::InvalidAnswer(error.to_string()))?;
            Ok((key, probability(value)?.get()))
        })
        .collect::<Result<Vec<_>, DecideError>>()?;
    let total: f64 = entries.iter().map(|(_, probability)| probability).sum();
    if total <= 0.0 {
        return Err(DecideError::InvalidAnswer(
            "a choice's probabilities are all 0".to_owned(),
        ));
    }
    Distribution::new(
        entries
            .into_iter()
            .map(|(key, probability)| Ok((key, Probability::new(probability / total)?)))
            .collect::<Result<Vec<_>, DecideError>>()?,
    )
}

/// A JSON object of `members`, each a name and its value as JSON, in their order.
fn ordered<'a>(members: impl IntoIterator<Item = (&'a str, String)>) -> String {
    let members: Vec<String> = members
        .into_iter()
        .map(|(name, value)| format!("{}:{value}", Value::from(name)))
        .collect();
    format!("{{{}}}", members.join(","))
}
