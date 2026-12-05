//! Typed answers and the checked response.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::decider::DecideError;
use crate::question::{OptionKey, QuestionId, QuestionKind, Questions};

/// How far a distribution's total may stray from one (floating-point softmax error).
const TOTAL_TOLERANCE: f64 = 1e-6;

/// A finite probability in `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Probability(f64);

impl Probability {
    pub fn new(value: f64) -> Result<Self, DecideError> {
        if value.is_finite() && (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(DecideError::InvalidAnswer(format!(
                "probability {value} is outside [0, 1]"
            )))
        }
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

fn check_total<'a>(
    probabilities: impl Iterator<Item = &'a Probability>,
) -> Result<(), DecideError> {
    let total: f64 = probabilities.map(|probability| probability.0).sum();
    if (total - 1.0).abs() <= TOTAL_TOLERANCE {
        Ok(())
    } else {
        Err(DecideError::InvalidAnswer(format!(
            "probabilities sum to {total}, not 1"
        )))
    }
}

/// The caller's confidence floor for acting on a top option. A top probability equal to the
/// threshold does not clear it, so a calibrated floor cannot leak through at an exact tie.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Threshold(f64);

impl Threshold {
    pub fn new(value: f64) -> Result<Self, DecideError> {
        Probability::new(value).map(|probability| Self(probability.0))
    }

    pub fn get(self) -> f64 {
        self.0
    }
}

/// A distribution over the keyed options of a `choice` question; the total is one.
#[derive(Clone, Debug, PartialEq)]
pub struct Distribution {
    first: (OptionKey, Probability),
    rest: Vec<(OptionKey, Probability)>,
}

impl Distribution {
    pub fn new(entries: Vec<(OptionKey, Probability)>) -> Result<Self, DecideError> {
        let mut seen = HashSet::new();
        for (key, _) in &entries {
            if !seen.insert(key) {
                return Err(DecideError::InvalidAnswer(format!(
                    "option {key} appears twice"
                )));
            }
        }
        check_total(entries.iter().map(|(_, probability)| probability))?;
        let mut entries = entries.into_iter();
        let first = entries
            .next()
            .ok_or_else(|| DecideError::InvalidAnswer("empty distribution".to_owned()))?;
        Ok(Self {
            first,
            rest: entries.collect(),
        })
    }

    /// The options in the order the model listed them.
    pub fn iter(&self) -> impl Iterator<Item = (&OptionKey, Probability)> {
        std::iter::once(&self.first)
            .chain(&self.rest)
            .map(|(key, probability)| (key, *probability))
    }

    pub fn len(&self) -> usize {
        self.rest.len() + 1
    }

    /// Never true: a distribution has at least one option.
    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn get(&self, key: &OptionKey) -> Option<Probability> {
        self.iter()
            .find(|(candidate, _)| *candidate == key)
            .map(|(_, probability)| probability)
    }

    /// The options from most to least likely; equal probabilities order by key, so the ranking
    /// does not depend on the order the model listed them in.
    pub fn ranked(&self) -> Vec<(&OptionKey, Probability)> {
        let mut ranked = self.iter().collect::<Vec<_>>();
        ranked.sort_by(|left, right| rank(*left, *right));
        ranked
    }

    /// The most likely option (see [`Distribution::ranked`] for ties).
    pub fn top(&self) -> (&OptionKey, Probability) {
        let first = (&self.first.0, self.first.1);
        self.iter().fold(first, |best, candidate| {
            if rank(candidate, best) == Ordering::Less {
                candidate
            } else {
                best
            }
        })
    }

    /// The top option when its probability clears `threshold`, otherwise `None` (abstain).
    pub fn confident_top(&self, threshold: Threshold) -> Option<&OptionKey> {
        let (key, probability) = self.top();
        (probability.0 > threshold.0).then_some(key)
    }
}

/// Orders a more likely option first, and equal probabilities by key.
fn rank(left: (&OptionKey, Probability), right: (&OptionKey, Probability)) -> Ordering {
    right
        .1
        .partial_cmp(&left.1)
        .unwrap_or(Ordering::Equal)
        .then_with(|| left.0.cmp(right.0))
}

/// A distribution over the levels of a `score` question, lowest level first; the total is one.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelDistribution(Vec<Probability>);

impl LevelDistribution {
    pub fn new(probabilities: Vec<Probability>) -> Result<Self, DecideError> {
        check_total(probabilities.iter())?;
        Ok(Self(probabilities))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = Probability> + '_ {
        self.0.iter().copied()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Never true for a checked answer: a `score` has at least two levels.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The answer to one question, of the kind the question asked for.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Answer {
    Noul(Probability),
    Choice(Distribution),
    Score(LevelDistribution),
}

/// Why a model declines to act on its own answer, independent of the caller's threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AbstainReason {
    /// A versioned hand-written rule found the request out of scope (for routing: a write,
    /// admin or arithmetic question).
    OutOfScopeRule,
    /// The model itself found the request out of scope (for routing: the question is nearer the
    /// "none of these" card than any operation card).
    OutOfScopeModel,
}

/// One question's answer and whether the model abstains from it. The answer is kept even on
/// abstention so callers can log and calibrate on it.
#[derive(Clone, Debug, PartialEq)]
pub struct Judgement {
    answer: Answer,
    abstain: Option<AbstainReason>,
}

impl Judgement {
    pub fn new(answer: Answer) -> Self {
        Self {
            answer,
            abstain: None,
        }
    }

    pub fn abstaining(answer: Answer, reason: AbstainReason) -> Self {
        Self {
            answer,
            abstain: Some(reason),
        }
    }

    pub fn answer(&self) -> &Answer {
        &self.answer
    }

    pub fn abstain(&self) -> Option<AbstainReason> {
        self.abstain
    }
}

/// Which model answered: a name and the version of its frozen artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelVersion {
    name: String,
    version: u32,
}

impl ModelVersion {
    pub fn new(name: impl Into<String>, version: u32) -> Self {
        Self {
            name: name.into(),
            version,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn version(&self) -> u32 {
        self.version
    }
}

/// A response checked against its questions: exactly one judgement per question, of the kind
/// asked, over exactly the options or levels asked, in question order.
#[derive(Clone, Debug, PartialEq)]
pub struct Response {
    model: ModelVersion,
    judgements: Vec<(QuestionId, Judgement)>,
}

impl Response {
    /// Fails closed on a missing, extra, duplicated or mistyped judgement, and on a choice whose
    /// keys are not exactly the question's options.
    pub fn checked(
        model: ModelVersion,
        judgements: Vec<(QuestionId, Judgement)>,
        questions: &Questions,
    ) -> Result<Self, DecideError> {
        let mut by_id = HashMap::new();
        for (id, judgement) in judgements {
            if questions.get(&id).is_none() {
                return Err(DecideError::InvalidAnswer(format!(
                    "answer to unknown question {id}"
                )));
            }
            if by_id.insert(id.clone(), judgement).is_some() {
                return Err(DecideError::InvalidAnswer(format!(
                    "question {id} answered twice"
                )));
            }
        }
        let mut ordered = Vec::with_capacity(questions.len());
        for (id, question) in questions.iter() {
            let judgement = by_id.remove(id).ok_or_else(|| {
                DecideError::InvalidAnswer(format!("question {id} has no answer"))
            })?;
            check_kind(id, question.kind(), judgement.answer())?;
            ordered.push((id.clone(), judgement));
        }
        Ok(Self {
            model,
            judgements: ordered,
        })
    }

    pub fn model(&self) -> &ModelVersion {
        &self.model
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&QuestionId, &Judgement)> {
        self.judgements
            .iter()
            .map(|(id, judgement)| (id, judgement))
    }

    pub fn get(&self, id: &QuestionId) -> Option<&Judgement> {
        self.judgements
            .iter()
            .find(|(candidate, _)| candidate == id)
            .map(|(_, judgement)| judgement)
    }
}

fn check_kind(id: &QuestionId, kind: &QuestionKind, answer: &Answer) -> Result<(), DecideError> {
    let matches = match (kind, answer) {
        (QuestionKind::Noul, Answer::Noul(_)) => true,
        (QuestionKind::Choice(options), Answer::Choice(distribution)) => {
            let asked = options.keys().collect::<HashSet<_>>();
            let answered = distribution
                .iter()
                .map(|(key, _)| key)
                .collect::<HashSet<_>>();
            asked == answered
        }
        (QuestionKind::Score(levels), Answer::Score(distribution)) => {
            levels.len() == distribution.len()
        }
        _ => false,
    };
    if matches {
        Ok(())
    } else {
        Err(DecideError::InvalidAnswer(format!(
            "answer to {id} does not match the question asked"
        )))
    }
}
