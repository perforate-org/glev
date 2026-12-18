//! DecisionRAG's `judge-flat`, without I/O.
//!
//! A search ranks passages by words and meaning, which is fast but reads no passage. The judge
//! reads them: a decision model (Clef-Flash class) reads a question's best [`CANDIDATES`]
//! passages together, judges for each how likely it answers the question (`noul`), and then
//! chooses among the best [`FINAL`] which one answers it best (`choice`). On MIRACL-ja (200
//! questions) this took nDCG@10 from 0.519 for the fused top 50 to 0.725
//! (`experiments/decision_rag`, E1); the prompts here are that experiment's, word for word.
//!
//! The crate asks nothing itself. [`Flat`] gives the requests to send ([`Flat::reads`]), takes
//! their answers ([`Flat::read`]), and gives the final choice to send ([`Choosing::choice`]);
//! [`Choosing::chose`] gives the order. A host sends the requests as it can (llama.cpp's
//! `/v1/systemone` over HTTP with [`systemone`], or an outcall), so the same judging serves every
//! host. What a model answers is untrusted: every answer is checked against its questions
//! ([`glev_decide::Response::checked`]).

pub mod systemone;

use glev_decide::{
    Answer, ChoiceOption, DecideError, OptionKey, Options, Question, QuestionId, Questions,
    Request, Response, SpecError,
};

/// How many of a ranking's best passages the judge reads.
pub const CANDIDATES: usize = 50;

/// How many passages one request judges: the model reads them in one context, which a request of
/// 25 passages of [`READ_CHARS`] keeps within 16k tokens.
pub const PER_REQUEST: usize = 25;

/// How many of the judged passages the final choice orders.
pub const FINAL: usize = 20;

/// How many characters of a passage the judge reads.
pub const READ_CHARS: usize = 160;

/// What the final choice asks.
const BEST: &str = "Which passage best answers the user's question?";

/// The id of the final choice's question.
const BEST_ID: &str = "best";

/// What the judge is asked of passage `n`, numbered from 1 within its request.
fn asked_of(n: usize) -> String {
    format!("Does passage [{n}] contain information that answers the user's question?")
}

/// The id of the question about passage `n`, numbered from 1 within its request: `c1`, `c2`, ….
fn id_of(n: usize) -> Result<QuestionId, SpecError> {
    QuestionId::new(format!("c{n}"))
}

/// A passage as the judge reads it: its text, cut to [`READ_CHARS`], after the title of its
/// document, if it has one, in parentheses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Passage<'a> {
    title: Option<&'a str>,
    text: &'a str,
}

impl<'a> Passage<'a> {
    /// The passage `text`, of a document titled `title` if it is.
    #[must_use]
    pub const fn new(title: Option<&'a str>, text: &'a str) -> Self {
        Self { title, text }
    }

    /// What the judge reads of it.
    fn read(self) -> String {
        let cut: String = self.text.chars().take(READ_CHARS).collect();
        match self.title {
            Some(title) => format!("({title}) {cut}"),
            None => cut,
        }
    }
}

/// What the judge reads: the question, then `passages` numbered from 1.
fn state<'a>(question: &str, passages: impl Iterator<Item = &'a Passage<'a>>) -> String {
    let lines: Vec<String> = passages
        .enumerate()
        .map(|(place, passage)| format!("[{}] {}", place + 1, passage.read()))
        .collect();
    format!(
        "User question: {question}\n\nPassages:\n{}",
        lines.join("\n")
    )
}

/// A passage as the judge ranked it: which of those it was given, and its score, higher better,
/// as a fixed-point number whose 1 is 2^24.
///
/// A passage the final choice ordered scores 1 plus how likely it is the best; another the judge
/// read scores how likely it answers; one it did not read scores 0. So scores order passages as
/// the judge did, and the passages of several searches judged apart merge by how likely each
/// answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Judged {
    /// Which of the passages it is, from 0.
    pub place: usize,
    /// Its score.
    pub score: u32,
}

/// How much of a [`blended`] score the search's order gives, in quarters: the rest is the judge's.
pub const SEARCH_QUARTERS: u64 = 1;

/// `judged`, the order the judge put `given` passages in, blended with the order the search
/// gave them in, best first.
///
/// The judge alone orders a question's passages about as well whatever search found them, so it
/// lifts a weak search and pulls a strong one down: on MIRACL-ja's 200 questions of E1, BGE-M3
/// dense fell from 0.762 to 0.729 nDCG@10 once judged. A passage here scores a quarter of how
/// high the search ranked it (1 for the first, falling evenly to 0) and three quarters of half
/// its judged score (which runs to 2), so where the judge is unsure the search decides. That
/// gave 0.796 for BGE-M3 and 0.765 for Oleaph's own search (0.623 alone, 0.727 judged); picking
/// the share on one half of the questions and testing on the other kept it near a quarter for
/// both.
///
/// Scores are [`Judged`] scores, 1 being 2^24; passages scored alike keep the search's order.
#[must_use]
pub fn blended(judged: &[Judged], given: usize) -> Vec<Judged> {
    let unit = u64::from(UNIT as u32);
    let Some(given_count) = u64::try_from(given).ok().filter(|&count| count > 0) else {
        return Vec::new();
    };
    let mut scored: Vec<Judged> = judged
        .iter()
        .filter(|judged| judged.place < given)
        .map(|judged| {
            let place = u64::try_from(judged.place).unwrap_or(given_count);
            let below = given_count.saturating_sub(place);
            let searched = unit.saturating_mul(below) / given_count;
            let read = u64::from(judged.score) / 2;
            let score = (SEARCH_QUARTERS.saturating_mul(searched)
                + (4 - SEARCH_QUARTERS).saturating_mul(read))
                / 4;
            Judged {
                place: judged.place,
                score: u32::try_from(score).unwrap_or(u32::MAX),
            }
        })
        .collect();
    scored.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then(left.place.cmp(&right.place))
    });
    scored
}

/// Judging a question's passages, before the judge has read them.
#[derive(Debug, Clone, Copy)]
pub struct Flat<'q, 'p> {
    question: &'q str,
    passages: &'p [Passage<'p>],
}

impl<'q, 'p> Flat<'q, 'p> {
    /// Judging `passages` for `question`. `passages` are as a search ranked them, best first: the
    /// judge orders the first [`CANDIDATES`] by how likely each answers, the best [`FINAL`] of
    /// those by the final choice, and the rest as they came.
    #[must_use]
    pub const fn new(question: &'q str, passages: &'p [Passage<'p>]) -> Self {
        Self { question, passages }
    }

    /// The candidates the judge reads.
    fn candidates(&self) -> &'p [Passage<'p>] {
        self.passages
            .get(..self.passages.len().min(CANDIDATES))
            .unwrap_or_default()
    }

    /// The requests that read the candidates, [`PER_REQUEST`] each, in order: one `noul` question
    /// per passage. None when there are no passages.
    ///
    /// # Errors
    ///
    /// Never for these questions; [`SpecError`] is the contract's.
    pub fn reads(&self) -> Result<Vec<Request<String>>, SpecError> {
        self.candidates()
            .chunks(PER_REQUEST)
            .map(|group| {
                let questions = (1..=group.len())
                    .map(|n| Ok((id_of(n)?, Question::noul(asked_of(n)))))
                    .collect::<Result<Vec<_>, SpecError>>()?;
                Ok(Request::new(
                    state(self.question, group.iter()),
                    Questions::new(questions)?,
                ))
            })
            .collect()
    }

    /// Takes `answers`, one to each of [`Flat::reads`] in order: the final choice to make.
    ///
    /// # Errors
    ///
    /// When an answer is missing or not a probability for its passage.
    pub fn read(self, answers: &[Response]) -> Result<Choosing, DecideError> {
        let candidates = self.candidates();
        let groups = candidates.chunks(PER_REQUEST).count();
        if answers.len() != groups {
            return Err(DecideError::InvalidAnswer(format!(
                "{} answers to {groups} requests",
                answers.len()
            )));
        }
        let mut scored = Vec::with_capacity(candidates.len());
        for ((start, group), answer) in (0..)
            .step_by(PER_REQUEST)
            .zip(candidates.chunks(PER_REQUEST))
            .zip(answers)
        {
            for n in 1..=group.len() {
                let id = id_of(n).map_err(|error| DecideError::InvalidAnswer(error.to_string()))?;
                let Some(Answer::Noul(probability)) = answer.get(&id).map(|judged| judged.answer())
                else {
                    return Err(DecideError::InvalidAnswer(format!(
                        "no probability for {id}"
                    )));
                };
                scored.push((start + n - 1, probability.get()));
            }
        }
        let mut head = ranked(scored, 0.0);
        let rest = head.split_off(head.len().min(FINAL));
        let unread = candidates.len()..self.passages.len();
        if head.len() <= 1 {
            head.extend(rest);
            head.extend(unread.map(|place| Judged { place, score: 0 }));
            return Ok(Choosing {
                choice: None,
                head,
                rest: Vec::new(),
            });
        }
        let best = head
            .iter()
            .filter_map(|judged| self.passages.get(judged.place));
        let options = (1..=head.len())
            .map(|key| Ok(ChoiceOption::new(OptionKey::new(key.to_string())?, "")))
            .collect::<Result<Vec<_>, SpecError>>()
            .and_then(Options::new)
            .and_then(|options| {
                Questions::new(vec![(
                    QuestionId::new(BEST_ID)?,
                    Question::choice(BEST, options),
                )])
            })
            .map_err(|error| DecideError::InvalidAnswer(error.to_string()))?;
        let mut rest = rest;
        rest.extend(unread.map(|place| Judged { place, score: 0 }));
        Ok(Choosing {
            choice: Some(Request::new(state(self.question, best), options)),
            head,
            rest,
        })
    }
}

/// Judging a question's passages, once the judge has read them: the final choice among the best.
#[derive(Debug, Clone)]
pub struct Choosing {
    choice: Option<Request<String>>,
    head: Vec<Judged>,
    rest: Vec<Judged>,
}

impl Choosing {
    /// The final choice to ask, if there is one: none when one passage or none is left to order.
    #[must_use]
    pub const fn choice(&self) -> Option<&Request<String>> {
        self.choice.as_ref()
    }

    /// The order of the passages, best first, given `answer` to [`Choosing::choice`] (`None` when
    /// there was none to ask).
    ///
    /// # Errors
    ///
    /// When the choice was asked but its answer is missing, or is not a distribution over its
    /// options.
    pub fn chose(self, answer: Option<&Response>) -> Result<Vec<Judged>, DecideError> {
        let Self {
            choice,
            head,
            mut rest,
        } = self;
        if choice.is_none() {
            return Ok(head);
        }
        let answer = answer
            .ok_or_else(|| DecideError::InvalidAnswer("the choice has no answer".to_owned()))?;
        let id = QuestionId::new(BEST_ID)
            .map_err(|error| DecideError::InvalidAnswer(error.to_string()))?;
        let Some(Answer::Choice(distribution)) = answer.get(&id).map(|judged| judged.answer())
        else {
            return Err(DecideError::InvalidAnswer(
                "no distribution for the choice".to_owned(),
            ));
        };
        let mut scored = Vec::with_capacity(head.len());
        for (judged, key) in head.iter().zip(1_usize..) {
            let key = option_of(key)?;
            let probability = distribution.get(&key).ok_or_else(|| {
                DecideError::InvalidAnswer(format!("no probability for option {key}"))
            })?;
            scored.push((judged.place, probability.get()));
        }
        let mut order = ranked(scored, 1.0);
        order.append(&mut rest);
        Ok(order)
    }
}

/// The key of the final choice's option `n`, numbered from 1 as the passages it reads are.
fn option_of(n: usize) -> Result<OptionKey, DecideError> {
    OptionKey::new(n.to_string()).map_err(|error| DecideError::InvalidAnswer(error.to_string()))
}

/// `scored` passages, best first, each scoring `above` plus its probability; those scored alike
/// in the order they came.
fn ranked(mut scored: Vec<(usize, f64)>, above: f64) -> Vec<Judged> {
    scored.sort_by(|left, right| right.1.total_cmp(&left.1));
    scored
        .into_iter()
        .map(|(place, probability)| Judged {
            place,
            score: fixed(above, probability),
        })
        .collect()
}

/// What a score of 1 is worth in a [`Judged`] score.
const UNIT: f64 = 16_777_216.0;

/// `above` plus `probability`, as a [`Judged`] score: a probability is in [0, 1] and `above` is 0
/// or 1, so it fits a u32.
fn fixed(above: f64, probability: f64) -> u32 {
    ((above + probability.clamp(0.0, 1.0)) * UNIT) as u32
}
