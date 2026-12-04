//! Typed questions and the request that carries them.

use std::collections::HashSet;
use std::fmt;

/// Most options one `choice` question may carry (the Jev multiple-choice cap). A larger candidate
/// set is split into requests and the pooled top candidates are asked again together.
pub const MAX_CHOICE_OPTIONS: usize = 255;

/// Most levels one `score` question may carry.
pub const MAX_SCORE_LEVELS: usize = 32;

const MAX_ID_BYTES: usize = 64;
const MAX_KEY_BYTES: usize = 128;

/// Why a question or request was rejected before it reached a model.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SpecError {
    /// A question id is empty, too long or uses characters outside `[a-z0-9_-]`.
    QuestionId(String),
    /// An option key is empty or too long.
    OptionKey(String),
    /// Two options of one question share a key.
    DuplicateOption(OptionKey),
    /// Two questions of one request share an id.
    DuplicateQuestion(QuestionId),
    /// A `choice` question has no options or more than [`MAX_CHOICE_OPTIONS`].
    OptionCount(usize),
    /// A `score` question has fewer than two levels or more than [`MAX_SCORE_LEVELS`].
    LevelCount(usize),
    /// A request has no questions.
    NoQuestions,
}

impl fmt::Display for SpecError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QuestionId(id) => write!(formatter, "invalid question id {id:?}"),
            Self::OptionKey(key) => write!(formatter, "invalid option key {key:?}"),
            Self::DuplicateOption(key) => write!(formatter, "duplicate option {key}"),
            Self::DuplicateQuestion(id) => write!(formatter, "duplicate question {id}"),
            Self::OptionCount(count) => write!(
                formatter,
                "a choice needs 1..={MAX_CHOICE_OPTIONS} options, got {count}"
            ),
            Self::LevelCount(count) => write!(
                formatter,
                "a score needs 2..={MAX_SCORE_LEVELS} levels, got {count}"
            ),
            Self::NoQuestions => write!(formatter, "a request needs at least one question"),
        }
    }
}

impl std::error::Error for SpecError {}

/// Names one question within a request: `[a-z0-9_-]`, 1 to 64 bytes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QuestionId(String);

impl QuestionId {
    pub fn new(id: impl Into<String>) -> Result<Self, SpecError> {
        let id = id.into();
        let valid = !id.is_empty()
            && id.len() <= MAX_ID_BYTES
            && id.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-'
            });
        if valid {
            Ok(Self(id))
        } else {
            Err(SpecError::QuestionId(id))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for QuestionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Names one option of a `choice` question: any text of 1 to 128 bytes (an operation id, a
/// vertex id, a value).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OptionKey(String);

impl OptionKey {
    pub fn new(key: impl Into<String>) -> Result<Self, SpecError> {
        let key = key.into();
        if key.is_empty() || key.len() > MAX_KEY_BYTES {
            Err(SpecError::OptionKey(key))
        } else {
            Ok(Self(key))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for OptionKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// One candidate of a `choice` question and the text a model judges it by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChoiceOption {
    key: OptionKey,
    description: String,
}

impl ChoiceOption {
    pub fn new(key: OptionKey, description: impl Into<String>) -> Self {
        Self {
            key,
            description: description.into(),
        }
    }

    pub fn key(&self) -> &OptionKey {
        &self.key
    }

    pub fn description(&self) -> &str {
        &self.description
    }
}

/// The options of a `choice` question: 1 to [`MAX_CHOICE_OPTIONS`], keys unique, order kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options(Vec<ChoiceOption>);

impl Options {
    pub fn new(options: Vec<ChoiceOption>) -> Result<Self, SpecError> {
        if options.is_empty() || options.len() > MAX_CHOICE_OPTIONS {
            return Err(SpecError::OptionCount(options.len()));
        }
        let mut seen = HashSet::new();
        for option in &options {
            if !seen.insert(&option.key) {
                return Err(SpecError::DuplicateOption(option.key.clone()));
            }
        }
        Ok(Self(options))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &ChoiceOption> {
        self.0.iter()
    }

    pub fn keys(&self) -> impl ExactSizeIterator<Item = &OptionKey> {
        self.0.iter().map(ChoiceOption::key)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Never true: a `choice` has at least one option.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The ordered levels of a `score` question, lowest first: 2 to [`MAX_SCORE_LEVELS`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Levels(Vec<String>);

impl Levels {
    pub fn new(levels: Vec<String>) -> Result<Self, SpecError> {
        if levels.len() < 2 || levels.len() > MAX_SCORE_LEVELS {
            Err(SpecError::LevelCount(levels.len()))
        } else {
            Ok(Self(levels))
        }
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Never true: a `score` has at least two levels.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// What kind of answer a question asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuestionKind {
    /// The probability that the instruction holds for the state.
    Noul,
    /// A distribution over the options.
    Choice(Options),
    /// A distribution over the ordered levels.
    Score(Levels),
}

/// One typed question about the request's state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Question {
    instructions: String,
    kind: QuestionKind,
}

impl Question {
    pub fn noul(instructions: impl Into<String>) -> Self {
        Self {
            instructions: instructions.into(),
            kind: QuestionKind::Noul,
        }
    }

    pub fn choice(instructions: impl Into<String>, options: Options) -> Self {
        Self {
            instructions: instructions.into(),
            kind: QuestionKind::Choice(options),
        }
    }

    pub fn score(instructions: impl Into<String>, levels: Levels) -> Self {
        Self {
            instructions: instructions.into(),
            kind: QuestionKind::Score(levels),
        }
    }

    pub fn instructions(&self) -> &str {
        &self.instructions
    }

    pub fn kind(&self) -> &QuestionKind {
        &self.kind
    }
}

/// The questions of one request: at least one, ids unique, order kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Questions(Vec<(QuestionId, Question)>);

impl Questions {
    pub fn new(questions: Vec<(QuestionId, Question)>) -> Result<Self, SpecError> {
        if questions.is_empty() {
            return Err(SpecError::NoQuestions);
        }
        let mut seen = HashSet::new();
        for (id, _) in &questions {
            if !seen.insert(id) {
                return Err(SpecError::DuplicateQuestion(id.clone()));
            }
        }
        Ok(Self(questions))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&QuestionId, &Question)> {
        self.0.iter().map(|(id, question)| (id, question))
    }

    pub fn get(&self, id: &QuestionId) -> Option<&Question> {
        self.0
            .iter()
            .find(|(candidate, _)| candidate == id)
            .map(|(_, question)| question)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Never true: a request has at least one question.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A shared state and the questions asked about it. The state type is the decider's.
#[derive(Clone, Debug, PartialEq)]
pub struct Request<S> {
    state: S,
    questions: Questions,
}

impl<S> Request<S> {
    pub fn new(state: S, questions: Questions) -> Self {
        Self { state, questions }
    }

    pub fn state(&self) -> &S {
        &self.state
    }

    pub fn questions(&self) -> &Questions {
        &self.questions
    }
}
