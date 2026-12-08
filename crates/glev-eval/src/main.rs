//! Prints the routing evaluation of a Glev routing model, or compares two.
//!
//! ```text
//! glev-eval [MODEL] [--calibrate | --threshold <p>] [--json]
//! glev-eval --compare <BASELINE> <CANDIDATE> [--calibrate | --threshold <p>] [--json]
//! ```
//!
//! A model is `router` (the frozen general router, the default), `hybrid` (the production route,
//! `glev-hybrid` v6: the shipped student's distribution plus the static embedding's weighted
//! cosine and the "none of these" card, with the frozen router's confidence), `hybrid-v2` (the shipped student's ranking alone
//! with the frozen router's confidence), `student:<path>` (a `glev-student` artifact),
//! `hybrid:<path>` (that artifact's ranking with the frozen router's confidence, no embedding) or
//! `hybrid-full:<path>` (the production route with that artifact in place of the shipped student).
//! The legacy spellings `--hybrid` and `--student <path>` still work.
//!
//! The cases are the frozen router's fixture plus the blind suite (`suites/blind-v1.jsonl`).
//! Thresholds are the frozen router's calibrated ones (`expected.json`; the blind suite gets the
//! uncalibrated default); `--calibrate` tunes them for each model on the dev splits instead, and
//! `--threshold <p>` uses one value everywhere. The output is a Markdown table, or JSON with
//! `--json` (the format of `baselines/`). `--compare` prints paired differences (bootstrap
//! interval and exact McNemar p) per slice, including `pooled/test`. `--rows` prints one JSON
//! line per scored question instead (the model's ranked distribution and rule abstention, for
//! threshold-free offline analysis).

use glev_decide::Decider;
use glev_eval::{
    Case, Row, Scored, Thresholds, compare, default_cases, frozen_thresholds, rows, score,
};
use glev_general_router::{RoutingState, frozen_router};
use glev_student::{Hybrid, Student, frozen_hybrid, frozen_hybrid_v2, frozen_hybrid_with};

/// Which model to score.
enum Model {
    Router,
    Hybrid,
    HybridV2,
    Student(String),
    /// A student artifact's ranking with the frozen router's confidence (a hybrid candidate).
    HybridWith(String),
    /// The production route with a student artifact in place of the shipped one.
    HybridFull(String),
}

fn read_student(path: &str) -> Result<Student, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    Student::from_bytes(&bytes).map_err(|error| error.to_string())
}

impl Model {
    fn parse(text: &str) -> Result<Self, String> {
        match text {
            "router" => Ok(Self::Router),
            "hybrid" => Ok(Self::Hybrid),
            "hybrid-v2" => Ok(Self::HybridV2),
            other => {
                if let Some(path) = other.strip_prefix("student:") {
                    Ok(Self::Student(path.to_owned()))
                } else if let Some(path) = other.strip_prefix("hybrid:") {
                    Ok(Self::HybridWith(path.to_owned()))
                } else if let Some(path) = other.strip_prefix("hybrid-full:") {
                    Ok(Self::HybridFull(path.to_owned()))
                } else {
                    Err(format!(
                        "unknown model {other} (router, hybrid, hybrid-v2, student:<path>, hybrid:<path> or hybrid-full:<path>)"
                    ))
                }
            }
        }
    }

    fn score(&self, cases: &[Case], thresholds: &Thresholding) -> Result<Scored, String> {
        match self {
            Self::Router => scored(
                frozen_router().map_err(|error| error.to_string())?,
                cases,
                thresholds,
            ),
            Self::Hybrid => scored(
                &frozen_hybrid().map_err(|error| error.to_string())?,
                cases,
                thresholds,
            ),
            Self::HybridV2 => scored(
                &frozen_hybrid_v2().map_err(|error| error.to_string())?,
                cases,
                thresholds,
            ),
            Self::Student(path) => scored(&read_student(path)?, cases, thresholds),
            Self::HybridWith(path) => {
                let student = read_student(path)?;
                let router = frozen_router().map_err(|error| error.to_string())?;
                scored(&Hybrid::new(&student, router), cases, thresholds)
            }
            Self::HybridFull(path) => {
                let student = read_student(path)?;
                let hybrid = frozen_hybrid_with(&student).map_err(|error| error.to_string())?;
                scored(&hybrid, cases, thresholds)
            }
        }
    }
}

impl Model {
    fn rows(&self, cases: &[Case]) -> Result<Vec<Row>, String> {
        match self {
            Self::Router => rows(frozen_router().map_err(|error| error.to_string())?, cases),
            Self::Hybrid => rows(&frozen_hybrid().map_err(|error| error.to_string())?, cases),
            Self::HybridV2 => rows(
                &frozen_hybrid_v2().map_err(|error| error.to_string())?,
                cases,
            ),
            Self::Student(path) => rows(&read_student(path)?, cases),
            Self::HybridWith(path) => {
                let student = read_student(path)?;
                let router = frozen_router().map_err(|error| error.to_string())?;
                rows(&Hybrid::new(&student, router), cases)
            }
            Self::HybridFull(path) => {
                let student = read_student(path)?;
                let hybrid = frozen_hybrid_with(&student).map_err(|error| error.to_string())?;
                rows(&hybrid, cases)
            }
        }
    }
}

/// Where the abstain thresholds come from.
enum Thresholding {
    Fixed(Thresholds),
    Calibrated,
}

fn scored<D>(decider: &D, cases: &[Case], thresholding: &Thresholding) -> Result<Scored, String>
where
    D: Decider<State = RoutingState>,
{
    let calibrated;
    let thresholds = match thresholding {
        Thresholding::Fixed(thresholds) => thresholds,
        Thresholding::Calibrated => {
            calibrated = Thresholds::calibrate(decider, cases)?;
            eprintln!(
                "{}: calibrated thresholds {:?}",
                decider.model().name(),
                calibrated.by_suite()
            );
            &calibrated
        }
    };
    score(decider, cases, thresholds)
}

/// The value after `flag`, if the flag is present.
fn value_of<'a>(arguments: &'a [String], flag: &str) -> Result<Option<&'a String>, String> {
    arguments
        .iter()
        .position(|argument| argument == flag)
        .map(|index| {
            arguments
                .get(index + 1)
                .ok_or_else(|| format!("{flag} needs a value"))
        })
        .transpose()
}

fn main() -> Result<(), String> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    let cases = default_cases()?;
    let thresholding = if arguments.iter().any(|argument| argument == "--calibrate") {
        Thresholding::Calibrated
    } else if let Some(value) = value_of(&arguments, "--threshold")? {
        Thresholding::Fixed(Thresholds::uniform(
            value.parse::<f64>().map_err(|error| error.to_string())?,
        ))
    } else {
        Thresholding::Fixed(frozen_thresholds()?)
    };
    let json = arguments.iter().any(|argument| argument == "--json");

    if let Some(index) = arguments
        .iter()
        .position(|argument| argument == "--compare")
    {
        let model = |offset: usize| {
            arguments
                .get(index + offset)
                .ok_or("--compare needs a baseline and a candidate")
                .map_err(str::to_owned)
                .and_then(|text| Model::parse(text))
        };
        let baseline = model(1)?.score(&cases, &thresholding)?;
        let candidate = model(2)?.score(&cases, &thresholding)?;
        let comparison = compare(&baseline, &candidate)?;
        if json {
            let text =
                serde_json::to_string_pretty(&comparison).map_err(|error| error.to_string())?;
            println!("{text}");
        } else {
            print!("{}", comparison.to_markdown());
        }
        return Ok(());
    }

    let model = if let Some(path) = value_of(&arguments, "--student")? {
        Model::Student(path.clone())
    } else if arguments.iter().any(|argument| argument == "--hybrid") {
        Model::Hybrid
    } else {
        match arguments
            .first()
            .filter(|argument| !argument.starts_with("--"))
        {
            Some(text) => Model::parse(text)?,
            None => Model::Router,
        }
    };
    if arguments.iter().any(|argument| argument == "--rows") {
        for row in model.rows(&cases)? {
            println!(
                "{}",
                serde_json::to_string(&row).map_err(|error| error.to_string())?
            );
        }
        return Ok(());
    }
    let report = model.score(&cases, &thresholding)?.report();
    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
        println!("{text}");
    } else {
        print!("{}", report.to_markdown());
    }
    Ok(())
}
