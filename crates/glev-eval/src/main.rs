//! Prints the routing evaluation of the frozen general router.
//!
//! `glev-eval` prints a Markdown table; `glev-eval --json` prints the report as JSON (the format
//! of `baselines/`). `--student <path>` scores a `glev-student` artifact instead, and
//! `--calibrate` tunes the abstain thresholds for the scored model on the dev splits instead of
//! using the frozen router's (`expected.json`); `--threshold <p>` uses one threshold everywhere
//! (an uncalibrated graph's default). `--hybrid` scores the shipped hybrid (student ranking,
//! frozen router confidence). `--rows` prints one JSON line per scored question instead (the
//! model's ranked distribution and rule abstention, for threshold-free offline analysis).

use std::path::Path;

use glev_decide::Decider;
use glev_eval::{Case, Report, Thresholds, evaluate, load_cases, rows};
use glev_general_router::RoutingState;
use glev_general_router::frozen_router;
use glev_student::{Student, frozen_hybrid};

fn main() -> Result<(), String> {
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../glev-general-router/tests/fixtures");
    let cases = load_cases(&fixtures.join("cases.jsonl"))?;
    let frozen = Thresholds::from_expected(&fixtures.join("expected.json"))?;
    let arguments = std::env::args().collect::<Vec<_>>();
    let student = arguments
        .iter()
        .position(|argument| argument == "--student")
        .map(|index| arguments.get(index + 1).ok_or("--student needs a path"))
        .transpose()?;
    let calibrate = arguments.iter().any(|argument| argument == "--calibrate");
    let frozen = match arguments
        .iter()
        .position(|argument| argument == "--threshold")
    {
        Some(index) => Thresholds::uniform(
            arguments
                .get(index + 1)
                .ok_or("--threshold needs a value")?
                .parse::<f64>()
                .map_err(|error| error.to_string())?,
        ),
        None => frozen,
    };
    let hybrid = arguments.iter().any(|argument| argument == "--hybrid");
    if arguments.iter().any(|argument| argument == "--rows") {
        let scored = match student {
            None if hybrid => rows(&frozen_hybrid().map_err(|error| error.to_string())?, &cases)?,
            Some(path) => {
                let bytes = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
                let student = Student::from_bytes(&bytes).map_err(|error| error.to_string())?;
                rows(&student, &cases)?
            }
            None => rows(frozen_router().map_err(|error| error.to_string())?, &cases)?,
        };
        for row in scored {
            println!(
                "{}",
                serde_json::to_string(&row).map_err(|error| error.to_string())?
            );
        }
        return Ok(());
    }
    let report = match student {
        None if hybrid => score(
            &frozen_hybrid().map_err(|error| error.to_string())?,
            &cases,
            frozen,
            calibrate,
        )?,
        Some(path) => {
            let bytes = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
            let student = Student::from_bytes(&bytes).map_err(|error| error.to_string())?;
            score(&student, &cases, frozen, calibrate)?
        }
        None => score(
            frozen_router().map_err(|error| error.to_string())?,
            &cases,
            frozen,
            calibrate,
        )?,
    };
    if arguments.iter().any(|argument| argument == "--json") {
        let json = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
        println!("{json}");
    } else {
        print!("{}", report.to_markdown());
    }
    Ok(())
}

fn score<D>(
    decider: &D,
    cases: &[Case],
    frozen: Thresholds,
    calibrate: bool,
) -> Result<Report, String>
where
    D: Decider<State = RoutingState>,
{
    let thresholds = if calibrate {
        let tuned = Thresholds::calibrate(decider, cases)?;
        eprintln!("calibrated thresholds: {:?}", tuned.by_suite());
        tuned
    } else {
        frozen
    };
    evaluate(decider, cases, &thresholds)
}
