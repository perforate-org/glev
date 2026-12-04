//! Prints the routing evaluation of the frozen general router.
//!
//! `glev-eval` prints a Markdown table; `glev-eval --json` prints the report as JSON (the format
//! of `baselines/`).

use std::path::Path;

use glev_eval::{Thresholds, evaluate, load_cases};
use glev_general_router::frozen_router;

fn main() -> Result<(), String> {
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../glev-general-router/tests/fixtures");
    let cases = load_cases(&fixtures.join("cases.jsonl"))?;
    let thresholds = Thresholds::from_expected(&fixtures.join("expected.json"))?;
    let router = frozen_router().map_err(|error| error.to_string())?;
    let report = evaluate(router, &cases, &thresholds)?;
    if std::env::args().any(|argument| argument == "--json") {
        let json = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
        println!("{json}");
    } else {
        print!("{}", report.to_markdown());
    }
    Ok(())
}
