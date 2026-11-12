//! Parity/quality runner: reproduce the frozen Python fixture table with the Rust router.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use glev_general_router::{
    Router, SlotLiteral, context::RoutingContext, extract_slots, rule_abstain,
};
use serde::Deserialize;
use serde_json::{Value, json};

const DECISION_EPSILON: f64 = 1e-12;

fn expand_clone(context: &RoutingContext, operations: usize, seed: usize) -> RoutingContext {
    let mut cards = context.operations.clone();
    let original = context.operations.len();
    let mut index = seed;
    while cards.len() < operations {
        let base = cards[index % original].clone();
        let variant = index / original + 2;
        cards.push(glev_general_router::OperationCard {
            id: format!("{}-alt{variant}", base.id),
            description: format!("{} Alternative variant {variant}.", base.description),
            parameters: base.parameters,
            result: base.result,
        });
        index += 1;
    }
    RoutingContext {
        schema_version: context.schema_version,
        graph: context.graph.clone(),
        operations: cards,
        abstain_option: context.abstain_option.clone(),
    }
}

#[derive(Debug, Deserialize)]
struct PythonSlot {
    value: SlotLiteral,
    surface: String,
    start: usize,
    end: usize,
    rule: String,
}

#[derive(Debug, Deserialize)]
struct Case {
    question: String,
    context: RoutingContext,
    #[serde(default)]
    expected_op: Option<String>,
    suite: String,
    #[serde(default)]
    split: String,
    #[serde(default)]
    oos: bool,
    python_probabilities: BTreeMap<String, f64>,
    #[serde(default)]
    python_slots: Option<BTreeMap<String, PythonSlot>>,
    #[serde(default)]
    python_slot_missing: Vec<String>,
    #[serde(default)]
    python_slot_ambiguous: Vec<String>,
    #[serde(default)]
    python_rule_abstain: Option<bool>,
}

struct Report {
    failures: Vec<String>,
}

impl Report {
    fn new() -> Self {
        Self { failures: vec![] }
    }

    fn check(&mut self, condition: bool, message: impl Into<String>) {
        if !condition {
            self.failures.push(message.into());
        }
    }
}

fn close(left: f64, right: f64, tolerance: f64) -> bool {
    (left - right).abs() <= tolerance
}

struct Metrics {
    top1: f64,
    top5: f64,
    mrr: f64,
    coverage: f64,
    oos_abstain: f64,
    selective_accuracy: f64,
}

fn metrics(router: &Router, rows: &[&Case], threshold: f64) -> Metrics {
    let mut correct = 0usize;
    let mut top5 = 0usize;
    let mut reciprocal = 0.0;
    let mut covered = 0usize;
    let mut covered_correct = 0usize;
    let mut in_domain = 0usize;
    let mut oos = 0usize;
    let mut abstained = 0usize;
    for row in rows {
        if row.oos {
            oos += 1;
            let (_, maximum) = router.predict(&row.question, &row.context);
            if maximum <= threshold + DECISION_EPSILON {
                abstained += 1;
            }
            continue;
        }
        in_domain += 1;
        let expected = row.expected_op.as_deref().unwrap_or("none-of-these");
        let (ordered, maximum) = router.predict(&row.question, &row.context);
        let position = ordered
            .iter()
            .position(|id| id == expected)
            .map(|index| index + 1)
            .unwrap_or(ordered.len() + 1);
        let hit = position == 1;
        correct += hit as usize;
        top5 += (position <= 5) as usize;
        reciprocal += 1.0 / position as f64;
        if maximum > threshold + DECISION_EPSILON {
            covered += 1;
            covered_correct += hit as usize;
        }
    }
    Metrics {
        top1: correct as f64 / in_domain.max(1) as f64,
        top5: top5 as f64 / in_domain.max(1) as f64,
        mrr: reciprocal / in_domain.max(1) as f64,
        coverage: covered as f64 / in_domain.max(1) as f64,
        oos_abstain: abstained as f64 / oos.max(1) as f64,
        selective_accuracy: covered_correct as f64 / covered.max(1) as f64,
    }
}

fn rule_metrics(router: &Router, rows: &[&Case]) -> Metrics {
    let mut correct = 0usize;
    let mut top5 = 0usize;
    let mut covered = 0usize;
    let mut covered_correct = 0usize;
    let mut in_domain = 0usize;
    let mut oos = 0usize;
    let mut abstained = 0usize;
    for row in rows {
        if row.oos {
            oos += 1;
            if rule_abstain(&row.question) {
                abstained += 1;
            }
            continue;
        }
        in_domain += 1;
        let expected = row.expected_op.as_deref().unwrap_or("none-of-these");
        let (ordered, _) = router.predict(&row.question, &row.context);
        let position = ordered
            .iter()
            .position(|id| id == expected)
            .map(|index| index + 1)
            .unwrap_or(ordered.len() + 1);
        correct += (position == 1) as usize;
        top5 += (position <= 5) as usize;
        if !rule_abstain(&row.question) {
            covered += 1;
            covered_correct += (position == 1) as usize;
        }
    }
    Metrics {
        top1: correct as f64 / in_domain.max(1) as f64,
        top5: top5 as f64 / in_domain.max(1) as f64,
        mrr: 0.0,
        coverage: covered as f64 / in_domain.max(1) as f64,
        oos_abstain: abstained as f64 / oos.max(1) as f64,
        selective_accuracy: covered_correct as f64 / covered.max(1) as f64,
    }
}

fn check_metric(
    report: &mut Report,
    name: &str,
    actual: &Metrics,
    expected: &Value,
    fields: &[&str],
) {
    for field in fields {
        let expected_value = expected
            .get(*field)
            .and_then(Value::as_f64)
            .unwrap_or(f64::NAN);
        let actual_value = match *field {
            "top1" => actual.top1,
            "top5" => actual.top5,
            "mrr" => actual.mrr,
            "coverage" => actual.coverage,
            "oos_abstain" => actual.oos_abstain,
            "selective_accuracy" => actual.selective_accuracy,
            _ => f64::NAN,
        };
        report.check(
            close(actual_value, expected_value, 1e-9),
            format!("metric {name}.{field}: rust={actual_value:.6} python={expected_value:.6}"),
        );
    }
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let artifact_text =
        fs::read_to_string(root.join("artifacts/general-router-v1.json")).expect("artifact");
    let artifact =
        glev_general_router::Artifact::from_json(&artifact_text).expect("artifact valid");
    let router = Router::new(artifact);
    let cases_text = fs::read_to_string(root.join("tests/fixtures/cases.jsonl")).expect("cases");
    let cases: Vec<Case> = cases_text
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("case"))
        .collect();
    let expected: Value = serde_json::from_str(
        &fs::read_to_string(root.join("tests/fixtures/expected.json")).expect("expected"),
    )
    .expect("expected JSON");
    let mut report = Report::new();

    for case in &cases {
        case.context.validate().expect("valid context");
        let mut rust_probabilities = BTreeMap::new();
        let (ordered, _) = router.predict(&case.question, &case.context);
        for (id, probability) in router.probabilities(&case.question, &case.context) {
            rust_probabilities.insert(id, probability);
        }
        report.check(
            rust_probabilities.len() == case.python_probabilities.len(),
            format!("case probability count differs: {}", case.question),
        );
        for (id, python) in &case.python_probabilities {
            if let Some(rust) = rust_probabilities.get(id) {
                report.check(
                    close(*rust, *python, 1e-6),
                    format!(
                        "case probability {id} differs: rust={rust:.9} python={python:.9} q={}",
                        case.question
                    ),
                );
            } else {
                report.check(
                    false,
                    format!("missing probability {id} q={}", case.question),
                );
            }
        }
        let python_top = case
            .python_probabilities
            .iter()
            .max_by(|left, right| {
                left.1
                    .partial_cmp(right.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| right.0.cmp(left.0))
            })
            .map(|(id, _)| id.clone())
            .expect("probabilities");
        report.check(
            ordered[0] == python_top,
            format!(
                "top operation differs: rust={} python={} q={}",
                ordered[0], python_top, case.question
            ),
        );
        if let Some(expected_op) = &case.expected_op
            && expected_op != "none-of-these"
            && let Some(card) = case
                .context
                .operations
                .iter()
                .find(|card| &card.id == expected_op)
        {
            let extraction = extract_slots(&case.question, card);
            let python_slots = case.python_slots.as_ref().expect("python slots");
            report.check(
                extraction.values.len() == python_slots.len(),
                format!("slot count differs for {}", case.question),
            );
            for (name, python) in python_slots {
                match extraction.values.get(name) {
                    Some(rust_value) => {
                        report.check(
                            rust_value.value == python.value,
                            format!(
                                "slot value {name} differs for {}: rust={:?} python={:?}",
                                case.question, rust_value.value, python.value
                            ),
                        );
                        report.check(
                            rust_value.surface == python.surface,
                            format!("slot surface {name} differs for {}", case.question),
                        );
                        report.check(
                            rust_value.start == python.start && rust_value.end == python.end,
                            format!(
                                "slot span {name} differs for {}: rust={:?} python={:?}",
                                case.question,
                                (rust_value.start, rust_value.end),
                                (python.start, python.end)
                            ),
                        );
                        report.check(
                            rust_value.rule == python.rule,
                            format!(
                                "slot rule {name} differs for {}: rust={} python={}",
                                case.question, rust_value.rule, python.rule
                            ),
                        );
                    }
                    None => {
                        report.check(false, format!("missing slot {name} for {}", case.question))
                    }
                }
            }
            let mut rust_missing = extraction.missing.clone();
            rust_missing.sort();
            let mut python_missing = case.python_slot_missing.clone();
            python_missing.sort();
            report.check(
                rust_missing == python_missing,
                format!(
                    "missing slots differ for {}: rust={rust_missing:?} python={python_missing:?}",
                    case.question
                ),
            );
            let mut rust_ambiguous = extraction.ambiguous.clone();
            rust_ambiguous.sort();
            let mut python_ambiguous = case.python_slot_ambiguous.clone();
            python_ambiguous.sort();
            report.check(
                rust_ambiguous == python_ambiguous,
                format!("ambiguous slots differ for {}", case.question),
            );
        }
        if let Some(python_rule) = case.python_rule_abstain {
            report.check(
                rule_abstain(&case.question) == python_rule,
                format!("OOS rule differs for {}", case.question),
            );
        }
    }

    let by_suite = |suite: &str, split: Option<&str>| -> Vec<&Case> {
        cases
            .iter()
            .filter(|case| case.suite == suite && split.is_none_or(|split| case.split == split))
            .collect()
    };
    let thresholds = &expected["metrics"]["thresholds"];
    let threshold = |name: &str| thresholds[name].as_f64().expect("threshold");
    let suite_checks: Vec<(&str, Metrics, &str)> = vec![
        (
            "synthetic_test",
            metrics(
                &router,
                &by_suite("synthetic", Some("test")),
                threshold("synthetic"),
            ),
            "synthetic_test",
        ),
        (
            "gate_real_dev",
            metrics(
                &router,
                &by_suite("gate", Some("real_dev")),
                threshold("gate"),
            ),
            "gate_real_dev",
        ),
        (
            "gate_real_test",
            metrics(
                &router,
                &by_suite("gate", Some("real_test")),
                threshold("gate"),
            ),
            "gate_real_test",
        ),
        (
            "holdout",
            metrics(&router, &by_suite("holdout", None), threshold("gate")),
            "holdout",
        ),
        (
            "movie_dev",
            metrics(&router, &by_suite("movie", Some("dev")), threshold("movie")),
            "movie_dev",
        ),
        (
            "movie_test",
            metrics(
                &router,
                &by_suite("movie", Some("test")),
                threshold("movie"),
            ),
            "movie_test",
        ),
        (
            "knowledge_dev",
            metrics(
                &router,
                &by_suite("knowledge", Some("dev")),
                threshold("knowledge"),
            ),
            "knowledge_dev",
        ),
        (
            "knowledge_test",
            metrics(
                &router,
                &by_suite("knowledge", Some("test")),
                threshold("knowledge"),
            ),
            "knowledge_test",
        ),
    ];
    for (_, actual, expected_name) in &suite_checks {
        check_metric(
            &mut report,
            expected_name,
            actual,
            &expected["metrics"][*expected_name],
            &["top1", "top5", "coverage", "oos_abstain"],
        );
    }
    let wild = rule_metrics(&router, &by_suite("wild", None));
    check_metric(
        &mut report,
        "wild_rule",
        &wild,
        &expected["metrics"]["wild_rule"],
        &[
            "top1",
            "top5",
            "coverage",
            "oos_abstain",
            "selective_accuracy",
        ],
    );

    let synthetic_test = by_suite("synthetic", Some("test"));
    let mut scale_correct = 0usize;
    let mut scale_top5 = 0usize;
    let mut scale_in_domain = 0usize;
    for (index, case) in synthetic_test.iter().enumerate() {
        if case.oos {
            continue;
        }
        scale_in_domain += 1;
        let expanded = expand_clone(&case.context, 50, index);
        let expected_op = case.expected_op.as_deref().unwrap_or("none-of-these");
        let (ordered, _) = router.predict(&case.question, &expanded);
        let position = ordered
            .iter()
            .position(|id| id == expected_op)
            .map(|position| position + 1)
            .unwrap_or(ordered.len() + 1);
        scale_correct += (position == 1) as usize;
        scale_top5 += (position <= 5) as usize;
    }
    let scale_top1 = scale_correct as f64 / scale_in_domain.max(1) as f64;
    let scale_top5_rate = scale_top5 as f64 / scale_in_domain.max(1) as f64;
    report.check(
        close(
            scale_top1,
            expected["metrics"]["scale_clone_50"]["top1"]
                .as_f64()
                .unwrap_or(f64::NAN),
            1e-9,
        ),
        format!(
            "scale_clone_50.top1: rust={scale_top1:.6} python={}",
            expected["metrics"]["scale_clone_50"]["top1"]
        ),
    );
    report.check(
        close(
            scale_top5_rate,
            expected["metrics"]["scale_clone_50"]["top5"]
                .as_f64()
                .unwrap_or(f64::NAN),
            1e-9,
        ),
        format!(
            "scale_clone_50.top5: rust={scale_top5_rate:.6} python={}",
            expected["metrics"]["scale_clone_50"]["top5"]
        ),
    );

    let report_json = json!({
        "cases": cases.len(),
        "failures": report.failures.len(),
        "details": report.failures.iter().take(100).collect::<Vec<_>>(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report_json).expect("report JSON")
    );
    if !report.failures.is_empty() {
        std::process::exit(1);
    }
}
