use std::path::Path;

use glev_decide::{
    Answer, DecideError, Decider, Distribution, Judgement, ModelVersion, OptionKey, Probability,
    Request, Response,
};
use glev_eval::{Case, Report, Thresholds, evaluate, load_cases};
use glev_general_router::{RoutingState, frozen_router};

fn fixtures() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../glev-general-router/tests/fixtures")
}

/// The committed baseline is what the frozen router scores; a candidate model is compared
/// against this file.
#[test]
fn the_frozen_router_reproduces_its_baseline() {
    let cases = load_cases(&fixtures().join("cases.jsonl")).expect("cases");
    let thresholds =
        Thresholds::from_expected(&fixtures().join("expected.json")).expect("thresholds");
    let report = evaluate(frozen_router().expect("router"), &cases, &thresholds).expect("report");
    let baseline: Report =
        serde_json::from_str(include_str!("../baselines/general-router-v1.json"))
            .expect("baseline");
    // JSON keeps 17 significant digits but serde_json's default parser may round the last bit,
    // so compare values to 1e-12 rather than bit for bit.
    assert_eq!(
        (&report.model, report.model_version),
        (&baseline.model, baseline.model_version)
    );
    let actual = serde_json::to_value(&report.slices).expect("json");
    let expected = serde_json::to_value(&baseline.slices).expect("json");
    let (actual, expected) = (
        actual.as_object().expect("map"),
        expected.as_object().expect("map"),
    );
    assert_eq!(
        actual.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    for (slice, metrics) in actual {
        for (name, value) in metrics.as_object().expect("metrics") {
            let want = expected[slice][name].as_f64().expect("number");
            let got = value.as_f64().expect("number");
            assert!(
                (got - want).abs() <= 1e-12,
                "{slice}.{name}: {got} != baseline {want}"
            );
        }
    }
}

/// Answers from a fixed table: question text → (top option, its probability).
struct Scripted;

impl Decider for Scripted {
    type State = RoutingState;

    fn model(&self) -> ModelVersion {
        ModelVersion::new("scripted", 0)
    }

    fn decide(&self, request: &Request<RoutingState>) -> Result<Response, DecideError> {
        let (top, probability) = match request.state().question() {
            "right and sure" => ("a", 0.9),
            "right but unsure" => ("a", 0.6),
            "wrong and sure" => ("b", 0.9),
            _ => ("b", 0.95),
        };
        let other = if top == "a" { "b" } else { "a" };
        let key = |text: &str| OptionKey::new(text).expect("key");
        let p = |value: f64| Probability::new(value).expect("probability");
        let distribution = Distribution::new(vec![
            (key(top), p(probability)),
            (key(other), p(1.0 - probability)),
        ])?;
        let (id, _) = request.questions().iter().next().expect("question");
        Response::checked(
            self.model(),
            vec![(id.clone(), Judgement::new(Answer::Choice(distribution)))],
            request.questions(),
        )
    }
}

fn case(question: &str, expected: &str, oos: bool) -> Case {
    serde_json::from_value(serde_json::json!({
        "question": question,
        "expected_op": expected,
        "suite": "gate",
        "split": "real_test",
        "lang": "en",
        "oos": oos,
        "context": {
            "schema_version": 1,
            "graph": {"labels": [{"name": "Film", "properties": []}], "edges": []},
            "operations": [
                {"id": "a", "description": "Operation a."},
                {"id": "b", "description": "Operation b."}
            ],
            "abstain_option": "none-of-these"
        }
    }))
    .expect("case")
}

#[test]
fn metrics_follow_their_definitions() {
    let cases = vec![
        case("right and sure", "a", false),
        case("right but unsure", "a", false),
        case("wrong and sure", "a", false),
        case("out of scope", "none-of-these", true),
    ];
    let thresholds: Thresholds =
        serde_json::from_value(serde_json::json!({"gate": 0.7})).expect("thresholds");
    let report = evaluate(&Scripted, &cases, &thresholds).expect("report");
    let slice = &report.slices["gate/real_test"];
    let close = |left: f64, right: f64| (left - right).abs() < 1e-12;
    assert_eq!((slice.in_domain, slice.oos), (3, 1));
    assert!(close(slice.top1, 2.0 / 3.0));
    assert!(close(slice.top5, 1.0));
    assert!(close(slice.mrr, (1.0 + 1.0 + 0.5) / 3.0));
    // 0.6 does not clear 0.7; the two sure answers do.
    assert!(close(slice.coverage, 2.0 / 3.0));
    assert!(close(slice.selective_accuracy, 0.5));
    // The out-of-scope question is answered at 0.95, so it is not abstained.
    assert!(close(slice.oos_abstain, 0.0));
    // Bins: 0.6 → right (gap 0.4); 0.9 ×2 → one right (gap 0.4).
    assert!(close(slice.ece, (1.0 / 3.0) * 0.4 + (2.0 / 3.0) * 0.4));
    let brier = (2.0 * 0.01 + 2.0 * 0.16 + 2.0 * 0.81) / 3.0;
    assert!(close(slice.brier, brier));
    // Most confident first: 0.9 right, 0.9 wrong, 0.6 right → risks 0, 1/2, 1/3.
    assert!(close(slice.aurc, (0.0 + 0.5 + 1.0 / 3.0) / 3.0));
}
