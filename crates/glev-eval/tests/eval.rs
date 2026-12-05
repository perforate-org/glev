use glev_decide::{
    Answer, DecideError, Decider, Distribution, Judgement, ModelVersion, OptionKey, Probability,
    Request, Response,
};
use glev_eval::{
    Case, Report, Thresholds, compare, default_cases, evaluate, frozen_thresholds, score,
};
use glev_general_router::{RoutingState, frozen_router};
use glev_student::{frozen_hybrid, frozen_hybrid_v2};

/// The committed baseline is what the frozen router scores; a candidate model is compared
/// against this file.
#[test]
fn the_frozen_router_reproduces_its_baseline() {
    let cases = default_cases().expect("cases");
    let thresholds = frozen_thresholds().expect("thresholds");
    let report = evaluate(frozen_router().expect("router"), &cases, &thresholds).expect("report");
    assert_reproduces(&report, include_str!("../baselines/general-router-v1.json"));
}

/// The production hybrid (v5, with the fine-tuned static embedding and the none card) and its predecessor reproduce their
/// committed baselines.
#[test]
fn the_hybrids_reproduce_their_baselines() {
    let cases = default_cases().expect("cases");
    let thresholds = frozen_thresholds().expect("thresholds");
    let v3 = evaluate(&frozen_hybrid().expect("hybrid"), &cases, &thresholds).expect("report");
    assert_reproduces(&v3, include_str!("../baselines/hybrid-v5.json"));
    let v2 = evaluate(&frozen_hybrid_v2().expect("hybrid"), &cases, &thresholds).expect("report");
    assert_reproduces(&v2, include_str!("../baselines/hybrid-v2.json"));
}

fn assert_reproduces(report: &Report, baseline: &str) {
    let baseline: Report = serde_json::from_str(baseline).expect("baseline");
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
            // Intervals are pairs; compare them element by element.
            let flatten = |value: &serde_json::Value| match value {
                serde_json::Value::Array(items) => items
                    .iter()
                    .map(|item| item.as_f64().expect("number"))
                    .collect(),
                other => vec![other.as_f64().expect("number")],
            };
            for (got, want) in flatten(value)
                .into_iter()
                .zip(flatten(&expected[slice][name]))
            {
                assert!(
                    (got - want).abs() <= 1e-12,
                    "{slice}.{name}: {got} != baseline {want}"
                );
            }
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
    // In-scope scores 0.9, 0.6, 0.9 against the out-of-scope 0.95: no pair ranks right.
    assert!(close(slice.oos_auroc, 0.0));
    // Wilson interval of 2/3: (0.2077, 0.9385).
    assert!((slice.top1_ci.0 - 0.2077).abs() < 1e-3 && (slice.top1_ci.1 - 0.9385).abs() < 1e-3);
    // The pooled test slice holds the same rows.
    assert_eq!(report.slices["pooled/test"], *slice);
}

#[test]
fn a_model_compared_with_itself_differs_by_nothing() {
    let cases = vec![
        case("right and sure", "a", false),
        case("wrong and sure", "a", false),
        case("out of scope", "none-of-these", true),
    ];
    let thresholds: Thresholds =
        serde_json::from_value(serde_json::json!({"gate": 0.7})).expect("thresholds");
    let scored = score(&Scripted, &cases, &thresholds).expect("scored");
    let comparison = compare(&scored, &scored).expect("comparison");
    let slice = &comparison.slices["gate/real_test"];
    assert_eq!(slice.top1.rows, 2);
    assert_eq!(slice.decided_right.rows, 3);
    for rate in [&slice.top1, &slice.oos_abstain, &slice.decided_right] {
        assert_eq!(rate.difference, 0.0);
        assert_eq!(rate.difference_ci, (0.0, 0.0));
        assert_eq!(rate.p_value, 1.0);
    }
}

/// The blind suite keeps its shape: unseen schemas split by domain, both languages, out-of-scope
/// questions on both splits, and no question shared with the frozen router's fixture.
#[test]
fn the_blind_suite_is_large_and_disjoint() {
    let cases = default_cases().expect("cases");
    let report = evaluate(
        frozen_router().expect("router"),
        &cases,
        &frozen_thresholds().expect("thresholds"),
    )
    .expect("report");
    for split in ["blind/dev", "blind/test"] {
        let slice = &report.slices[split];
        assert!(
            slice.in_domain >= 400 && slice.oos >= 50,
            "{split}: {slice:?}"
        );
        assert!(report.slices.contains_key(&format!("{split}/ja")));
    }
    let blind = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("suites/blind-v1.jsonl"),
    )
    .expect("blind suite");
    let fixture = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../glev-general-router/tests/fixtures/cases.jsonl"),
    )
    .expect("fixture");
    let questions = |text: &str| {
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                serde_json::from_str::<serde_json::Value>(line).expect("row")["question"]
                    .as_str()
                    .expect("question")
                    .to_owned()
            })
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert!(questions(&blind).is_disjoint(&questions(&fixture)));
}
