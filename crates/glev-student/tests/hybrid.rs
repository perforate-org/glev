//! The shipped student and the hybrid route over the whole fixture.

use glev_decide::Decider;
use glev_general_router::{RoutingContext, frozen_router, route_request};
use glev_student::{frozen_hybrid, frozen_student};
use sha2::{Digest, Sha256};

fn fixture() -> Vec<(String, RoutingContext)> {
    include_str!("../../glev-general-router/tests/fixtures/cases.jsonl")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let value: serde_json::Value = serde_json::from_str(line).expect("case");
            (
                value["question"].as_str().expect("question").to_owned(),
                serde_json::from_value(value["context"].clone()).expect("context"),
            )
        })
        .collect()
}

fn top(values: &[(String, f64)]) -> (String, f64) {
    values
        .iter()
        .max_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| right.0.cmp(&left.0))
        })
        .cloned()
        .expect("non-empty")
}

#[test]
fn the_shipped_student_matches_its_provenance() {
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../artifacts/student-v1.json")).expect("manifest");
    let digest = format!(
        "{:x}",
        Sha256::digest(include_bytes!("../artifacts/student-v1.bin"))
    );
    assert_eq!(manifest["sha256"].as_str(), Some(digest.as_str()));
    let student = frozen_student().expect("student");
    assert_eq!(
        manifest["model_version"].as_u64(),
        Some(u64::from(student.model_version()))
    );
    assert_eq!(student.shape().dim, 16);
    assert_eq!(student.shape().buckets, 8192);
}

#[test]
fn the_hybrid_keeps_the_frozen_confidence_and_the_student_choice() {
    let hybrid = frozen_hybrid().expect("hybrid");
    let student = frozen_student().expect("student");
    let router = frozen_router().expect("router");
    for (question, context) in fixture() {
        let probabilities = hybrid.probabilities(&question, &context);
        let total: f64 = probabilities
            .iter()
            .map(|(_, probability)| probability)
            .sum();
        assert!((total - 1.0).abs() < 1e-9, "{question}");
        let (chosen, confidence) = top(&probabilities);
        assert_eq!(
            chosen,
            top(&student.probabilities(&question, &context)).0,
            "{question}"
        );
        assert_eq!(
            confidence.to_bits(),
            router.predict(&question, &context).1.to_bits(),
            "{question}"
        );
        let (ordered, maximum) = hybrid.predict(&question, &context);
        assert_eq!(ordered.first(), Some(&chosen));
        assert_eq!(maximum.to_bits(), confidence.to_bits());
        let request = route_request(question.clone(), context).expect("request");
        assert!(hybrid.decide(&request).is_ok(), "{question}");
    }
}
