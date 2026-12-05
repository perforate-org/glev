//! The shipped student and the hybrid route over the whole fixture.

use glev_decide::Decider;
use glev_embed::frozen_embedding;
use glev_general_router::{RoutingContext, frozen_router, route_request};
use glev_student::{frozen_hybrid, frozen_hybrid_v2, frozen_student};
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
fn the_hybrids_keep_the_frozen_confidence() {
    let router = frozen_router().expect("router");
    for hybrid in [
        frozen_hybrid().expect("hybrid"),
        frozen_hybrid_v2().expect("hybrid v2"),
    ] {
        for (question, context) in fixture() {
            let probabilities = hybrid.probabilities(&question, &context);
            let total: f64 = probabilities
                .iter()
                .map(|(_, probability)| probability)
                .sum();
            assert!((total - 1.0).abs() < 1e-9, "{question}");
            let (chosen, confidence) = top(&probabilities);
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
}

#[test]
fn v2_chooses_the_student_top_and_production_adds_the_weighted_cosine() {
    let student = frozen_student().expect("student");
    let embedding = frozen_embedding().expect("embedding");
    let (v2, v3) = (
        frozen_hybrid_v2().expect("v2"),
        frozen_hybrid().expect("production"),
    );
    assert_eq!(v2.version(), 2);
    assert_eq!(v3.version(), 4);
    assert_eq!(embedding.weight(), 16.0);
    let mut changed = 0;
    for (question, context) in fixture() {
        let probabilities = student.probabilities(&question, &context);
        assert_eq!(
            top(&v2.probabilities(&question, &context)).0,
            top(&probabilities).0,
            "{question}"
        );
        let cosines = embedding.cosines(
            &question,
            context
                .operations
                .iter()
                .map(RoutingContext::operation_text)
                .collect::<Vec<_>>()
                .iter()
                .map(String::as_str),
        );
        let scores = probabilities
            .iter()
            .zip(&cosines)
            .map(|((id, p), cosine)| (id.clone(), p.max(1e-12).ln() + 16.0 * cosine))
            .collect::<Vec<_>>();
        let chosen = top(&v3.probabilities(&question, &context)).0;
        assert_eq!(chosen, top(&scores).0, "{question}");
        changed += usize::from(chosen != top(&probabilities).0);
    }
    assert!(changed > 0, "the cosine never changed a choice");
}
