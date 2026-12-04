//! The student artifact, its training and its routing answers.

use glev_decide::{Answer, Decider, QuestionId};
use glev_general_router::{
    OperationCard, ROUTE_QUESTION_ID, RoutingContext, frozen_router, route_request, rule_abstain,
};
use glev_student::{ArtifactError, Config, Example, Student, train};

fn context() -> RoutingContext {
    serde_json::from_value(serde_json::json!({
        "schema_version": 1,
        "graph": {
            "labels": [{"name": "Paper", "properties": [{"name": "title", "type": "string"}]}],
            "edges": [{"name": "CITES", "from": "Paper", "to": "Paper"}]
        },
        "operations": [
            {"id": "search-papers", "description": "Full-text search over paper abstracts.",
             "parameters": [{"name": "topic", "type": "string"}]},
            {"id": "similar-papers", "description": "Papers similar to a given paper.",
             "parameters": [{"name": "paper", "type": "string"}]},
            {"id": "papers-by-year", "description": "Papers published in a year range.",
             "parameters": [{"name": "year_from", "type": "int"}, {"name": "year_to", "type": "int"}]}
        ]
    }))
    .expect("context")
}

fn one_hot(context: &RoutingContext, id: &str) -> Vec<f64> {
    context
        .operations
        .iter()
        .map(|card: &OperationCard| if card.id == id { 1.0 } else { 0.0 })
        .collect()
}

fn config() -> Config {
    Config {
        buckets: 1 << 10,
        dim: 8,
        epochs: 30,
        ..Config::default()
    }
}

fn examples(config: &Config) -> Vec<Example> {
    let context = context();
    [
        ("Find papers about graph databases.", "search-papers"),
        ("Papers that discuss query planning.", "search-papers"),
        ("Papers like Attention Is All You Need.", "similar-papers"),
        ("Something close to the BERT paper.", "similar-papers"),
        ("Papers from 2010 to 2015.", "papers-by-year"),
        (
            "Which papers came out between 1999 and 2003?",
            "papers-by-year",
        ),
    ]
    .into_iter()
    .map(|(question, id)| {
        Example::new(question, &context, one_hot(&context, id), config.buckets).expect("example")
    })
    .collect()
}

fn trained() -> Student {
    let config = config();
    let base = frozen_router().expect("router").weights().to_vec();
    train(&examples(&config), &base, &config)
}

#[test]
fn training_is_deterministic_and_round_trips() {
    let student = trained();
    assert_eq!(student, trained());
    let bytes = student.to_bytes();
    assert_eq!(Student::from_bytes(&bytes), Ok(student));
}

#[test]
fn tampered_or_truncated_artifacts_are_refused() {
    let mut bytes = trained().to_bytes();
    assert_eq!(
        Student::from_bytes(&bytes[..bytes.len() - 1]),
        Err(ArtifactError::Checksum)
    );
    if let Some(byte) = bytes.get_mut(40) {
        *byte ^= 1;
    }
    assert_eq!(Student::from_bytes(&bytes), Err(ArtifactError::Checksum));
    assert_eq!(Student::from_bytes(b"nope"), Err(ArtifactError::Magic));
}

#[test]
fn the_student_fits_its_training_questions() {
    let student = trained();
    let context = context();
    for (question, id) in [
        ("Find papers about graph databases.", "search-papers"),
        ("Papers like Attention Is All You Need.", "similar-papers"),
        ("Papers from 2010 to 2015.", "papers-by-year"),
    ] {
        let probabilities = student.probabilities(question, &context);
        let total: f64 = probabilities.iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-9);
        let top = probabilities
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(top, _)| top.as_str());
        assert_eq!(top, Some(id), "{question}");
    }
}

#[test]
fn the_decider_answers_with_the_student_distribution_and_the_rule() {
    let student = trained();
    for question in [
        "Find papers about graph databases.",
        "What time is it in New York?",
    ] {
        let request = route_request(question, context()).expect("request");
        let response = student.decide(&request).expect("answer");
        let judgement = response
            .get(&QuestionId::new(ROUTE_QUESTION_ID).expect("id"))
            .expect("judgement");
        let Answer::Choice(distribution) = judgement.answer() else {
            panic!("not a choice");
        };
        for (id, probability) in student.probabilities(question, &context()) {
            let key = glev_decide::OptionKey::new(id).expect("key");
            assert_eq!(distribution.get(&key).map(|p| p.get()), Some(probability));
        }
        assert_eq!(judgement.abstain().is_some(), rule_abstain(question));
        assert_eq!(response.model().name(), glev_student::STUDENT_MODEL);
    }
}
