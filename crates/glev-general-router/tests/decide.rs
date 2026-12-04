//! The router as a decider answers exactly what the frozen router answers, on every fixture case.

use std::fs;

use glev_decide::{
    AbstainReason, Answer, DecideError, Decider, Question, QuestionId, Questions, Request,
};
use glev_general_router::{
    ROUTE_QUESTION_ID, RouteRequestError, RoutingContext, RoutingState, frozen_router,
    route_request, rule_abstain,
};

#[derive(serde::Deserialize)]
struct Case {
    question: String,
    context: RoutingContext,
}

fn cases() -> Vec<Case> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    fs::read_to_string(root.join("tests/fixtures/cases.jsonl"))
        .expect("cases")
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("case"))
        .collect()
}

#[test]
fn decisions_match_the_router_on_every_fixture_case() {
    let router = frozen_router().expect("router");
    let route_id = QuestionId::new(ROUTE_QUESTION_ID).expect("id");
    let cases = cases();
    assert_eq!(cases.len(), 756);
    for case in cases {
        let request = route_request(case.question.clone(), case.context.clone()).expect("request");
        let response = router.decide(&request).expect("response");
        assert_eq!(response.model().version(), router.artifact().model_version);
        let judgement = response.get(&route_id).expect("routing judgement");
        let Answer::Choice(distribution) = judgement.answer() else {
            panic!("routing answers a choice");
        };
        let expected = router.probabilities(&case.question, &case.context);
        assert_eq!(distribution.len(), expected.len());
        for (key, probability) in &expected {
            let answered = distribution
                .iter()
                .find(|(candidate, _)| candidate.as_str() == key)
                .map(|(_, answered)| answered.get())
                .expect("every card is an option");
            assert_eq!(
                answered.to_bits(),
                probability.to_bits(),
                "{}",
                case.question
            );
        }
        let (ordered, _) = router.predict(&case.question, &case.context);
        assert_eq!(
            Some(distribution.top().0.as_str()),
            ordered.first().map(String::as_str)
        );
        let abstain = rule_abstain(&case.question).then_some(AbstainReason::OutOfScopeRule);
        assert_eq!(judgement.abstain(), abstain, "{}", case.question);
    }
}

#[test]
fn the_router_refuses_questions_it_was_not_trained_for() {
    let router = frozen_router().expect("router");
    let context = cases().remove(0).context;
    let state = RoutingState::new("Find papers about graphs.", context).expect("state");
    let noul = QuestionId::new("answered").expect("id");
    let request = Request::new(
        state,
        Questions::new(vec![(noul.clone(), Question::noul("Is it answered?"))]).expect("questions"),
    );
    assert!(matches!(
        router.decide(&request),
        Err(DecideError::Unsupported { question, .. }) if question == noul
    ));
}

#[test]
fn an_invalid_context_never_reaches_the_router() {
    let mut context = cases().remove(0).context;
    context.operations.clear();
    assert!(matches!(
        route_request("anything", context),
        Err(RouteRequestError::Context(_))
    ));
}
