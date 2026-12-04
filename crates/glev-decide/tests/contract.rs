use glev_decide::{
    AbstainReason, Answer, ChoiceOption, DecideError, Distribution, Judgement, LevelDistribution,
    Levels, MAX_CHOICE_OPTIONS, ModelVersion, OptionKey, Options, Probability, Question,
    QuestionId, Questions, Response, SpecError, Threshold,
};

fn key(text: &str) -> OptionKey {
    OptionKey::new(text).expect("key")
}

fn id(text: &str) -> QuestionId {
    QuestionId::new(text).expect("id")
}

fn p(value: f64) -> Probability {
    Probability::new(value).expect("probability")
}

fn options(keys: &[&str]) -> Options {
    Options::new(
        keys.iter()
            .map(|text| ChoiceOption::new(key(text), format!("option {text}")))
            .collect(),
    )
    .expect("options")
}

fn distribution(entries: &[(&str, f64)]) -> Distribution {
    Distribution::new(
        entries
            .iter()
            .map(|(text, value)| (key(text), p(*value)))
            .collect(),
    )
    .expect("distribution")
}

fn model() -> ModelVersion {
    ModelVersion::new("test", 1)
}

fn questions() -> Questions {
    Questions::new(vec![
        (id("op"), Question::choice("which?", options(&["a", "b"]))),
        (id("done"), Question::noul("is it answered?")),
        (
            id("grade"),
            Question::score(
                "how relevant?",
                Levels::new(vec!["no".into(), "some".into(), "high".into()]).expect("levels"),
            ),
        ),
    ])
    .expect("questions")
}

fn full_answers() -> Vec<(QuestionId, Judgement)> {
    vec![
        (
            id("grade"),
            Judgement::new(Answer::Score(
                LevelDistribution::new(vec![p(0.2), p(0.3), p(0.5)]).expect("levels"),
            )),
        ),
        (
            id("op"),
            Judgement::new(Answer::Choice(distribution(&[("b", 0.6), ("a", 0.4)]))),
        ),
        (id("done"), Judgement::new(Answer::Noul(p(0.9)))),
    ]
}

#[test]
fn question_ids_are_short_lowercase_slugs() {
    assert!(QuestionId::new("route_1-a").is_ok());
    for bad in ["", "Upper", "has space", "ü", &"x".repeat(65)] {
        assert_eq!(
            QuestionId::new(bad),
            Err(SpecError::QuestionId(bad.to_owned()))
        );
    }
}

#[test]
fn option_keys_are_bounded() {
    assert!(OptionKey::new("films-by-year").is_ok());
    assert!(OptionKey::new("").is_err());
    assert!(OptionKey::new("k".repeat(129)).is_err());
    assert!(OptionKey::new("k".repeat(128)).is_ok());
}

#[test]
fn options_reject_empty_oversized_and_duplicate_sets() {
    assert_eq!(Options::new(vec![]), Err(SpecError::OptionCount(0)));
    let many = (0..=MAX_CHOICE_OPTIONS)
        .map(|index| ChoiceOption::new(key(&index.to_string()), ""))
        .collect::<Vec<_>>();
    assert_eq!(
        Options::new(many),
        Err(SpecError::OptionCount(MAX_CHOICE_OPTIONS + 1))
    );
    let twice = vec![
        ChoiceOption::new(key("a"), "1"),
        ChoiceOption::new(key("a"), "2"),
    ];
    assert_eq!(
        Options::new(twice),
        Err(SpecError::DuplicateOption(key("a")))
    );
}

#[test]
fn levels_need_two_or_more() {
    assert_eq!(
        Levels::new(vec!["only".into()]),
        Err(SpecError::LevelCount(1))
    );
}

#[test]
fn questions_need_one_and_unique_ids() {
    assert_eq!(Questions::new(vec![]), Err(SpecError::NoQuestions));
    let twice = vec![
        (id("q"), Question::noul("a")),
        (id("q"), Question::noul("b")),
    ];
    assert_eq!(
        Questions::new(twice),
        Err(SpecError::DuplicateQuestion(id("q")))
    );
}

#[test]
fn probabilities_are_finite_and_in_range() {
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(Probability::new(bad).is_err(), "{bad}");
    }
    assert_eq!(p(0.0).get(), 0.0);
    assert_eq!(p(1.0).get(), 1.0);
}

#[test]
fn distributions_sum_to_one_without_duplicates() {
    assert!(Distribution::new(vec![]).is_err());
    assert!(Distribution::new(vec![(key("a"), p(0.5)), (key("b"), p(0.4))]).is_err());
    assert!(Distribution::new(vec![(key("a"), p(0.5)), (key("a"), p(0.5))]).is_err());
    assert!(LevelDistribution::new(vec![p(0.5), p(0.4)]).is_err());
}

#[test]
fn top_breaks_ties_by_key_not_listing_order() {
    let tied = distribution(&[("b", 0.4), ("a", 0.4), ("c", 0.2)]);
    assert_eq!(tied.top(), (&key("a"), p(0.4)));
    let ranked = tied
        .ranked()
        .into_iter()
        .map(|(key, _)| key.as_str())
        .collect::<Vec<_>>();
    assert_eq!(ranked, ["a", "b", "c"]);
    assert_eq!(distribution(&[("x", 0.1), ("y", 0.9)]).top().0, &key("y"));
}

#[test]
fn a_top_equal_to_the_threshold_abstains() {
    let answer = distribution(&[("a", 0.75), ("b", 0.25)]);
    let at = Threshold::new(0.75).expect("threshold");
    let below = Threshold::new(0.7).expect("threshold");
    assert_eq!(answer.confident_top(at), None);
    assert_eq!(answer.confident_top(below), Some(&key("a")));
    assert!(Threshold::new(1.5).is_err());
}

#[test]
fn a_complete_response_is_kept_in_question_order() {
    let response = Response::checked(model(), full_answers(), &questions()).expect("response");
    let order = response
        .iter()
        .map(|(id, _)| id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(order, ["op", "done", "grade"]);
    assert_eq!(response.model(), &model());
    assert_eq!(
        response.get(&id("done")).map(Judgement::abstain),
        Some(None)
    );
}

#[test]
fn abstention_keeps_the_answer() {
    let answer = Answer::Noul(p(0.1));
    let judgement = Judgement::abstaining(answer.clone(), AbstainReason::OutOfScopeRule);
    assert_eq!(judgement.answer(), &answer);
    assert_eq!(judgement.abstain(), Some(AbstainReason::OutOfScopeRule));
}

fn rejects(judgements: Vec<(QuestionId, Judgement)>) {
    assert!(matches!(
        Response::checked(model(), judgements, &questions()),
        Err(DecideError::InvalidAnswer(_))
    ));
}

#[test]
fn a_missing_answer_fails_closed() {
    let mut judgements = full_answers();
    judgements.pop();
    rejects(judgements);
}

#[test]
fn an_unknown_or_duplicated_answer_fails_closed() {
    let mut unknown = full_answers();
    unknown.push((id("other"), Judgement::new(Answer::Noul(p(0.5)))));
    rejects(unknown);
    let mut twice = full_answers();
    twice.push((id("done"), Judgement::new(Answer::Noul(p(0.5)))));
    rejects(twice);
}

#[test]
fn a_mistyped_answer_fails_closed() {
    let mut judgements = full_answers();
    judgements.pop();
    judgements.push((
        id("done"),
        Judgement::new(Answer::Choice(distribution(&[("a", 1.0)]))),
    ));
    rejects(judgements);
}

#[test]
fn a_choice_over_other_keys_fails_closed() {
    let mut judgements = full_answers();
    judgements.retain(|(id, _)| id.as_str() != "op");
    judgements.push((
        id("op"),
        Judgement::new(Answer::Choice(distribution(&[("a", 1.0)]))),
    ));
    rejects(judgements.clone());
    judgements.retain(|(id, _)| id.as_str() != "op");
    judgements.push((
        id("op"),
        Judgement::new(Answer::Choice(distribution(&[("a", 0.5), ("z", 0.5)]))),
    ));
    rejects(judgements);
}

#[test]
fn a_score_over_other_levels_fails_closed() {
    let mut judgements = full_answers();
    judgements.retain(|(id, _)| id.as_str() != "grade");
    judgements.push((
        id("grade"),
        Judgement::new(Answer::Score(
            LevelDistribution::new(vec![p(0.5), p(0.5)]).expect("levels"),
        )),
    ));
    rejects(judgements);
}
