//! Judging flat against a fake decision model that answers as each passage's text says.

use glev_decide::{DecideError, ModelVersion, Request, Response};
use glev_judge::systemone::{answer, body};
use glev_judge::{CANDIDATES, FINAL, Flat, Judged, PER_REQUEST, Passage, READ_CHARS, blended};
use serde_json::{Value, json};

/// How a fake model answers a request's body, as the endpoint would.
type Answering<'a> = &'a dyn Fn(&Value) -> String;

/// Judges `texts` for `question`, sending each request through `answering` as JSON: the order,
/// and the bodies sent.
fn judge(
    texts: &[String],
    answering: Answering<'_>,
) -> (Result<Vec<Judged>, DecideError>, Vec<String>) {
    let passages: Vec<Passage<'_>> = texts.iter().map(|text| Passage::new(None, text)).collect();
    let mut sent = Vec::new();
    let mut ask = |request: &Request<String>| -> Result<Response, DecideError> {
        let raw = body("clef", request)?;
        let answered = answering(&serde_json::from_str(&raw).unwrap());
        sent.push(raw);
        answer(ModelVersion::new("clef", 1), request, answered.as_bytes())
    };
    let judged = (|| {
        let flat = Flat::new("tea?", &passages);
        let reads = flat.reads().unwrap();
        let answers = reads.iter().map(&mut ask).collect::<Result<Vec<_>, _>>()?;
        let choosing = flat.read(&answers)?;
        let chose = choosing.choice().map(&mut ask).transpose()?;
        choosing.chose(chose.as_ref())
    })();
    (judged, sent)
}

/// The number a passage line ends with: how likely the fake model finds it answers.
fn score_of(line: &str) -> f64 {
    line.rsplit('#')
        .next()
        .and_then(|score| score.trim().parse().ok())
        .unwrap_or(0.0)
}

/// The passage lines of a request's state.
fn lines(body: &Value) -> Vec<String> {
    let state = body["state"].as_str().unwrap();
    let (_, passages) = state.split_once("Passages:\n").unwrap();
    passages.lines().map(str::to_owned).collect()
}

/// A model that finds each passage as likely to answer as the number it ends with says, and in
/// the final choice gives the one ending in `favourite` 0.9 and the rest share 0.1.
fn reading(favourite: &'static str) -> impl Fn(&Value) -> String {
    move |body: &Value| {
        let lines = lines(body);
        let questions = body["questions"].as_object().unwrap();
        let answers = if questions.contains_key("best") {
            let others = lines
                .iter()
                .filter(|line| !line.ends_with(favourite))
                .count();
            let probabilities: serde_json::Map<String, Value> = (1_usize..)
                .zip(&lines)
                .map(|(key, line)| {
                    let p = if line.ends_with(favourite) {
                        0.9
                    } else {
                        0.1 / others as f64
                    };
                    (key.to_string(), json!(p))
                })
                .collect();
            json!({ "best": { "probabilities": probabilities } })
        } else {
            let answers: serde_json::Map<String, Value> = (1_usize..)
                .zip(&lines)
                .map(|(key, line)| (format!("c{key}"), json!({ "noul": score_of(line) })))
                .collect();
            Value::Object(answers)
        };
        json!({ "answers": answers }).to_string()
    }
}

/// Passage texts that end in their likelihood of answering.
fn texts(scores: &[f64]) -> Vec<String> {
    scores
        .iter()
        .map(|score| format!("text #{score}"))
        .collect()
}

fn places(judged: &[Judged]) -> Vec<usize> {
    judged.iter().map(|judged| judged.place).collect()
}

fn parsed(raw: &[String]) -> Vec<Value> {
    raw.iter()
        .map(|body| serde_json::from_str(body).unwrap())
        .collect()
}

/// Whether `body` holds each of `parts`, in their order.
fn written_in_order(body: &str, parts: &[String]) -> bool {
    let places: Vec<Option<usize>> = parts.iter().map(|part| body.find(part.as_str())).collect();
    places.iter().all(Option::is_some) && places.windows(2).all(|pair| pair[0] < pair[1])
}

#[test]
fn the_judge_orders_by_likelihood_then_by_its_final_choice() {
    let (judged, sent) = judge(&texts(&[0.2, 0.9, 0.3, 0.5]), &reading("#0.3"));
    // By likelihood 1, 3, 2, 0; the final choice then puts 2 first.
    assert_eq!(places(&judged.unwrap()), [2, 1, 3, 0]);
    let sent = parsed(&sent);
    assert_eq!(sent.len(), 2, "one request to judge, one to choose");
    assert_eq!(sent[0]["model"], "clef");
    assert_eq!(
        sent[0]["questions"]["c3"],
        json!({ "type": "noul",
                "instructions": "Does passage [3] contain information that answers the user's question?" })
    );
    assert_eq!(
        sent[1]["questions"]["best"],
        json!({ "type": "choice", "instructions": "Which passage best answers the user's question?",
                "criteria": { "1": null, "2": null, "3": null, "4": null } })
    );
    assert!(
        sent[1]["state"]
            .as_str()
            .unwrap()
            .ends_with("[1] text #0.9\n[2] text #0.5\n[3] text #0.3\n[4] text #0.2"),
        "the final choice reads them as judged: {}",
        sent[1]["state"]
    );
}

#[test]
fn the_judge_reads_the_best_candidates_in_requests_of_a_few() {
    let scores: Vec<f64> = (0..60).map(|n| f64::from(n) / 100.0).collect();
    let (judged, raw) = judge(&texts(&scores), &reading("none"));
    let order = places(&judged.unwrap());
    // The first 50 by likelihood, highest first; the rest as they came.
    let read: Vec<usize> = (0..CANDIDATES).rev().collect();
    let mut head = order[..FINAL].to_vec();
    head.sort_unstable();
    let mut best = read[..FINAL].to_vec();
    best.sort_unstable();
    assert_eq!(head, best, "the final choice orders the best");
    assert_eq!(&order[FINAL..CANDIDATES], &read[FINAL..]);
    assert_eq!(&order[CANDIDATES..], (CANDIDATES..60).collect::<Vec<_>>());
    let sent = parsed(&raw);
    let sizes: Vec<usize> = sent
        .iter()
        .map(|body| body["questions"].as_object().unwrap().len())
        .collect();
    assert_eq!(
        sizes,
        [PER_REQUEST, PER_REQUEST, 1],
        "two of 25, then the choice"
    );
    // Written in the order asked, not sorted as a JSON map would sort them.
    let ids: Vec<String> = (1..=PER_REQUEST).map(|n| format!(r#""c{n}":"#)).collect();
    let options: Vec<String> = (1..=FINAL).map(|n| format!(r#""{n}":null"#)).collect();
    assert!(written_in_order(&raw[0], &ids), "{}", raw[0]);
    assert!(written_in_order(&raw[2], &options), "{}", raw[2]);
    assert!(
        sent[1]["state"]
            .as_str()
            .unwrap()
            .contains("[1] text #0.25")
    );
}

#[test]
fn one_passage_needs_no_choice_and_none_no_request() {
    let (judged, sent) = judge(&texts(&[0.4]), &reading("none"));
    assert_eq!(places(&judged.unwrap()), [0]);
    assert_eq!(sent.len(), 1);
    let (judged, sent) = judge(&[], &reading("none"));
    assert_eq!(judged.unwrap(), []);
    assert!(sent.is_empty());
}

#[test]
fn a_passage_is_read_cut_after_its_title() {
    let long = "x".repeat(READ_CHARS + 5);
    let passages = [
        Passage::new(Some("Tea"), "green"),
        Passage::new(None, &long),
    ];
    let reads = Flat::new("how?", &passages).reads().unwrap();
    assert_eq!(
        reads[0].state(),
        &format!(
            "User question: how?\n\nPassages:\n[1] (Tea) green\n[2] {}",
            "x".repeat(READ_CHARS)
        )
    );
}

#[test]
fn an_answer_that_is_not_one_fails() {
    let texts = texts(&[0.2, 0.9]);
    for answered in [
        "not json",
        r#"{"no":"answers"}"#,
        r#"{"answers":{"c1":{"noul":0.5}}}"#,
        r#"{"answers":{"c1":{"noul":0.5},"c2":{"noul":1.5}}}"#,
        r#"{"answers":{"c1":{"noul":0.5},"c2":{"noul":"high"}}}"#,
        r#"{"answers":{"c1":{"noul":0.5},"c2":{"noul":0.1},"c3":{"noul":0.1}}}"#,
    ] {
        let (judged, _) = judge(&texts, &|_| answered.to_owned());
        assert!(judged.is_err(), "{answered}: {judged:?}");
    }
    for choice in [
        r#"{"answers":{"best":{"probabilities":{"1":1.0}}}}"#,
        r#"{"answers":{"best":{"probabilities":{"1":0.0,"2":0.0}}}}"#,
        r#"{"answers":{"best":{"noul":0.5}}}"#,
    ] {
        let (judged, _) = judge(&texts, &|body: &Value| {
            if body["questions"].get("best").is_some() {
                choice.to_owned()
            } else {
                r#"{"answers":{"c1":{"noul":0.5},"c2":{"noul":0.1}}}"#.to_owned()
            }
        });
        assert!(judged.is_err(), "{choice}: {judged:?}");
    }
}

#[test]
fn a_choice_a_little_off_one_is_scaled_to_it() {
    let (judged, _) = judge(&texts(&[0.2, 0.9]), &|body: &Value| {
        if body["questions"].get("best").is_some() {
            r#"{"answers":{"best":{"probabilities":{"1":0.3,"2":0.6}}}}"#.to_owned()
        } else {
            r#"{"answers":{"c1":{"noul":0.2},"c2":{"noul":0.9}}}"#.to_owned()
        }
    });
    let judged = judged.unwrap();
    assert_eq!(places(&judged), [0, 1]);
    // 0.6 / 0.9 and 0.3 / 0.9 above 1.
    let scores: Vec<u32> = judged.iter().map(|judged| judged.score).collect();
    assert_eq!(scores, [27_962_026, 22_369_621]);
}

#[test]
fn scores_order_as_the_judge_did() {
    let (judged, _) = judge(&texts(&[0.2, 0.9, 0.3]), &reading("#0.3"));
    let scores: Vec<u32> = judged.unwrap().iter().map(|judged| judged.score).collect();
    // The choice's favourite at 1 + 0.9, the others at 1 + 0.05.
    assert_eq!(scores, [31_876_710, 17_616_076, 17_616_076]);
}

#[test]
fn past_the_choice_passages_score_how_likely_they_answer() {
    let halves: Vec<f64> = (0..55).map(|_| 0.5).collect();
    let (judged, _) = judge(&texts(&halves), &reading("#0.3"));
    let judged = judged.unwrap();
    assert_eq!(
        judged[FINAL].score,
        1 << 23,
        "read but not chosen: its likelihood"
    );
    assert_eq!(judged[CANDIDATES].score, 0, "not read");
}

#[test]
fn answers_to_fewer_requests_than_asked_fail() {
    let texts = texts(&[0.1; 30]);
    let passages: Vec<Passage<'_>> = texts.iter().map(|text| Passage::new(None, text)).collect();
    assert!(Flat::new("tea?", &passages).read(&[]).is_err());
}

#[test]
fn a_blend_keeps_the_search_where_the_judge_is_unsure() {
    let (judged, _) = judge(&texts(&[0.2, 0.9, 0.3]), &reading("#0.3"));
    let judged = judged.unwrap();
    let mixed = blended(&judged, 3);
    // The judge's favourite (the search's last) stays first; of the two it
    // scored alike, the search's first comes first.
    assert_eq!(places(&judged), [2, 1, 0]);
    assert_eq!(places(&mixed), [2, 0, 1]);
    // A quarter of the search's 1, 2/3 and 1/3, three quarters of half
    // the judged score.
    let scores: Vec<u32> = mixed.iter().map(|judged| judged.score).collect();
    assert_eq!(scores, [13_351_867, 10_800_332, 9_402_231]);
    assert!(blended(&judged, 0).is_empty(), "nothing given");
    assert_eq!(
        places(&blended(&judged, 2)),
        [0, 1],
        "a place past those given is left out"
    );
}
