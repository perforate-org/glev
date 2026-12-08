//! Prints the signals an abstain model could read, one JSON line per input line.
//!
//! ```text
//! cargo run --release -p glev-student --example abstain_features < rows.jsonl > features.jsonl
//! ```
//!
//! Each input line holds `question` and `context` (a `RoutingContext`); every other field is
//! copied to the output. The signals come from the shipped route (`frozen_hybrid`): the frozen
//! router's confidence, the student's distribution, the static embedding's cosines with the
//! cards and the none card, the rule, and whether the chosen card's parameters can be filled
//! from the question. Used by `experiments/student_eval/abstain_head.py`.

use std::io::{BufRead, Write};

use glev_general_router::oos::cue_score;
use glev_general_router::{RoutingContext, extract_slots, frozen_router, rule_abstain};
use glev_student::hybrid::NONE_CARD_TEXT;
use glev_student::model::card_text;
use glev_student::{frozen_hybrid, frozen_student};
use serde_json::{Map, Value, json};

fn sorted_desc(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(|left, right| right.total_cmp(left));
    values
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let hybrid = frozen_hybrid()?;
    let student = frozen_student()?;
    let router = frozen_router()?;
    let embedding = glev_embed::frozen_embedding()?;
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let mut row: Map<String, Value> = serde_json::from_str(&line)?;
        let question = row
            .get("question")
            .and_then(Value::as_str)
            .ok_or("row without question")?
            .to_owned();
        let context: RoutingContext =
            serde_json::from_value(row.remove("context").ok_or("row without context")?)?;
        let (routed, none_wins) = hybrid.route(&question, &context);
        let chosen = routed
            .iter()
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(id, _)| id.clone())
            .unwrap_or_default();
        let confidence = sorted_desc(routed.iter().map(|(_, p)| *p).collect());
        let frozen = sorted_desc(
            router
                .probabilities(&question, &context)
                .into_iter()
                .map(|(_, p)| p)
                .collect(),
        );
        let student_p = sorted_desc(
            student
                .probabilities(&question, &context)
                .into_iter()
                .map(|(_, p)| p)
                .collect(),
        );
        let mut texts: Vec<String> = context.operations.iter().map(card_text).collect();
        texts.push(NONE_CARD_TEXT.to_owned());
        let mut cosines = embedding.cosines(&question, texts.iter().map(String::as_str));
        let none = cosines.pop().unwrap_or(0.0);
        let cards = sorted_desc(cosines);
        let missing: Vec<(String, usize, usize)> = context
            .operations
            .iter()
            .map(|card| {
                let required = card.parameters.iter().filter(|p| p.required).count();
                (
                    card.id.clone(),
                    extract_slots(&question, card).missing.len(),
                    required,
                )
            })
            .collect();
        let chosen_missing = missing
            .iter()
            .find(|(id, _, _)| *id == chosen)
            .map_or((0, 0), |(_, m, r)| (*m, *r));
        let any_complete = missing.iter().any(|(_, m, _)| *m == 0);
        let (cue, hits) = cue_score(&question);
        let at = |values: &[f64], index: usize| values.get(index).copied().unwrap_or(0.0);
        row.insert(
            "features".to_owned(),
            json!({
                "confidence": at(&confidence, 0),
                "frozen_top": at(&frozen, 0),
                "frozen_second": at(&frozen, 1),
                "student_top": at(&student_p, 0),
                "student_second": at(&student_p, 1),
                "card_cos_top": at(&cards, 0),
                "card_cos_second": at(&cards, 1),
                "none_cos": none,
                "none_wins": none_wins,
                "rule": rule_abstain(&question),
                "cue_score": cue,
                "cue_hits": hits,
                "chosen": chosen,
                "chosen_missing": chosen_missing.0,
                "chosen_required": chosen_missing.1,
                "any_complete": any_complete,
                "cards": context.operations.len(),
                "chars": question.chars().count(),
            }),
        );
        writeln!(out, "{}", Value::Object(row))?;
    }
    Ok(())
}
