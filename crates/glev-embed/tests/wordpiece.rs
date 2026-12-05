//! The hand-written WordPiece against the Hugging Face `tokenizers` ids
//! (`experiments/static_embed/wordpiece_fixture.py`), and the shipped artifact against its
//! provenance.

use glev_embed::frozen_embedding;
use glev_general_router::RoutingContext;
use serde_json::Value;
use sha2::{Digest, Sha256};

const SUITES: [&str; 2] = [
    include_str!("../../glev-general-router/tests/fixtures/cases.jsonl"),
    include_str!("../../glev-eval/suites/blind-v1.jsonl"),
];

fn expected() -> Value {
    serde_json::from_str(include_str!("fixtures/wordpiece-ids.json")).expect("fixture")
}

fn ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("ids")
        .iter()
        .map(|id| id.as_u64().expect("id") as u32)
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Questions in file order, then distinct card texts in first-seen order (the fixture's order).
fn texts() -> (Vec<String>, Vec<String>) {
    let mut questions = Vec::new();
    let mut cards = Vec::<String>::new();
    for suite in SUITES {
        for line in suite.lines().filter(|line| !line.trim().is_empty()) {
            let case: Value = serde_json::from_str(line).expect("case");
            questions.push(case["question"].as_str().expect("question").to_owned());
            let context: RoutingContext =
                serde_json::from_value(case["context"].clone()).expect("context");
            for card in &context.operations {
                let text = RoutingContext::operation_text(card);
                if !cards.contains(&text) {
                    cards.push(text);
                }
            }
        }
    }
    (questions, cards)
}

#[test]
fn ids_match_hugging_face_tokenizers() {
    let expected = expected();
    let embedding = frozen_embedding().expect("embedding");
    assert_eq!(
        expected["tokenizer_sha256"].as_str(),
        Some(hex(embedding.tokenizer_sha256()).as_str())
    );
    let tokenizer = embedding.tokenizer();
    let (questions, cards) = texts();
    for (kind, texts) in [("questions", questions), ("cards", cards)] {
        let wanted = expected[kind].as_array().expect(kind);
        assert_eq!(wanted.len(), texts.len(), "{kind}");
        for (text, wanted) in texts.iter().zip(wanted) {
            assert_eq!(tokenizer.ids(text), ids(wanted), "{text}");
        }
    }
    for case in expected["edge"].as_array().expect("edge") {
        let text = case[0].as_str().expect("text");
        assert_eq!(tokenizer.ids(text), ids(&case[1]), "{text:?}");
    }
}

#[test]
fn the_shipped_embedding_matches_its_provenance() {
    let manifest: Value =
        serde_json::from_str(include_str!("../artifacts/mrl128-v4.json")).expect("manifest");
    let digest = hex(&Sha256::digest(include_bytes!(
        "../artifacts/mrl128-v4.bin"
    )));
    assert_eq!(
        manifest["artifact"]["sha256"].as_str(),
        Some(digest.as_str())
    );
    let embedding = frozen_embedding().expect("embedding");
    let artifact = &manifest["artifact"];
    assert_eq!(
        artifact["model_version"].as_u64(),
        Some(u64::from(embedding.model_version()))
    );
    assert_eq!(artifact["dim"].as_u64(), Some(embedding.dim() as u64));
    assert_eq!(artifact["rows"].as_u64(), Some(embedding.rows() as u64));
    assert_eq!(
        artifact["vocab"].as_u64(),
        Some(embedding.tokenizer().vocab_len() as u64)
    );
    assert_eq!(
        artifact["weight"].as_f64(),
        Some(f64::from(embedding.weight()))
    );
    assert_eq!(
        manifest["source"]["tokenizer_sha256"].as_str(),
        Some(hex(embedding.tokenizer_sha256()).as_str())
    );
}

#[test]
fn card_vectors_are_cached_by_text() {
    let embedding = frozen_embedding().expect("embedding");
    let text = "cache_probe. A card used only by this test. Parameters: x:string.";
    let first = embedding.card_vector(text);
    let cached = embedding.cached_cards();
    let second = embedding.card_vector(text);
    assert!(std::sync::Arc::ptr_eq(&first, &second));
    assert!(embedding.cached_cards() <= cached.max(1));
    let norm: f64 = first.iter().map(|value| value * value).sum();
    assert!((norm - 1.0).abs() < 1e-9);
    assert_eq!(embedding.vector("😀").iter().copied().sum::<f64>(), 0.0);
}
