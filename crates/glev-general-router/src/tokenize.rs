//! Tokenization shared by the feature model and the out-of-scope rule.

use std::collections::HashSet;
use std::sync::OnceLock;

use regex::Regex;

pub const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "between", "both", "by", "can", "do", "does", "for",
    "from", "in", "is", "it", "me", "of", "on", "or", "that", "the", "their", "to", "which", "who",
    "with", "within", "appear", "find", "list", "show", "tell",
];

fn token_regex() -> &'static Regex {
    static TOKEN: OnceLock<Regex> = OnceLock::new();
    TOKEN.get_or_init(|| {
        Regex::new(r"[a-z0-9]+|[\u{3040}-\u{30ff}\u{3400}-\u{9fff}]").expect("token regex")
    })
}

/// Lower-cased word/character tokens with the benchmark stopword list removed.
pub fn tokens(text: &str) -> Vec<String> {
    let lowered = text.to_lowercase();
    token_regex()
        .find_iter(&lowered)
        .map(|found| found.as_str().to_owned())
        .filter(|token| !STOPWORDS.contains(&token.as_str()))
        .collect()
}

pub fn token_set(text: &str) -> HashSet<String> {
    tokens(text).into_iter().collect()
}

/// Character offset for a byte offset, matching Python string indices.
pub fn char_offset(text: &str, byte_offset: usize) -> usize {
    text[..byte_offset].chars().count()
}
