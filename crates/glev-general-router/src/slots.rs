//! Deterministic, schema-conditioned slot extraction.
//!
//! Port of `glev/experiments/general_routing/slots.py`: the selected operation card's parameter
//! schema selects generic surface rules, values carry character spans, and missing/ambiguous
//! required values make the extraction incomplete (fail-closed).

use std::collections::BTreeMap;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::context::{OperationCard, ParameterSpec};
use crate::tokenize::char_offset;

const YEAR: &str = r"(?:19|20)\d{2}";
const ENGLISH_NUMBERS: &[(&str, i64)] = &[
    ("one", 1),
    ("two", 2),
    ("three", 3),
    ("four", 4),
    ("five", 5),
    ("six", 6),
];
const JAPANESE_NUMBERS: &[(&str, i64)] = &[
    ("一", 1),
    ("二", 2),
    ("三", 3),
    ("四", 4),
    ("五", 5),
    ("六", 6),
];
const ENGLISH_DECADE: &str = r"(?i)\b(?P<year>(?:19|20)\d{2})'?s\b";
const ENGLISH_SHORT_DECADE: &str = r"(?i)\b(?P<year>\d{2})'?s\b";
const GENRES: &[&str] = &[
    "romantic comedy",
    "science fiction",
    "sci-fi",
    "action",
    "adventure",
    "animation",
    "anime",
    "comedy",
    "crime",
    "documentary",
    "drama",
    "family",
    "fantasy",
    "horror",
    "musical",
    "mystery",
    "romance",
    "thriller",
    "war",
    "western",
    "noir",
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SlotLiteral {
    Int(i64),
    Text(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotValue {
    pub name: String,
    pub value: SlotLiteral,
    pub surface: String,
    pub start: usize,
    pub end: usize,
    pub rule: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotExtraction {
    pub operation: String,
    pub values: BTreeMap<String, SlotValue>,
    pub missing: Vec<String>,
    pub ambiguous: Vec<String>,
}

impl SlotExtraction {
    pub fn complete(&self) -> bool {
        self.missing.is_empty() && self.ambiguous.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Candidate {
    value: String,
    start: usize,
    end: usize,
    rule: &'static str,
}

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|error| panic!("invalid slot regex {pattern:?}: {error}"))
}

/// Full-width quote pairs that wrap a whole slot value, as Japanese titles usually are
/// (`『千と千尋の神隠し』`). Keep in step with `_QUOTE_PAIRS` in
/// `experiments/general_routing/slots.py`.
const QUOTE_PAIRS: &[(char, char)] = &[
    ('「', '」'),
    ('『', '』'),
    ('“', '”'),
    ('‘', '’'),
    ('（', '）'),
    ('【', '】'),
];

fn clean(text: &str) -> String {
    let trim = |value: &str| {
        value
            .trim()
            .trim_matches(|character: char| "'\"`.,;:!?()[]{}".contains(character))
            .trim()
            .to_owned()
    };
    let mut value = trim(text);
    // A pair is removed only when it wraps the whole value, so a quoted word inside a longer value
    // (`本文検索で「shard」`) keeps both of its brackets.
    while value.chars().count() >= 2 {
        let (Some(open), Some(close)) = (value.chars().next(), value.chars().next_back()) else {
            break;
        };
        let inner = &value[open.len_utf8()..value.len() - close.len_utf8()];
        if !QUOTE_PAIRS.contains(&(open, close)) || inner.contains(open) || inner.contains(close) {
            break;
        }
        value = trim(inner);
    }
    value
}

/// Japanese particles are not category values. The generic `X映画` / `X作品` surface can otherwise
/// pick the particle between two nouns (`...作品の映画` -> `の`).
fn is_particle(value: &str) -> bool {
    matches!(
        value,
        "の" | "を" | "が" | "は" | "に" | "で" | "と" | "や" | "へ" | "も"
    )
}

fn span(text: &str, matched: &regex::Match<'_>) -> (usize, usize) {
    (
        char_offset(text, matched.start()),
        char_offset(text, matched.end()),
    )
}

fn clean_span(text: &str, cleaned: &str, start: usize, end: usize) -> (usize, usize) {
    // Python cleans the value but keeps the regex match's start/end. Keep the same semantics.
    let _ = cleaned;
    (char_offset(text, start), char_offset(text, end))
}

fn has_digit(text: &str) -> bool {
    text.chars().any(|character| character.is_ascii_digit())
}

fn range_values(question: &str, parameters: &[ParameterSpec]) -> BTreeMap<String, SlotValue> {
    let names: Vec<&str> = parameters
        .iter()
        .map(|parameter| parameter.name.as_str())
        .collect();
    let patterns = [
        format!(r"(?i)(?P<a>{YEAR})\s*(?:-|–|—|to|through|〜|～|から)\s*(?P<b>{YEAR})"),
        format!(r"(?i)between\s+(?P<a>{YEAR})\s+and\s+(?P<b>{YEAR})"),
        format!(r"(?P<a>{YEAR})年\s*(?:から|〜|～)\s*(?P<b>{YEAR})年"),
        format!(r"(?i)from\s+(?P<a>{YEAR})\s+to\s+(?P<b>{YEAR})"),
    ];
    let mut values = BTreeMap::new();
    for pattern in &patterns {
        let compiled = regex(pattern);
        if let Some(captures) = compiled.captures(question) {
            let matched = captures.get(0).expect("whole match");
            let a: i64 = captures["a"].parse().expect("year");
            let b: i64 = captures["b"].parse().expect("year");
            let (low, high) = (a.min(b), a.max(b));
            let (start, end) = span(question, &matched);
            for (name, year) in [
                ("from", low),
                ("to", high),
                ("year_from", low),
                ("year_to", high),
            ] {
                if names.contains(&name) {
                    values.insert(
                        name.to_owned(),
                        SlotValue {
                            name: name.to_owned(),
                            value: SlotLiteral::Int(year),
                            surface: year.to_string(),
                            start,
                            end,
                            rule: "range".to_owned(),
                        },
                    );
                }
            }
            return values;
        }
    }
    let decade = regex(&format!(r"(?P<year>(?:{YEAR})|\d{{2}})年代"));
    if let Some(captures) = decade.captures(question) {
        let matched = captures.get(0).expect("whole match");
        let raw: i64 = captures["year"].parse().expect("year");
        let start_year = if raw < 100 {
            if raw < 30 { 2000 + raw } else { 1900 + raw }
        } else {
            raw
        };
        let (start, end) = span(question, &matched);
        for (name, year) in [
            ("year_from", start_year),
            ("year_to", start_year + 9),
            ("from", start_year),
            ("to", start_year + 9),
        ] {
            if names.contains(&name) {
                values.insert(
                    name.to_owned(),
                    SlotValue {
                        name: name.to_owned(),
                        value: SlotLiteral::Int(year),
                        surface: matched.as_str().to_owned(),
                        start,
                        end,
                        rule: "decade".to_owned(),
                    },
                );
            }
        }
        return values;
    }
    for (pattern, short) in [(ENGLISH_DECADE, false), (ENGLISH_SHORT_DECADE, true)] {
        let compiled = regex(pattern);
        if let Some(captures) = compiled.captures(question) {
            let matched = captures.get(0).expect("whole match");
            let raw = captures["year"].parse::<i64>().expect("decade");
            let start_year = if short {
                if raw < 30 { 2000 + raw } else { 1900 + raw }
            } else {
                raw
            };
            let (start, end) = span(question, &matched);
            for (name, year) in [
                ("year_from", start_year),
                ("year_to", start_year + 9),
                ("from", start_year),
                ("to", start_year + 9),
            ] {
                if names.contains(&name) {
                    values.insert(
                        name.to_owned(),
                        SlotValue {
                            name: name.to_owned(),
                            value: SlotLiteral::Int(year),
                            surface: matched.as_str().to_owned(),
                            start,
                            end,
                            rule: "decade".to_owned(),
                        },
                    );
                }
            }
            return values;
        }
    }
    let single_patterns = [
        format!(r"(?i)(?:released\s+)?(?:in|of)\s+(?P<year>{YEAR})"),
        format!(r"(?P<year>{YEAR})年"),
    ];
    for pattern in single_patterns {
        let compiled = regex(&pattern);
        if let Some(captures) = compiled.captures(question) {
            let matched = captures.get(0).expect("whole match");
            let year: i64 = captures["year"].parse().expect("year");
            let (start, end) = span(question, &matched);
            for (name, value) in [
                ("from", year),
                ("to", year),
                ("year_from", year),
                ("year_to", year),
            ] {
                if names.contains(&name) {
                    values.insert(
                        name.to_owned(),
                        SlotValue {
                            name: name.to_owned(),
                            value: SlotLiteral::Int(value),
                            surface: matched.as_str().to_owned(),
                            start,
                            end,
                            rule: "year".to_owned(),
                        },
                    );
                }
            }
            return values;
        }
    }
    let open_patterns = [
        (format!(r"(?P<year>{YEAR})年(?:以降|から)"), true),
        (format!(r"(?P<year>{YEAR})年(?:以前|まで)"), false),
        (
            format!(r"(?i)(?:after|since|from)\s+(?P<year>{YEAR})"),
            true,
        ),
        (
            format!(r"(?i)(?:before|until|prior to)\s+(?P<year>{YEAR})"),
            false,
        ),
    ];
    for (pattern, is_after) in &open_patterns {
        let compiled = regex(pattern);
        if let Some(captures) = compiled.captures(question) {
            let matched = captures.get(0).expect("whole match");
            let year: i64 = captures["year"].parse().expect("year");
            let (start, end) = span(question, &matched);
            let keys: &[(&str, i64)] = if *is_after {
                &[("year_from", year), ("from", year)]
            } else {
                &[("year_to", year), ("to", year)]
            };
            for (name, value) in keys {
                if names.contains(name) {
                    values.insert(
                        (*name).to_owned(),
                        SlotValue {
                            name: (*name).to_owned(),
                            value: SlotLiteral::Int(*value),
                            surface: matched.as_str().to_owned(),
                            start,
                            end,
                            rule: if *is_after { "open-start" } else { "open-end" }.to_owned(),
                        },
                    );
                }
            }
            return values;
        }
    }
    values
}

fn hops(question: &str, parameter: &ParameterSpec) -> Option<SlotValue> {
    let patterns = [
        r"(?i)(?:(?P<count>\d+)|(?P<word>one|two|three|four|five|six))\s*(?:hops?|steps?|levels?|layers?|段|ホップ|階層|回|以内)".to_owned(),
        r"(?i)(?:depth|deep|deeper|levels?)\s+(?P<word>one|two|three|four|five|six)|(?P<word2>one|two|three|four|five|six)\s+(?:levels?|layers?)".to_owned(),
        r"(?i)(?P<word>one|two|three|four|five|six)\s+(?:documents?\s+)?deep".to_owned(),
    ];
    for pattern in &patterns {
        let compiled = regex(pattern);
        if let Some(captures) = compiled.captures(question) {
            let matched = captures.get(0).expect("whole match");
            let count = if let Some(value) = captures.name("count") {
                value.as_str().parse::<i64>().expect("hop count")
            } else {
                let word = captures
                    .name("word")
                    .or_else(|| captures.name("word2"))
                    .expect("number word")
                    .as_str()
                    .to_lowercase();
                ENGLISH_NUMBERS
                    .iter()
                    .find(|(name, _)| *name == word)
                    .map(|(_, value)| *value)
                    .expect("known number word")
            };
            let (start, end) = span(question, &matched);
            return Some(SlotValue {
                name: parameter.name.clone(),
                value: SlotLiteral::Int(count),
                surface: matched.as_str().to_owned(),
                start,
                end,
                rule: "hops".to_owned(),
            });
        }
    }
    for (character, value) in JAPANESE_NUMBERS {
        if let Some(position) = question.find(character)
            && let Some(unit) = ["ホップ", "段", "回", "階層"]
                .iter()
                .find(|unit| question.contains(*unit))
        {
            let end = question.find(unit).expect("unit") + unit.len();
            let start_char = char_offset(question, position);
            let end_char = char_offset(question, end);
            return Some(SlotValue {
                name: parameter.name.clone(),
                value: SlotLiteral::Int(*value),
                surface: question[position..end].to_owned(),
                start: start_char,
                end: end_char,
                rule: "hops-ja".to_owned(),
            });
        }
    }
    None
}

fn category(question: &str) -> Vec<Candidate> {
    let patterns = [
        r"(?i)(?:in|of)\s+(?:the\s+)?(?P<value>[A-Za-z][A-Za-z-]*)\s*(?:category|genre)?",
        r"(?i)(?P<value>[A-Za-z][A-Za-z-]*)\s+(?:cases|films|movies|cities|papers|documents|products|genes|posts|projects|events)",
        r"(?i)(?P<value>[A-Za-z][A-Za-z-]*)\s*(?:映画|作品|事件|都市|街|判例|論文)",
        r"(?P<value>[^\s、。]+?)(?:事件|映画|作品|都市|街|判例|論文)",
    ];
    let forbidden = [
        "the", "a", "an", "this", "that", "these", "old", "new", "all", "need", "find", "list",
        "show", "which", "what", "who", "want",
    ];
    let mut results = Vec::new();
    for pattern in patterns {
        let compiled = regex(pattern);
        for captures in compiled.captures_iter(question) {
            let raw = captures.name("value").expect("value");
            let value = clean(raw.as_str());
            if forbidden.contains(&value.to_lowercase().as_str())
                || has_digit(&value)
                || is_particle(&value)
            {
                continue;
            }
            let (start, end) = clean_span(question, &value, raw.start(), raw.end());
            results.push(Candidate {
                value,
                start,
                end,
                rule: "category",
            });
        }
    }
    // Real recommender queries often use a bare genre ("1970s drama", "horror movies").
    // Keep the lexicon film-specific; the rule only runs for category/genre parameters.
    let genre_pattern = format!(r"(?i)\b(?:{})\b", GENRES.join("|"));
    let compiled = regex(&genre_pattern);
    for matched in compiled.find_iter(question) {
        let value = matched.as_str().to_lowercase();
        let (start, end) = (
            char_offset(question, matched.start()),
            char_offset(question, matched.end()),
        );
        results.push(Candidate {
            value,
            start,
            end,
            rule: "genre",
        });
    }
    results
}

fn team(question: &str) -> Vec<Candidate> {
    let patterns = [
        r"(?i)(?:accessible|available|readable|allowed)\s+to\s+(?P<value>[A-Za-z][^,.;!?]*)",
        r"(?i)(?P<value>[A-Za-z][^,.;!?]+?)\s+(?:can|may|could)\s+(?:read|access|view)",
        r"(?i)(?:can|may|could)\s+(?P<value>[A-Z][A-Za-z ]*?)\s+(?:read|access|view)",
        r"(?P<value>[^、。]+?)(?:が|は)?(?:読め|閲覧|アクセス)",
    ];
    let leading_the = regex(r"(?i)^(?:the\s+)");
    let trailing_court = regex(r"(?i)\s+court$");
    let mut results = Vec::new();
    for pattern in patterns {
        let compiled = regex(pattern);
        for captures in compiled.captures_iter(question) {
            let raw = captures.name("value").expect("value");
            let mut value = clean(raw.as_str());
            value = leading_the.replace(&value, "").to_string();
            if value.to_lowercase() != "supreme court" {
                value = trailing_court.replace(&value, "").to_string();
            }
            if !value.is_empty() {
                let (start, end) = clean_span(question, &value, raw.start(), raw.end());
                results.push(Candidate {
                    value,
                    start,
                    end,
                    rule: "team",
                });
            }
        }
    }
    results
}

fn topic(question: &str) -> Vec<Candidate> {
    let patterns = [
        r"(?i)(?:about|discussing|covering|on)\s+(?P<value>[^,;!?\n]+)",
        r"(?i)(?:which|what)\s+(?P<value>[A-Za-z][A-Za-z ]*?)\s+(?:decisions|cases|documents|films|cities|papers|works)\b",
        r"(?i)(?P<value>[A-Za-z][A-Za-z ]*?)\s+(?:decisions|cases|documents|films|cities|papers|works)\b",
        r"(?P<value>[^、。]+?)について",
        r"(?P<value>[^、。]+?)(?:を扱った|に関する|に触れた|が争点|を含む|を検索)",
        r"本文に(?P<value>[^、。]+?)を",
    ];
    let leading_question = regex(r"(?i)^(?:which|what|the|a|an)\s+");
    let stop =
        regex(r"(?i)\s+(?:are|is|can|may|decided|accessible|available|about|through|within)\b");
    let forbidden = [
        "which",
        "what",
        "cases",
        "cities",
        "documents",
        "films",
        "papers",
        "works",
        "projects",
    ];
    let mut results = Vec::new();
    for pattern in patterns {
        let compiled = regex(pattern);
        for captures in compiled.captures_iter(question) {
            let raw = captures.name("value").expect("value");
            let mut value = clean(raw.as_str());
            value = leading_question.replace(&value, "").to_string();
            value = stop.splitn(&value, 2).next().unwrap_or("").to_owned();
            value = clean(&value);
            if !value.is_empty() && !forbidden.contains(&value.to_lowercase().as_str()) {
                let (start, end) = clean_span(question, &value, raw.start(), raw.end());
                results.push(Candidate {
                    value,
                    start,
                    end,
                    rule: "topic",
                });
            }
        }
    }
    results
}

fn start(question: &str) -> Vec<Candidate> {
    let patterns = [
        r"(?i)(?:downstream of|upstream of|reachable from|starting (?:from|at)|beginning at|beyond|above|from)\s+(?P<value>[^,;!?\n]+)",
        r"(?P<value>[^、。]+?)(?:から|を起点に|を出発点に)",
        r"(?P<value>[^、。]+?)\s*の(?:引用|参考文献|リンク|上流|下流)",
        r"(?P<value>[^、。]+?)\s*(?:へ|に)(?:繋がる|到達する|関連する)",
    ];
    let stop = regex(r"(?i)\s+(?:via|through|within|for|at most|up to)\b");
    let mut results = Vec::new();
    for pattern in patterns {
        let compiled = regex(pattern);
        for captures in compiled.captures_iter(question) {
            let raw = captures.name("value").expect("value");
            let mut value = clean(raw.as_str());
            value = stop.splitn(&value, 2).next().unwrap_or("").to_owned();
            value = clean(&value);
            if !value.is_empty() {
                let (start, end) = clean_span(question, &value, raw.start(), raw.end());
                results.push(Candidate {
                    value,
                    start,
                    end,
                    rule: "start",
                });
            }
        }
    }
    results
}

fn from_to(question: &str) -> Vec<(String, String, usize, usize)> {
    let patterns = [
        r"(?i)from\s+(?P<start>[^,;!?\n]+?)\s+to\s+(?P<end>[^,;!?\n]+)",
        r"(?i)between\s+(?P<start>[^,;!?\n]+?)\s+and\s+(?P<end>[^,;!?\n]+)",
        r"(?i)(?:connect|join(?:ing|s|ed)?|link(?:ing|s|ed)?)\s+(?P<start>[^,;!?\n]+?)\s+(?:to|and|with)\s+(?P<end>[^,;!?\n]+)",
        r"(?P<start>[^、。\s]+(?:\s+[^、。\s]+)*?)\s*と\s*(?P<end>[^、。\s]+(?:\s+[^、。\s]+)*)",
    ];
    let stop_end = regex(r"(?i)\s+(?:with|and|for|via|through)\b");
    for pattern in patterns {
        let compiled = regex(pattern);
        if let Some(captures) = compiled.captures(question) {
            let start_match = captures.name("start").expect("start");
            let end_match = captures.name("end").expect("end");
            let start_value = clean(start_match.as_str());
            let end_value = clean(end_match.as_str());
            let end_value = stop_end
                .splitn(&end_value, 2)
                .next()
                .unwrap_or("")
                .to_owned();
            return vec![(
                start_value,
                clean(&end_value),
                char_offset(question, start_match.start()),
                char_offset(question, end_match.end()),
            )];
        }
    }
    Vec::new()
}

fn anchor(question: &str) -> Vec<Candidate> {
    let patterns = [
        r"(?i)(?:fan of|recommend(?:ation)?s? (?:for|to) a fan of)\s+(?P<value>[^,;!?\n]+)",
        r"(?i)(?:similar to|close to|like|same vein as|same as|in the vein of|analogue of|analogous to|resembles?)\s+(?P<value>[^,;!?\n]+)",
        r"(?P<value>[^、。]+?)(?:と同じ|と同一)(?:雑誌|掲載誌|出版社|magazine|imprint)",
        r"(?P<value>[^、。]+?)(?:に似|と似|に近い|みたい|っぽい)",
        r"(?P<value>[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)*)\s+(?:has|have)\s+a\s+similar",
    ];
    let proper = regex(r"\b([A-Z][A-Za-z.'-]+(?:\s+(?:v\.?|van|de|von|[A-Z][A-Za-z.'-]+))*)");
    let pronouns = ["it", "this", "that", "these", "those", "作品", "もの"];
    let mut results = Vec::new();
    for pattern in patterns {
        let compiled = regex(pattern);
        for captures in compiled.captures_iter(question) {
            let raw = captures.name("value").expect("value");
            let value = clean(raw.as_str());
            if pronouns.contains(&value.to_lowercase().as_str()) {
                if let Some(captures) = proper.captures(question) {
                    let matched = captures.get(1).expect("proper noun");
                    results.push(Candidate {
                        value: clean(matched.as_str()),
                        start: char_offset(question, matched.start()),
                        end: char_offset(question, matched.end()),
                        rule: "anchor-pronoun",
                    });
                }
            } else if !value.is_empty() {
                let (start, end) = clean_span(question, &value, raw.start(), raw.end());
                results.push(Candidate {
                    value,
                    start,
                    end,
                    rule: "anchor",
                });
            }
        }
    }
    results
}

fn string_patterns(question: &str, name: &str) -> Vec<Candidate> {
    match name {
        "category" | "genre" => return category(question),
        "team" => return team(question),
        "topic" => return topic(question),
        "start" => return start(question),
        "anchor" => return anchor(question),
        _ => {}
    }
    let patterns: &[&str] = match name {
        "left" => &[
            r"both\s+(?P<value>[^,;!?\n]+?)\s+and\s+",
            r"link(?:s|ed|ing)?\s+(?P<value>[^,;!?\n]+?)\s+and\s+",
            r"(?P<value>[^,;!?\n]+?)\s+and\s+",
        ],
        "right" => &[
            r"both\s+[^,;!?\n]+?\s+and\s+(?P<value>[^,;!?\n]+)",
            r"link(?:s|ed|ing)?\s+[^,;!?\n]+?\s+and\s+(?P<value>[^,;!?\n]+)",
            r"(?P<value>[^,;!?\n]+)$",
        ],
        "a" => &[
            r"both\s+(?P<value>[^,;!?\n]+?)\s+and\s+",
            r"link(?:s|ed|ing)?\s+(?P<value>[^,;!?\n]+?)\s+and\s+",
        ],
        "b" => &[
            r"both\s+[^,;!?\n]+?\s+and\s+(?P<value>[^,;!?\n]+)",
            r"link(?:s|ed|ing)?\s+[^,;!?\n]+?\s+and\s+(?P<value>[^,;!?\n]+)",
        ],
        "query" | "text" => &[
            r#"['"](?P<value>[^'"]+)['"]"#,
            r"(?i)(?:looking for|search(?:ing)? for)\s+(?P<value>.+?)\s+(?:movies?|films?|works?|documents?)$",
            r"(?i)(?:about|with|featuring|involving|set in|mention(?:s|ing)?|discussing|covering|deal(?:s|ing)? with)\s+(?P<value>[^,;!?\n]+)",
            r"(?P<value>[^、。]+?)(?:が出てくる|が登場する|について|を検索|を含む)",
        ],
        _ => &[],
    };
    let rule = match name {
        "left" => "left",
        "right" => "right",
        "a" => "a",
        "b" => "b",
        "query" => "query",
        "text" => "text",
        _ => "value",
    };
    let mut results = Vec::new();
    for pattern in patterns {
        let compiled = regex(pattern);
        for captures in compiled.captures_iter(question) {
            let raw = captures.name("value").expect("value");
            let value = clean(raw.as_str());
            if !value.is_empty() {
                let (start, end) = clean_span(question, &value, raw.start(), raw.end());
                results.push(Candidate {
                    value,
                    start,
                    end,
                    rule,
                });
            }
        }
    }
    results
}

/// Extract typed parameters for one selected operation card.
pub fn extract_slots(question: &str, card: &OperationCard) -> SlotExtraction {
    let names: Vec<&str> = card
        .parameters
        .iter()
        .map(|parameter| parameter.name.as_str())
        .collect();
    let mut values: BTreeMap<String, SlotValue> = BTreeMap::new();
    let numeric_from_to = card
        .parameters
        .iter()
        .filter(|parameter| parameter.name == "from" || parameter.name == "to")
        .all(|parameter| parameter.parameter_type == "int");
    if names.contains(&"year_from")
        || names.contains(&"year_to")
        || (names.contains(&"from") && names.contains(&"to") && numeric_from_to)
    {
        values.extend(range_values(question, &card.parameters));
    }
    let string_from_to = names.contains(&"from")
        && names.contains(&"to")
        && card
            .parameters
            .iter()
            .filter(|parameter| parameter.name == "from" || parameter.name == "to")
            .all(|parameter| {
                parameter.parameter_type == "string" || parameter.parameter_type == "any"
            });
    if string_from_to
        && let Some((start_value, end_value, start, end)) = from_to(question).into_iter().next()
    {
        for (name, value) in [("from", start_value), ("to", end_value)] {
            values.insert(
                name.to_owned(),
                SlotValue {
                    name: name.to_owned(),
                    value: SlotLiteral::Text(value.clone()),
                    surface: value,
                    start,
                    end,
                    rule: "from-to".to_owned(),
                },
            );
        }
    }
    for parameter in &card.parameters {
        if values.contains_key(&parameter.name) {
            continue;
        }
        if (parameter.name == "hops" || parameter.name == "depth")
            && parameter.parameter_type == "int"
        {
            if let Some(value) = hops(question, parameter) {
                values.insert(parameter.name.clone(), value);
            }
            continue;
        }
        if parameter.parameter_type != "string" && parameter.parameter_type != "any" {
            continue;
        }
        let candidates = string_patterns(question, &parameter.name);
        if candidates.is_empty() {
            continue;
        }
        let normalized: std::collections::HashSet<String> = candidates
            .iter()
            .map(|candidate| clean(&candidate.value).to_lowercase())
            .collect();
        let shortest = candidates
            .iter()
            .min_by_key(|candidate| clean(&candidate.value).len())
            .expect("candidates");
        let shortest_value = clean(&shortest.value).to_lowercase();
        let contained = candidates.iter().all(|candidate| {
            clean(&candidate.value)
                .to_lowercase()
                .contains(&shortest_value)
        });
        let rule = if normalized.len() == 1 || contained {
            shortest.rule.to_owned()
        } else {
            format!("{}-ambiguous", shortest.rule)
        };
        values.insert(
            parameter.name.clone(),
            SlotValue {
                name: parameter.name.clone(),
                value: SlotLiteral::Text(clean(&shortest.value)),
                surface: clean(&shortest.value),
                start: shortest.start,
                end: shortest.end,
                rule,
            },
        );
    }
    let missing = card
        .parameters
        .iter()
        .filter(|parameter| parameter.required && !values.contains_key(&parameter.name))
        .map(|parameter| parameter.name.clone())
        .collect();
    let ambiguous = values
        .iter()
        .filter(|(_, value)| value.rule.ends_with("-ambiguous"))
        .map(|(name, _)| name.clone())
        .collect();
    SlotExtraction {
        operation: card.id.clone(),
        values,
        missing,
        ambiguous,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{OperationCard, ParameterSpec};

    fn card(parameters: &[(&str, &str)]) -> OperationCard {
        OperationCard {
            id: "op".into(),
            description: String::new(),
            parameters: parameters
                .iter()
                .map(|(name, kind)| ParameterSpec {
                    name: (*name).to_owned(),
                    parameter_type: (*kind).to_owned(),
                    required: true,
                })
                .collect(),
            result: Vec::new(),
        }
    }

    #[test]
    fn english_decades_extract_a_closed_range() {
        for (question, start) in [
            ("1970s drama", 1970),
            ("in the 90s", 1990),
            ("2000s comedy", 2000),
        ] {
            let extraction = extract_slots(question, &card(&[("from", "int"), ("to", "int")]));
            assert_eq!(extraction.values["from"].value, SlotLiteral::Int(start));
            assert_eq!(extraction.values["to"].value, SlotLiteral::Int(start + 9));
        }
    }

    #[test]
    fn anchor_in_japanese_quote_brackets_drops_the_brackets() {
        for (question, expected) in [
            (
                "『千と千尋の神隠し』に似ていて、2000年以降で、宮崎駿以外の作品",
                "千と千尋の神隠し",
            ),
            ("「千と千尋の神隠し」に似た映画", "千と千尋の神隠し"),
            ("“Spirited Away”に似た映画", "Spirited Away"),
        ] {
            let extraction = extract_slots(question, &card(&[("anchor", "string")]));
            assert_eq!(
                extraction.values["anchor"].value,
                SlotLiteral::Text(expected.into()),
                "{question:?}"
            );
        }
    }

    #[test]
    fn clean_keeps_brackets_that_do_not_wrap_the_whole_value() {
        assert_eq!(clean("本文検索で「shard」"), "本文検索で「shard」");
        assert_eq!(
            clean("「キーワード検索」で本文に graph"),
            "「キーワード検索」で本文に graph"
        );
        assert_eq!(clean("「A」と「B」"), "「A」と「B」");
        assert_eq!(clean("『「入れ子」』"), "入れ子");
    }

    #[test]
    fn same_magazine_anchor_extracts() {
        let extraction = extract_slots(
            "ドラゴンボールZ この世で一番強いヤツと同じ雑誌の作品",
            &card(&[("anchor", "string")]),
        );
        assert_eq!(
            extraction.values["anchor"].value,
            SlotLiteral::Text("ドラゴンボールZ この世で一番強いヤツ".into())
        );
        assert_eq!(extraction.values["anchor"].rule, "anchor");
    }

    #[test]
    fn japanese_short_decades_extract_a_closed_range() {
        for (question, start) in [
            ("90年代のSF映画", 1990),
            ("00年代のコメディ映画", 2000),
            ("10年代のホラー映画", 2010),
        ] {
            let extraction = extract_slots(question, &card(&[("from", "int"), ("to", "int")]));
            assert_eq!(extraction.values["from"].value, SlotLiteral::Int(start));
            assert_eq!(extraction.values["to"].value, SlotLiteral::Int(start + 9));
        }
    }

    #[test]
    fn japanese_category_extraction_ignores_particles() {
        let extraction = extract_slots(
            "1990年代のジャンプ作品の映画を見せて",
            &card(&[("from", "int"), ("to", "int"), ("genre", "string")]),
        );
        assert_eq!(extraction.values["from"].value, SlotLiteral::Int(1990));
        assert_eq!(extraction.values["to"].value, SlotLiteral::Int(1999));
        assert!(
            !extraction.values.contains_key("genre"),
            "a particle must not become a category value"
        );
    }

    #[test]
    fn bare_genres_and_fan_anchors_extract() {
        let genre = extract_slots("1970s drama", &card(&[("genre", "string")]));
        assert_eq!(
            genre.values["genre"].value,
            SlotLiteral::Text("drama".into())
        );
        let anchor = extract_slots(
            "what would you recommend to a fan of big lebowski",
            &card(&[("anchor", "string")]),
        );
        assert_eq!(
            anchor.values["anchor"].value,
            SlotLiteral::Text("big lebowski".into())
        );
    }
}
