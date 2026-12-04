//! Named features for the schema/catalog-conditioned operation reranker.
//!
//! This is a line-for-line port of `glev/experiments/general_routing/features.py`. Cues are keyed by
//! generic operation shape and parameter contract, never by a generated domain or operation id.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;

use crate::context::{OperationCard, RoutingContext};
use crate::tokenize::{token_set, tokens};

pub const FEATURE_NAMES: &[&str] = &[
    "bias",
    "lexical",
    "description_overlap",
    "id_overlap",
    "question_len",
    "numeric_cue",
    "year_cue",
    "decade_cue",
    "range_cue",
    "schema_label_overlap",
    "parameter_name_overlap",
    "parameter_cue_coverage",
    "parameter_cue_count",
    "ja_parameter_cue_coverage",
    "has_year_parameter",
    "year_interaction",
    "shape_match_similar",
    "shape_match_shared",
    "shape_match_reach",
    "shape_match_access",
    "shape_match_search",
    "shape_match_filter",
    "shape_match_path",
    "parameter_match_range",
    "parameter_match_text",
    "parameter_match_anchor",
    "parameter_match_path",
    "parameter_match_reach",
    "parameter_match_access",
];

const SHAPES: &[&str] = &[
    "similar", "shared", "reach", "access", "search", "filter", "path",
];

const PARAMETER_MATCH_ORDER: &[&str] = &["range", "text", "anchor", "path", "reach", "access"];

const RANGE_WORDS: &[&str] = &[
    "between",
    "from",
    "through",
    "since",
    "after",
    "before",
    "released",
    "recent",
    "old",
    "new",
    "年",
    "年代",
    "以降",
    "以前",
    "から",
    "まで",
    "〜",
    "～",
    "最近",
    "古い",
    "新しい",
];

fn parameter_cues(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "year_from" => &[
            "between", "from", "through", "since", "after", "before", "released", "year",
        ],
        "year_to" => &["between", "to", "through", "before", "year"],
        "category" | "genre" => &["category", "genre", "type", "kind", "in"],
        "text" => &[
            "about",
            "mention",
            "mentions",
            "description",
            "talk",
            "search",
            "keyword",
            "show",
        ],
        "anchor" => &["similar", "resemble", "like", "close", "similarity"],
        "query" => &[
            "search", "about", "mention", "text", "keyword", "similar", "read", "access",
        ],
        "left" | "right" | "a" | "b" => &["both", "common", "shared", "link", "and"],
        "from" => &[
            "between", "from", "through", "since", "after", "before", "year", "path", "shortest",
        ],
        "to" => &[
            "between", "to", "through", "before", "year", "path", "shortest",
        ],
        "start" => &[
            "starting",
            "from",
            "reachable",
            "reach",
            "follow",
            "downstream",
            "via",
            "citation",
        ],
        "hops" => &[
            "hops", "hop", "depth", "steps", "within", "levels", "layers",
        ],
        "depth" => &["depth", "levels", "layers", "hops", "steps"],
        "topic" => &["about", "on", "topic", "mention"],
        "team" => &["team", "read", "readable", "accessible", "can"],
        _ => return None,
    })
}

fn ja_parameter_cues(name: &str) -> &'static [&'static str] {
    match name {
        "year_from" => &[
            "年",
            "年代",
            "以降",
            "以前",
            "から",
            "〜",
            "～",
            "最近",
            "古い",
            "新しい",
        ],
        "year_to" => &["年", "年代", "まで", "以前", "〜", "～"],
        "category" | "genre" => &["ジャンル", "カテゴリ", "種類"],
        "text" => &[
            "検索",
            "本文",
            "全文",
            "含む",
            "書か",
            "話題",
            "について",
            "触れ",
            "出てくる",
            "舞台",
        ],
        "query" => &[
            "検索",
            "本文",
            "全文",
            "含む",
            "書か",
            "話題",
            "について",
            "触れ",
            "似",
            "読め",
        ],
        "anchor" => &["似", "近い", "雰囲気", "同様", "っぽ", "みたい"],
        "left" | "right" | "a" | "b" => &["両方", "共通", "どちらも", "関わ", "一緒"],
        "from" => &["から", "起点", "間", "最短", "道筋"],
        "to" => &["まで", "間", "最短", "道筋"],
        "start" => &["から", "起点", "到達", "たど", "引用", "参考文献", "リンク"],
        "hops" => &["ホップ", "段", "回", "以内", "階層", "レベル", "深さ"],
        "depth" => &["階層", "レベル", "深さ", "段"],
        "topic" => &["について", "話題", "関する", "触れ"],
        "team" => &["チーム", "読め", "閲覧", "アクセス", "メンバー"],
        _ => &[],
    }
}

fn shape_cues(name: &str) -> &'static [&'static str] {
    match name {
        "similar" => &["similar", "resemble", "like", "close", "analogue", "vein"],
        "shared" => &["both", "common", "shared", "link", "two", "connect"],
        "reach" => &[
            "reach",
            "reachable",
            "path",
            "hop",
            "depth",
            "downstream",
            "follow",
            "chain",
            "citation",
            "references",
            "levels",
            "layers",
            "shortest",
        ],
        "access" => &[
            "read",
            "readable",
            "access",
            "accessible",
            "team",
            "member",
            "allowed",
        ],
        "search" => &[
            "search",
            "text",
            "mention",
            "description",
            "about",
            "talk",
            "keyword",
            "full-text",
        ],
        "filter" => &[
            "year",
            "category",
            "genre",
            "range",
            "filter",
            "released",
            "decade",
            "recent",
            "old",
            "new",
            "action",
            "adventure",
            "animation",
            "anime",
            "comedy",
            "comedies",
            "crime",
            "documentary",
            "documentaries",
            "drama",
            "dramas",
            "family",
            "fantasy",
            "horror",
            "musical",
            "mystery",
            "romance",
            "romantic",
            "sci-fi",
            "science",
            "fiction",
            "thriller",
            "thrillers",
            "war",
            "western",
            "noir",
        ],
        "path" => &["shortest", "path", "between", "chain", "minimum", "connect"],
        _ => &[],
    }
}

fn question_cues(name: &str) -> &'static [&'static str] {
    match name {
        "similar" => &[
            "similar", "resemble", "like", "close", "analogue", "vein", "feel",
        ],
        "shared" => &[
            "both", "common", "shared", "link", "and", "cast", "appear", "together",
        ],
        "reach" => &[
            "reach",
            "reaches",
            "reachable",
            "path",
            "hop",
            "hops",
            "depth",
            "downstream",
            "via",
            "through",
            "within",
            "above",
            "edges",
            "from",
            "citation",
            "citations",
            "references",
            "chain",
            "levels",
            "layers",
            "follow",
            "trace",
            "series",
            "sequel",
        ],
        "access" => &[
            "read",
            "readable",
            "accessible",
            "team",
            "can",
            "available",
            "allowed",
            "permission",
        ],
        "search" => &[
            "about",
            "mention",
            "mentions",
            "description",
            "talk",
            "search",
            "keyword",
            "show",
            "discussing",
            "covers",
            "whose",
            "plot",
            "story",
            "setting",
            "set",
            "explosions",
            "effects",
            "twist",
            "ending",
            "theme",
            "themes",
            "symbolism",
            "symbolic",
            "metaphor",
            "esoteric",
        ],
        "filter" => &[
            "between",
            "from",
            "through",
            "released",
            "year",
            "category",
            "genre",
            "in",
            "recent",
            "old",
            "new",
            "decade",
            "period",
            "action",
            "adventure",
            "animation",
            "anime",
            "comedy",
            "comedies",
            "crime",
            "documentary",
            "documentaries",
            "drama",
            "dramas",
            "family",
            "fantasy",
            "horror",
            "musical",
            "mystery",
            "romance",
            "romantic",
            "sci-fi",
            "science",
            "fiction",
            "thriller",
            "thrillers",
            "war",
            "western",
            "noir",
        ],
        "path" => &["shortest", "minimum", "between", "connect"],
        _ => &[],
    }
}

fn ja_shape_cues(name: &str) -> &'static [&'static str] {
    match name {
        "similar" => &["似", "近い", "雰囲気", "同様", "っぽ", "みたい", "ような"],
        "shared" => &[
            "両方",
            "共通",
            "どちらも",
            "関わ",
            "一緒",
            "共演",
            "つながり",
        ],
        "reach" => &[
            "到達",
            "たど",
            "ホップ",
            "段",
            "回",
            "経由",
            "引用",
            "参考文献",
            "リンク",
            "階層",
            "レベル",
            "深さ",
            "先",
            "続編",
            "シリーズ",
            "順番",
            "出発点",
        ],
        "access" => &[
            "読め",
            "閲覧",
            "アクセス",
            "メンバー",
            "チーム",
            "見られ",
            "公開",
        ],
        "search" => &[
            "検索",
            "本文",
            "全文",
            "含む",
            "書か",
            "話題",
            "について",
            "触れ",
            "出てくる",
            "舞台",
            "登場",
            "話",
            "内容",
        ],
        "filter" => &[
            "年",
            "年代",
            "以降",
            "以前",
            "ジャンル",
            "カテゴリ",
            "〜",
            "～",
            "最近",
            "古い",
            "新しい",
            "ホラー",
            "アクション",
            "ドラマ",
        ],
        "path" => &["最短", "道筋", "結ぶ", "間", "つなぐ"],
        _ => &[],
    }
}

fn year_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"(?:19|20)\d{2}").expect("year regex"))
}

fn decade_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"(?:19|20)\d{2}年代").expect("decade regex"))
}

fn number_regex() -> &'static Regex {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    REGEX.get_or_init(|| Regex::new(r"\b\d+\b").expect("number regex"))
}

fn has_cue(tokens: &HashSet<String>, cues: &[&str]) -> bool {
    cues.iter().any(|cue| tokens.contains(*cue))
}

fn overlap(left: &HashSet<String>, right: &HashSet<String>, denominator: usize) -> f64 {
    if right.is_empty() {
        return 0.0;
    }
    let matched = left.intersection(right).count();
    matched as f64 / denominator.max(1) as f64
}

fn schema_words(context: &RoutingContext) -> HashSet<String> {
    let mut words = HashSet::new();
    for label in &context.graph.labels {
        words.extend(token_set(&label.name));
        for property in &label.properties {
            words.extend(token_set(&property.name));
        }
    }
    for edge in &context.graph.edges {
        words.extend(token_set(&edge.name));
    }
    words
}

struct ParameterShape {
    range: f64,
    text: f64,
    anchor: f64,
    reach: f64,
    path: f64,
    access: f64,
}

fn parameter_shape(card: &OperationCard) -> ParameterShape {
    let names: HashSet<&str> = card
        .parameters
        .iter()
        .map(|parameter| parameter.name.as_str())
        .collect();
    let types: HashMap<&str, &str> = card
        .parameters
        .iter()
        .map(|parameter| (parameter.name.as_str(), parameter.parameter_type.as_str()))
        .collect();
    let has_range = names.contains("year_from")
        || names.contains("year_to")
        || (names.contains("from")
            && names.contains("to")
            && ["from", "to"]
                .iter()
                .all(|name| types.get(name) == Some(&"int")));
    let has_text = names.contains("text") || names.contains("query");
    let has_anchor = names.contains("anchor");
    let has_reach = names.contains("start")
        || names.contains("hops")
        || names.contains("depth")
        || (names.contains("from") && !names.contains("to"));
    let lowered_description = card.description.to_lowercase();
    let has_path = ((names.contains("from") && names.contains("to"))
        && ["from", "to"]
            .iter()
            .all(|name| matches!(types.get(name), Some(&"string") | Some(&"any"))))
        || lowered_description.contains("shortest")
        || lowered_description.contains("path");
    let has_access = names.contains("team") || names.contains("topic");
    ParameterShape {
        range: has_range as u8 as f64,
        text: has_text as u8 as f64,
        anchor: has_anchor as u8 as f64,
        reach: has_reach as u8 as f64,
        path: has_path as u8 as f64,
        access: has_access as u8 as f64,
    }
}

fn build_scores(question: &str, cards: &[OperationCard]) -> Vec<f64> {
    // Sum the idf weights in a fixed token order: a hash-set order would change the last bits of
    // the score from run to run, and a decision must be bit-identical for the same input.
    let mut query = token_set(question).into_iter().collect::<Vec<_>>();
    query.sort_unstable();
    let documents: Vec<Vec<String>> = cards
        .iter()
        .map(|card| tokens(&RoutingContext::operation_text(card)))
        .collect();
    let mut document_frequency: HashMap<String, usize> = HashMap::new();
    for document in &documents {
        let unique: HashSet<&String> = document.iter().collect();
        for token in unique {
            *document_frequency.entry(token.clone()).or_default() += 1;
        }
    }
    let total = documents.len();
    let mut scores = Vec::with_capacity(documents.len());
    for document in &documents {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for token in document {
            *counts.entry(token.as_str()).or_default() += 1;
        }
        let mut matched = 0.0;
        let mut possible = 0.0;
        for token in &query {
            let frequency = document_frequency.get(token).copied().unwrap_or(0);
            let idf = ((total as f64 + 1.0) / (frequency as f64 + 1.0)).ln() + 1.0;
            possible += idf;
            if counts.contains_key(token.as_str()) {
                matched += idf;
            }
        }
        scores.push(if possible == 0.0 {
            0.0
        } else {
            matched / possible
        });
    }
    scores
}

fn extract(
    question: &str,
    context: &RoutingContext,
    card: &OperationCard,
    lexical: f64,
) -> Vec<f64> {
    let question_tokens = token_set(question);
    let description_tokens = token_set(&card.description);
    let mut card_text = card.id.clone();
    card_text.push(' ');
    card_text.push_str(&card.description);
    let card_tokens = token_set(&card_text);
    let _ = card_tokens;
    let lowered = question.to_lowercase();
    let mut parameter_tokens = HashSet::new();
    let mut cue_hits = 0usize;
    let mut ja_cue_hits = 0usize;
    let mut cue_total = 0usize;
    for parameter in &card.parameters {
        parameter_tokens.extend(token_set(&parameter.name));
        cue_total += 1;
        if let Some(cues) = parameter_cues(&parameter.name) {
            cue_hits += has_cue(&question_tokens, cues) as usize;
        } else {
            let fallback = token_set(&parameter.name);
            cue_hits += (!question_tokens.is_disjoint(&fallback)) as usize;
        }
        ja_cue_hits += ja_parameter_cues(&parameter.name)
            .iter()
            .any(|cue| lowered.contains(cue)) as usize;
    }
    let mut question_shape = HashMap::with_capacity(SHAPES.len());
    let mut card_shape = HashMap::with_capacity(SHAPES.len());
    for shape in SHAPES {
        question_shape.insert(
            *shape,
            (has_cue(&question_tokens, question_cues(shape))
                || ja_shape_cues(shape).iter().any(|cue| lowered.contains(cue))) as u8
                as f64,
        );
        card_shape.insert(
            *shape,
            has_cue(&description_tokens, shape_cues(shape)) as u8 as f64,
        );
    }
    let year_cue = year_regex().is_match(question) as u8 as f64;
    let decade_cue = decade_regex().is_match(question) as u8 as f64;
    let range_cue = ((year_cue > 0.0 || decade_cue > 0.0)
        && RANGE_WORDS.iter().any(|word| lowered.contains(word))) as u8 as f64;
    let has_year_parameter = card
        .parameters
        .iter()
        .any(|parameter| parameter.name == "year_from" || parameter.name == "year_to")
        as u8 as f64;
    let parameter_shape = parameter_shape(card);
    let description_overlap = overlap(&question_tokens, &description_tokens, question_tokens.len());
    let id_overlap = overlap(
        &question_tokens,
        &token_set(&card.id),
        question_tokens.len(),
    );
    let question_len = (question_tokens.len() as f64 / 16.0).min(1.0);
    let numeric_cue = (number_regex().find_iter(question).count() as f64 / 2.0).min(1.0);
    let schema_label_overlap = overlap(
        &question_tokens,
        &schema_words(context),
        question_tokens.len(),
    );
    let parameter_name_overlap =
        overlap(&question_tokens, &parameter_tokens, question_tokens.len());
    let parameter_cue_coverage = if cue_total == 0 {
        0.0
    } else {
        cue_hits as f64 / cue_total as f64
    };
    let parameter_cue_count = (cue_hits as f64 / 2.0).min(1.0);
    let ja_parameter_cue_coverage = if cue_total == 0 {
        0.0
    } else {
        ja_cue_hits as f64 / cue_total as f64
    };
    let shape_values: Vec<f64> = SHAPES
        .iter()
        .map(|shape| question_shape[*shape] * card_shape[*shape])
        .collect();
    let parameter_shape_values = [
        ("range", parameter_shape.range, "filter"),
        ("text", parameter_shape.text, "search"),
        ("anchor", parameter_shape.anchor, "similar"),
        ("path", parameter_shape.path, "path"),
        ("reach", parameter_shape.reach, "reach"),
        ("access", parameter_shape.access, "access"),
    ];
    let parameter_matches: Vec<f64> = parameter_shape_values
        .iter()
        .map(|(_, value, shape)| value * question_shape[*shape])
        .collect();
    let _ = PARAMETER_MATCH_ORDER;
    vec![
        1.0,
        lexical,
        description_overlap,
        id_overlap,
        question_len,
        numeric_cue,
        year_cue,
        decade_cue,
        range_cue,
        schema_label_overlap,
        parameter_name_overlap,
        parameter_cue_coverage,
        parameter_cue_count,
        ja_parameter_cue_coverage,
        has_year_parameter,
        year_cue * has_year_parameter,
        shape_values[0],
        shape_values[1],
        shape_values[2],
        shape_values[3],
        shape_values[4],
        shape_values[5],
        shape_values[6],
        parameter_matches[0],
        parameter_matches[1],
        parameter_matches[2],
        parameter_matches[3],
        parameter_matches[4],
        parameter_matches[5],
    ]
}

/// Feature vectors for every operation card, in context order.
pub fn context_features(question: &str, context: &RoutingContext) -> (Vec<String>, Vec<Vec<f64>>) {
    let cards = &context.operations;
    let lexical = build_scores(question, cards);
    let ids = cards.iter().map(|card| card.id.clone()).collect();
    let vectors = cards
        .iter()
        .zip(&lexical)
        .map(|(card, score)| extract(question, context, card, *score))
        .collect();
    (ids, vectors)
}
