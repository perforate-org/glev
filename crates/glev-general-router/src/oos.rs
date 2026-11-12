//! Hand-authored out-of-scope rule from the frozen Python experiment.

use std::sync::OnceLock;

use regex::Regex;

pub const OOS_CUES: &[&str] = &[
    "delete",
    "update",
    "add",
    "create",
    "remove",
    "rename",
    "export",
    "write",
    "insert",
    "modify",
    "grant",
    "revoke",
    "owner",
    "phone",
    "email",
    "weather",
    "news",
    "joke",
    "recipe",
    "translate",
    "summarize",
    "summary",
    "count",
    "how many",
    "total",
    "fee",
    "cost",
    "price",
    "buy",
    "book",
    "hotel",
    "flight",
    "ticket",
    "review",
    "rating",
    "ratings",
    "imdb",
    "height",
    "birthday",
    "revenue",
    "box office",
    "director",
    "削除",
    "更新",
    "追加",
    "作成",
    "変更",
    "書き込",
    "エクスポート",
    "要約",
    "翻訳",
    "天気",
    "ニュース",
    "おすすめ",
    "感想",
    "レビュー",
    "料金",
    "価格",
    "買",
    "予約",
    "ホテル",
    "飛行機",
    "チケット",
    "身長",
    "誕生日",
    "興行収入",
    "監督",
    "総数",
    "件数",
    "数えて",
    "電話",
    "メール",
    "percent",
    "introduce",
    "member list",
    "メンバー一覧",
    "titles of all",
    "all documents",
    "owns",
    "owner",
    "history",
    "explain",
    "人気度",
    "付与",
    "歴史",
    "解説",
    "説明",
    "人気",
    "所有",
    "字で",
    "starring",
    "foreign",
    "german",
    "subtitles",
    "netflix",
    "streaming",
    "where to watch",
    "wishlist",
    "watchlist",
    "haven't seen",
    "already seen",
    "tv series",
    "tv show",
    "best movie",
    "best picture",
    "award",
    "oscar",
    "top recommended",
    "most recommended",
    "trailer",
    "hbo",
    "best",
    "containing",
    "casual movie",
    "good movie",
    "friday night",
    "non-stressing",
];

struct Cue {
    ascii: bool,
    word: &'static str,
    regex: Option<Regex>,
}

fn cues() -> &'static Vec<Cue> {
    static CUES: OnceLock<Vec<Cue>> = OnceLock::new();
    CUES.get_or_init(|| {
        OOS_CUES
            .iter()
            .map(|cue| {
                let ascii = cue.is_ascii();
                let regex = ascii.then(|| {
                    Regex::new(&format!(r"\b{}\b", regex::escape(cue))).expect("OOS cue regex")
                });
                Cue {
                    ascii,
                    word: cue,
                    regex,
                }
            })
            .collect()
    })
}

pub fn cue_score(question: &str) -> (f64, usize) {
    let lowered = question.to_lowercase();
    let mut hits = cues()
        .iter()
        .filter(|cue| {
            if cue.ascii {
                cue.regex
                    .as_ref()
                    .is_some_and(|regex| regex.is_match(&lowered))
            } else {
                lowered.contains(cue.word)
            }
        })
        .count();
    if arithmetic(&lowered) {
        hits += 1;
    }
    ((hits as f64 / 2.0).min(1.0), hits)
}

fn arithmetic(text: &str) -> bool {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    PATTERN
        .get_or_init(|| Regex::new(r"\d+\s*[+\-*/%]\s*\d+").expect("arithmetic regex"))
        .is_match(text)
}

fn person_name_cue(question: &str) -> bool {
    static WITH_IN_IT: OnceLock<Regex> = OnceLock::new();
    static GOOD_PERSON_MOVIE: OnceLock<Regex> = OnceLock::new();
    let with_in_it = WITH_IN_IT.get_or_init(|| {
        Regex::new(r"^\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\s*$|\b(?:with|starring|featuring|has)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+").expect("actor cue")
    });
    let good_person_movie = GOOD_PERSON_MOVIE.get_or_init(|| {
        Regex::new(r"\b(?:good|great|best)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\s+(?:movie|film)\b")
            .expect("person movie cue")
    });
    with_in_it.is_match(question) || good_person_movie.is_match(question)
}

pub fn rule_abstain(question: &str) -> bool {
    let lowered = question.to_lowercase();
    if arithmetic(&lowered) || person_name_cue(question) {
        return true;
    }
    cues().iter().any(|cue| {
        if cue.ascii {
            cue.regex
                .as_ref()
                .is_some_and(|regex| regex.is_match(&lowered))
        } else {
            lowered.contains(cue.word)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_unavailable_capabilities_abstain() {
        for question in [
            "show me all movies starring will smith",
            "show me a list of german movies",
            "Show me most recommended movies from my wishlist",
            "a police officer gray hair funny tv series",
            "drama movie with high ratings",
        ] {
            assert!(rule_abstain(question), "expected OOS: {question}");
        }
    }

    #[test]
    fn supported_recommendation_phrasing_is_not_oos() {
        for question in [
            "what would you recommend to a fan of big lebowski",
            "Can you recommend me a Sci-fi film with time travel?",
            "movies like the usual suspects",
        ] {
            assert!(!rule_abstain(question), "unexpected OOS: {question}");
        }
    }
}
