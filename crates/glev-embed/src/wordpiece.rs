//! A BERT WordPiece tokenizer that gives the same ids as the Hugging Face `tokenizers` pipeline
//! of `bert-base-multilingual-uncased`:
//!
//! 1. special tokens (`[PAD]`, `[UNK]`, ...) are cut out of the raw text first, leftmost-longest;
//! 2. `BertNormalizer` (clean text, spaces around CJK ideographs, NFD with nonspacing marks
//!    removed, lowercase, in that order);
//! 3. `BertPreTokenizer` (split on whitespace, every punctuation character its own word);
//! 4. `WordPiece` greedy longest match with the `##` continuation prefix; a word with no match, or
//!    longer than `max_input_chars_per_word` characters, becomes `[UNK]` as a whole.
//!
//! Every step uses the Unicode tables the upstream crate uses (`unicode_categories`,
//! `unicode-normalization-alignments`). The vocabulary is held as two sorted lists (initial pieces
//! and continuation pieces without their `##`) searched by binary search, so encoding allocates no
//! strings per lookup.

use std::cmp::Ordering;

use unicode_categories::UnicodeCategories;
use unicode_normalization_alignments::UnicodeNormalization;

/// The version of the tokenization rules above. An artifact records the version it was written
/// for; a reader refuses any other.
pub const WORDPIECE_SPEC_VERSION: u32 = 1;

/// The continuation prefix of the vocabulary.
pub const CONTINUATION: &str = "##";

/// One token: its vocabulary id and, when the embedding table keeps it, its row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub id: u32,
    pub row: Option<u32>,
}

/// A vocabulary entry: where its bytes are in the blob, its id and its row (`u32::MAX`: none).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry {
    pub(crate) start: u32,
    pub(crate) len: u32,
    pub(crate) id: u32,
    pub(crate) row: u32,
}

impl Entry {
    pub(crate) fn piece(&self) -> Piece {
        Piece {
            id: self.id,
            row: (self.row != u32::MAX).then_some(self.row),
        }
    }
}

/// The tokenizer. Built from an artifact by [`crate::StaticEmbedding::from_bytes`].
#[derive(Clone, Debug)]
pub struct WordPiece {
    /// Piece bytes, continuation pieces without their `##`.
    pub(crate) blob: Vec<u8>,
    /// Initial pieces, sorted by bytes.
    pub(crate) initial: Vec<Entry>,
    /// Continuation pieces, sorted by their bytes after `##`.
    pub(crate) continuation: Vec<Entry>,
    /// Special tokens matched in the raw text, longest first.
    pub(crate) specials: Vec<(String, Piece)>,
    pub(crate) unk: Piece,
    pub(crate) max_input_chars_per_word: usize,
    /// Longest initial / continuation piece in bytes (no longer substring can match).
    pub(crate) longest_initial: usize,
    pub(crate) longest_continuation: usize,
}

/// `BertNormalizer::is_whitespace`.
fn is_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r') || c.is_whitespace()
}

/// `BertNormalizer::is_control` (Cc, Cf and Co, except tab and line breaks).
fn is_control(c: char) -> bool {
    !matches!(c, '\t' | '\n' | '\r') && c.is_other()
}

/// `BertNormalizer::is_chinese_char`: the CJK ideograph blocks, not kana or Hangul.
fn is_chinese_char(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

/// `BertPreTokenizer`'s punctuation: ASCII punctuation or a Unicode P* category.
fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation() || c.is_punctuation()
}

/// `BertNormalizer` with `clean_text`, `handle_chinese_chars`, `lowercase` and accent stripping
/// (`strip_accents: null` follows `lowercase`).
pub fn normalize(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        if c == '\0' || c == '\u{fffd}' || is_control(c) {
            continue;
        }
        let c = if is_whitespace(c) { ' ' } else { c };
        if is_chinese_char(c) {
            cleaned.push(' ');
            cleaned.push(c);
            cleaned.push(' ');
        } else {
            cleaned.push(c);
        }
    }
    let mut normalized = String::with_capacity(cleaned.len());
    for (c, _) in cleaned.as_str().nfd() {
        if c.is_mark_nonspacing() {
            continue;
        }
        normalized.extend(c.to_lowercase());
    }
    normalized
}

/// `BertPreTokenizer`: the words of normalized text.
pub fn pre_tokenize(normalized: &str) -> impl Iterator<Item = &str> {
    normalized.split(char::is_whitespace).flat_map(|chunk| {
        let mut words = Vec::new();
        let mut start = 0;
        for (index, c) in chunk.char_indices() {
            if is_punctuation(c) {
                if start < index {
                    words.push(&chunk[start..index]);
                }
                words.push(&chunk[index..index + c.len_utf8()]);
                start = index + c.len_utf8();
            }
        }
        if start < chunk.len() {
            words.push(&chunk[start..]);
        }
        words
    })
}

impl WordPiece {
    fn bytes(&self, entry: &Entry) -> &[u8] {
        let start = entry.start as usize;
        self.blob
            .get(start..start + entry.len as usize)
            .unwrap_or_default()
    }

    fn find(&self, entries: &[Entry], key: &[u8]) -> Option<Piece> {
        entries
            .binary_search_by(|entry| self.bytes(entry).cmp(key))
            .ok()
            .and_then(|index| entries.get(index))
            .map(Entry::piece)
    }

    /// Whether `entries` are strictly increasing by bytes (what binary search needs).
    pub(crate) fn sorted(&self, entries: &[Entry]) -> bool {
        entries
            .windows(2)
            .all(|pair| self.bytes(&pair[0]).cmp(self.bytes(&pair[1])) == Ordering::Less)
    }

    /// Greedy longest match of one word, or `[UNK]` for the whole word.
    fn word(&self, word: &str, out: &mut Vec<Piece>) {
        if word.chars().count() > self.max_input_chars_per_word {
            out.push(self.unk);
            return;
        }
        let first = out.len();
        let mut start = 0;
        while start < word.len() {
            let (entries, longest) = if start == 0 {
                (&self.initial, self.longest_initial)
            } else {
                (&self.continuation, self.longest_continuation)
            };
            // No piece is longer than `longest` bytes, so start from the last char boundary at or
            // below it: the same first match as trying every longer end.
            let mut end = word.len().min(start + longest);
            while !word.is_char_boundary(end) {
                end -= 1;
            }
            let mut found = None;
            while start < end {
                if let Some(piece) = self.find(entries, &word.as_bytes()[start..end]) {
                    found = Some(piece);
                    break;
                }
                end -= word[start..end]
                    .chars()
                    .next_back()
                    .map_or(1, char::len_utf8);
            }
            match found {
                Some(piece) => {
                    out.push(piece);
                    start = end;
                }
                None => {
                    out.truncate(first);
                    out.push(self.unk);
                    return;
                }
            }
        }
    }

    /// Normalizes, splits and tokenizes text without special tokens.
    fn plain(&self, text: &str, out: &mut Vec<Piece>) {
        let normalized = normalize(text);
        for word in pre_tokenize(&normalized) {
            self.word(word, out);
        }
    }

    /// The tokens of `text`, as `encode(text, add_special_tokens=False)` gives them (with
    /// `[UNK]` kept).
    pub fn encode(&self, text: &str) -> Vec<Piece> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Leftmost special token; among those starting there, the longest (they are sorted
            // longest first).
            let next = self
                .specials
                .iter()
                .filter_map(|(literal, piece)| {
                    rest.find(literal.as_str())
                        .map(|at| (at, literal.len(), *piece))
                })
                .min_by_key(|(at, _, _)| *at);
            match next {
                Some((at, len, piece)) => {
                    self.plain(&rest[..at], &mut out);
                    out.push(piece);
                    rest = &rest[at + len..];
                }
                None => {
                    self.plain(rest, &mut out);
                    rest = "";
                }
            }
        }
        out
    }

    /// The token ids of `text` (see [`WordPiece::encode`]).
    pub fn ids(&self, text: &str) -> Vec<u32> {
        self.encode(text)
            .into_iter()
            .map(|piece| piece.id)
            .collect()
    }

    /// The id of `[UNK]`.
    pub fn unk_id(&self) -> u32 {
        self.unk.id
    }

    /// Number of vocabulary entries (special tokens included).
    pub fn vocab_len(&self) -> usize {
        self.initial.len() + self.continuation.len()
    }
}
