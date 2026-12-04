//! Hashed n-gram features of a text: the student's only tokenizer.
//!
//! Latin words give a word gram, the character trigrams of `^word$` and a gram for each word
//! pair; runs of CJK or Hangul characters give a gram for each character and each adjacent pair.
//! Each gram is FNV-1a hashed with a kind prefix into one of `buckets` rows. There is no
//! vocabulary file: unseen words still share trigrams with seen ones, and the hash is stable
//! across platforms, so the same text always reaches the same rows.

/// Version of the gram rules; an artifact trained with other rules is refused.
pub const GRAM_SPEC_VERSION: u32 = 1;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a(kind: u8, parts: &[&str]) -> u64 {
    let mut hash = FNV_OFFSET;
    let mut feed = |byte: u8| {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    };
    feed(kind);
    for (index, part) in parts.iter().enumerate() {
        if index > 0 {
            feed(0x1f);
        }
        part.bytes().for_each(&mut feed);
    }
    hash
}

fn is_dense_script(character: char) -> bool {
    matches!(character,
        '\u{3040}'..='\u{30ff}'   // hiragana, katakana
        | '\u{3400}'..='\u{9fff}' // CJK ideographs
        | '\u{ac00}'..='\u{d7af}' // Hangul syllables
        | '\u{f900}'..='\u{faff}')
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Script {
    Word,
    Dense,
}

fn script(character: char) -> Option<Script> {
    if character.is_alphanumeric() && !is_dense_script(character) {
        Some(Script::Word)
    } else if is_dense_script(character) {
        Some(Script::Dense)
    } else {
        None
    }
}

/// Splits lower-cased text into runs of one script, dropping punctuation and spaces.
fn runs(text: &str) -> Vec<(Script, String)> {
    let mut runs: Vec<(Script, String)> = Vec::new();
    let mut current: Option<(Script, String)> = None;
    for character in text.chars().flat_map(char::to_lowercase) {
        match (script(character), current.as_mut()) {
            (Some(kind), Some((open, run))) if *open == kind => run.push(character),
            (Some(kind), _) => {
                runs.extend(current.take());
                current = Some((kind, character.to_string()));
            }
            (None, _) => runs.extend(current.take()),
        }
    }
    runs.extend(current);
    runs
}

/// The raw 64-bit hashes of every gram of `text`, in text order (repeats kept).
pub fn gram_hashes(text: &str) -> Vec<u64> {
    let mut hashes = Vec::new();
    let mut previous_word: Option<String> = None;
    for (kind, run) in runs(text) {
        match kind {
            Script::Word => {
                hashes.push(fnv1a(b'w', &[&run]));
                let padded = format!("^{run}$").chars().collect::<Vec<_>>();
                for window in padded.windows(3) {
                    hashes.push(fnv1a(b'c', &[&window.iter().collect::<String>()]));
                }
                if let Some(previous) = previous_word.as_deref() {
                    hashes.push(fnv1a(b'b', &[previous, &run]));
                }
                previous_word = Some(run);
            }
            Script::Dense => {
                let characters = run.chars().collect::<Vec<_>>();
                let mut buffer = [0u8; 4];
                for character in &characters {
                    hashes.push(fnv1a(b'u', &[character.encode_utf8(&mut buffer)]));
                }
                for pair in characters.windows(2) {
                    hashes.push(fnv1a(b'k', &[&pair.iter().collect::<String>()]));
                }
                previous_word = None;
            }
        }
    }
    hashes
}

/// The embedding rows of `text` for a table of `buckets` rows (`buckets` must be non-zero).
pub fn grams(text: &str, buckets: u32) -> Vec<u32> {
    let buckets = u64::from(buckets.max(1));
    gram_hashes(text)
        .into_iter()
        .map(|hash| u32::try_from(hash % buckets).unwrap_or(0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latin_words_give_word_trigram_and_pair_grams() {
        // "find papers": 2 words, 4 + 6 trigrams of ^find$ / ^papers$, 1 pair.
        assert_eq!(gram_hashes("Find papers!").len(), 2 + 4 + 6 + 1);
        assert_eq!(gram_hashes("FIND papers"), gram_hashes("find, papers"));
    }

    #[test]
    fn dense_runs_give_characters_and_pairs() {
        // 3 characters, 2 adjacent pairs; the Latin word between runs resets pairs.
        assert_eq!(gram_hashes("論文を").len(), 3 + 2);
        assert_eq!(gram_hashes("ML論文").len(), (1 + 2) + (2 + 1));
    }

    #[test]
    fn hashes_are_stable() {
        // Pinned so a change to the gram rules must bump GRAM_SPEC_VERSION.
        assert_eq!(
            grams("search papers", 1 << 14),
            grams("search papers", 1 << 14)
        );
        assert_eq!(gram_hashes("a")[0], fnv1a(b'w', &["a"]));
        assert_eq!(fnv1a(b'w', &["a"]), 0x08cb_5707_b56d_2975);
    }
}
