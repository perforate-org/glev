//! Text entry points for [`EmbeddingModel`] and [`RankingModel`]: the model's own Hugging Face
//! tokenizer (with its post-processor, so `<bos>`/`<eos>` are added exactly as
//! sentence-transformers adds them).

use tokenizers::{Tokenizer, TruncationParams, TruncationStrategy};

use crate::embedding::EmbeddingModel;
use crate::ranking::RankingModel;

pub struct TextEmbedder {
    tokenizer: Tokenizer,
    model: EmbeddingModel,
}

impl TextEmbedder {
    /// `tokenizer_json` is the model's `tokenizer.json`.
    pub fn new(tokenizer_json: &[u8], model: EmbeddingModel) -> Result<Self, String> {
        let tokenizer =
            Tokenizer::from_bytes(tokenizer_json).map_err(|error| format!("tokenizer: {error}"))?;
        Ok(Self { tokenizer, model })
    }

    /// Token ids of `text`, special tokens included.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        self.tokenizer
            .encode(text, true)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| format!("tokenize: {error}"))
    }

    /// L2-normalized embedding of `text`.
    pub fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        self.model.embed_ids(&self.tokenize(text)?)
    }

    /// The embedding of `text` and its projected late-interaction vectors, in one forward pass
    /// (see [`EmbeddingModel::embed_ids_with_late`]).
    pub fn embed_with_late(&self, text: &str) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.model.embed_ids_with_late(&self.tokenize(text)?)
    }

    pub fn model(&self) -> &EmbeddingModel {
        &self.model
    }
}

/// Scores how well a passage answers a query.
pub struct TextRanker {
    tokenizer: Tokenizer,
    model: RankingModel,
}

impl TextRanker {
    /// `tokenizer_json` is the model's `tokenizer.json`.
    pub fn new(tokenizer_json: &[u8], model: RankingModel) -> Result<Self, String> {
        let mut tokenizer =
            Tokenizer::from_bytes(tokenizer_json).map_err(|error| format!("tokenizer: {error}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: model.config().max_tokens,
                strategy: TruncationStrategy::LongestFirst,
                ..TruncationParams::default()
            }))
            .map_err(|error| format!("tokenizer: {error}"))?;
        tokenizer.with_padding(None);
        Ok(Self { tokenizer, model })
    }

    /// Token ids of the pair, special tokens included; the longer of the two is cut when the model
    /// does not take them whole.
    pub fn tokenize(&self, query: &str, passage: &str) -> Result<Vec<u32>, String> {
        self.tokenizer
            .encode((query, passage), true)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| format!("tokenize: {error}"))
    }

    /// The model's logit for `passage` as an answer to `query` (see [`RankingModel::score_ids`]).
    pub fn score(&self, query: &str, passage: &str) -> Result<f32, String> {
        self.model.score_ids(&self.tokenize(query, passage)?)
    }

    pub fn model(&self) -> &RankingModel {
        &self.model
    }
}

/// Splits long text into overlapping token windows ("passages") so a document longer than the
/// model's useful length is embedded as several vectors instead of being cut.
///
/// Holds its own copy of the tokenizer with truncation off, so a document of any length is split
/// whole; build it once per process (the copy costs as much memory as the tokenizer).
pub struct PassageSplitter {
    tokenizer: Tokenizer,
    content_tokens: usize,
    overlap: usize,
}

/// One window of a document: the ids to embed (special tokens included) and the byte range of
/// the source text its content tokens cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passage {
    pub ids: Vec<u32>,
    pub start: usize,
    pub end: usize,
}

impl PassageSplitter {
    /// Windows of `content_tokens` content tokens (special tokens come on top), each starting
    /// `content_tokens - overlap` tokens after the previous one.
    pub fn new(
        embedder: &TextEmbedder,
        content_tokens: usize,
        overlap: usize,
    ) -> Result<Self, String> {
        Self::from_tokenizer(&embedder.tokenizer, content_tokens, overlap)
    }

    fn from_tokenizer(
        tokenizer: &Tokenizer,
        content_tokens: usize,
        overlap: usize,
    ) -> Result<Self, String> {
        if content_tokens == 0 || overlap >= content_tokens {
            return Err(format!(
                "passages need content_tokens > overlap (got {content_tokens} and {overlap})"
            ));
        }
        let mut tokenizer = tokenizer.clone();
        tokenizer
            .with_truncation(None)
            .map_err(|error| format!("tokenizer: {error}"))?;
        tokenizer.with_padding(None);
        Ok(Self {
            tokenizer,
            content_tokens,
            overlap,
        })
    }

    /// The passages of `text`, in order. Text that fits one window gives one passage whose ids
    /// are exactly [`TextEmbedder::tokenize`]'s; empty text gives none.
    pub fn split(&self, text: &str) -> Result<Vec<Passage>, String> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|error| format!("tokenize: {error}"))?;
        let ids = encoding.get_ids();
        let offsets = encoding.get_offsets();
        let special = encoding.get_special_tokens_mask();
        let content: Vec<usize> = (0..ids.len())
            .filter(|&index| special.get(index) == Some(&0))
            .collect();
        let Some(first_content) = content.first().copied() else {
            return Ok(Vec::new());
        };
        let last_content = content.last().copied().unwrap_or(first_content);
        let prefix = ids.get(..first_content).unwrap_or_default();
        let suffix = ids.get(last_content + 1..).unwrap_or_default();
        let step = self.content_tokens - self.overlap;
        let mut passages = Vec::new();
        let mut start = 0;
        loop {
            let end = (start + self.content_tokens).min(content.len());
            let window = content.get(start..end).unwrap_or_default();
            let mut passage_ids = Vec::with_capacity(prefix.len() + window.len() + suffix.len());
            passage_ids.extend_from_slice(prefix);
            passage_ids.extend(window.iter().filter_map(|&index| ids.get(index)));
            passage_ids.extend_from_slice(suffix);
            let byte = |index: Option<&usize>, pick: fn(&(usize, usize)) -> usize| {
                index.and_then(|&index| offsets.get(index)).map_or(0, pick)
            };
            passages.push(Passage {
                ids: passage_ids,
                start: byte(window.first(), |offset| offset.0),
                end: byte(window.last(), |offset| offset.1),
            });
            if end == content.len() {
                return Ok(passages);
            }
            start += step;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Word-level tokenizer over `w0`..`w19` with `[CLS] ... [SEP]` added, truncating at 8 tokens
    /// (the splitter must turn that off).
    fn tokenizer() -> Tokenizer {
        let vocab: Vec<String> = (0..20).map(|i| format!("\"w{i}\": {}", i + 2)).collect();
        let json = format!(
            r#"{{
  "version": "1.0",
  "truncation": {{"direction": "Right", "max_length": 8, "strategy": "LongestFirst", "stride": 0}},
  "padding": null,
  "added_tokens": [
    {{"id": 0, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
    {{"id": 1, "content": "[SEP]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
  ],
  "normalizer": null,
  "pre_tokenizer": {{"type": "WhitespaceSplit"}},
  "post_processor": {{
    "type": "TemplateProcessing",
    "single": [{{"SpecialToken": {{"id": "[CLS]", "type_id": 0}}}}, {{"Sequence": {{"id": "A", "type_id": 0}}}}, {{"SpecialToken": {{"id": "[SEP]", "type_id": 0}}}}],
    "pair": [{{"Sequence": {{"id": "A", "type_id": 0}}}}],
    "special_tokens": {{
      "[CLS]": {{"id": "[CLS]", "ids": [0], "tokens": ["[CLS]"]}},
      "[SEP]": {{"id": "[SEP]", "ids": [1], "tokens": ["[SEP]"]}}
    }}
  }},
  "decoder": null,
  "model": {{"type": "WordLevel", "vocab": {{"[CLS]": 0, "[SEP]": 1, {}}}, "unk_token": "[CLS]"}}
}}"#,
            vocab.join(", ")
        );
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    fn words(range: std::ops::Range<usize>) -> String {
        range.map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn long_text_is_split_into_overlapping_windows_with_special_tokens() {
        let splitter = PassageSplitter::from_tokenizer(&tokenizer(), 4, 1).unwrap();
        let text = words(0..10);
        let passages = splitter.split(&text).unwrap();
        // Windows of content tokens: 0..4, 3..7, 6..10.
        let content: Vec<Vec<u32>> = passages.iter().map(|p| p.ids.clone()).collect();
        assert_eq!(
            content,
            vec![
                vec![0, 2, 3, 4, 5, 1],
                vec![0, 5, 6, 7, 8, 1],
                vec![0, 8, 9, 10, 11, 1],
            ]
        );
        let spans: Vec<&str> = passages.iter().map(|p| &text[p.start..p.end]).collect();
        assert_eq!(spans, vec!["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]);
    }

    #[test]
    fn short_text_is_one_passage_and_empty_text_none() {
        let tokenizer = tokenizer();
        let splitter = PassageSplitter::from_tokenizer(&tokenizer, 4, 1).unwrap();
        let passages = splitter.split("w1 w2").unwrap();
        assert_eq!(passages.len(), 1);
        let whole = tokenizer.encode("w1 w2", true).unwrap();
        assert_eq!(passages[0].ids, whole.get_ids());
        assert_eq!((passages[0].start, passages[0].end), (0, 5));
        assert!(splitter.split("").unwrap().is_empty());
    }

    #[test]
    fn overlap_must_leave_a_step() {
        assert!(PassageSplitter::from_tokenizer(&tokenizer(), 4, 4).is_err());
        assert!(PassageSplitter::from_tokenizer(&tokenizer(), 0, 0).is_err());
    }
}
