//! Text entry point for [`EmbeddingModel`]: the model's own Hugging Face tokenizer (with its
//! post-processor, so `<bos>`/`<eos>` are added exactly as sentence-transformers adds them).

use tokenizers::Tokenizer;

use crate::embedding::EmbeddingModel;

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

    pub fn model(&self) -> &EmbeddingModel {
        &self.model
    }
}
