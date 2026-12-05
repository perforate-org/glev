//! Static word embeddings for Gleaph routing.
//!
//! A pretrained static embedding (one vector per WordPiece token, no encoder) scores how close a
//! question is to each operation card: the cosine of their mean token vectors. On its own it
//! routes far worse than the student; the hybrid uses it as a tie-breaker, ranking cards by
//! `log p_student + w · cos` (see `glev-student`'s `Hybrid`).
//!
//! The shipped artifact (`artifacts/mrl128-v4.bin`, provenance in `artifacts/mrl128-v4.json`) is
//! the first 128 Matryoshka dimensions of `sentence-transformers/static-similarity-mrl-multilingual-v1`
//! (Apache-2.0), rows restricted to Latin, kana and CJK pieces, quantized to INT8 with one scale
//! (`glev-embed-export`, model version 1), then fine-tuned for routing on synthetic training
//! questions, path and reach questions over a wider catalog, and a "none of these" card
//! (`experiments/static_embed/tune_table.py --none-card --path-reach`, model version 4), with
//! `w = 12`.

pub mod artifact;
pub mod embedding;
pub mod wordpiece;

pub use artifact::{ArtifactError, Parts, VocabEntry};
pub use embedding::{CARD_CACHE_LIMIT, StaticEmbedding, Vector, cosine};
pub use wordpiece::{Piece, WORDPIECE_SPEC_VERSION, WordPiece, normalize, pre_tokenize};

/// The embedding checked into this crate. The checksum and format checks run on first use.
pub fn frozen_embedding() -> Result<&'static StaticEmbedding, ArtifactError> {
    static EMBEDDING: std::sync::OnceLock<Result<StaticEmbedding, ArtifactError>> =
        std::sync::OnceLock::new();
    EMBEDDING
        .get_or_init(|| StaticEmbedding::from_bytes(include_bytes!("../artifacts/mrl128-v4.bin")))
        .as_ref()
        .map_err(Clone::clone)
}
