//! The student's binary artifact: a fixed header, the weights in little-endian order, and a
//! SHA-256 of everything before it. Reading fails closed on any mismatch.
//!
//! Layout: `GLEVSTU1`, then `u32` model version, gram spec version, buckets, dim, feature
//! count; `f64` base weights; `f32` query table; `f32` card table; 32-byte SHA-256.

use std::fmt;

use glev_general_router::FEATURE_NAMES;
use sha2::{Digest, Sha256};

use crate::grams::GRAM_SPEC_VERSION;
use crate::model::{Shape, Student};

const MAGIC: &[u8; 8] = b"GLEVSTU1";
const HEADER_WORDS: usize = 5;
const DIGEST_BYTES: usize = 32;
/// Largest table this format accepts (64 Mi values per table).
const MAX_TABLE: u64 = 1 << 26;

/// Why a student artifact was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArtifactError {
    Magic,
    Checksum,
    Length { expected: usize, actual: usize },
    GramSpec(u32),
    Features(u32),
    Shape { buckets: u32, dim: u32 },
    NonFinite,
}

impl fmt::Display for ArtifactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Magic => write!(formatter, "not a student artifact"),
            Self::Checksum => write!(formatter, "checksum mismatch"),
            Self::Length { expected, actual } => {
                write!(formatter, "expected {expected} bytes, got {actual}")
            }
            Self::GramSpec(version) => write!(
                formatter,
                "gram spec {version}, this build reads {GRAM_SPEC_VERSION}"
            ),
            Self::Features(count) => write!(
                formatter,
                "{count} features, this build has {}",
                FEATURE_NAMES.len()
            ),
            Self::Shape { buckets, dim } => {
                write!(formatter, "unsupported shape {buckets} x {dim}")
            }
            Self::NonFinite => write!(formatter, "non-finite weight"),
        }
    }
}

impl std::error::Error for ArtifactError {}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    let mut word = [0u8; 4];
    if let Some(slice) = bytes.get(offset..offset + 4) {
        word.copy_from_slice(slice);
    }
    u32::from_le_bytes(word)
}

impl Student {
    /// Encodes the student with its checksum.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(
            MAGIC.len()
                + HEADER_WORDS * 4
                + self.base.len() * 8
                + (self.query.len() + self.card.len()) * 4
                + DIGEST_BYTES,
        );
        bytes.extend_from_slice(MAGIC);
        for word in [
            self.model_version,
            GRAM_SPEC_VERSION,
            self.shape.buckets,
            self.shape.dim,
            self.shape.features,
        ] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        for weight in &self.base {
            bytes.extend_from_slice(&weight.to_le_bytes());
        }
        for value in self.query.iter().chain(&self.card) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let digest = Sha256::digest(&bytes);
        bytes.extend_from_slice(&digest);
        bytes
    }

    /// Decodes and verifies a student written by [`Student::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArtifactError> {
        let header = MAGIC.len() + HEADER_WORDS * 4;
        if bytes.len() < header + DIGEST_BYTES || bytes.get(..MAGIC.len()) != Some(MAGIC) {
            return Err(ArtifactError::Magic);
        }
        let body = bytes.len() - DIGEST_BYTES;
        if Sha256::digest(&bytes[..body]).as_slice() != &bytes[body..] {
            return Err(ArtifactError::Checksum);
        }
        let word = |index: usize| read_u32(bytes, MAGIC.len() + index * 4);
        let (model_version, gram_spec, buckets, dim, features) =
            (word(0), word(1), word(2), word(3), word(4));
        if gram_spec != GRAM_SPEC_VERSION {
            return Err(ArtifactError::GramSpec(gram_spec));
        }
        if features as usize != FEATURE_NAMES.len() {
            return Err(ArtifactError::Features(features));
        }
        let table = u64::from(buckets) * u64::from(dim);
        if buckets == 0 || dim == 0 || table > MAX_TABLE {
            return Err(ArtifactError::Shape { buckets, dim });
        }
        let shape = Shape {
            buckets,
            dim,
            features,
        };
        let table = shape.table_len();
        let expected = header + features as usize * 8 + 2 * table * 4 + DIGEST_BYTES;
        if bytes.len() != expected {
            return Err(ArtifactError::Length {
                expected,
                actual: bytes.len(),
            });
        }
        let base = bytes[header..header + features as usize * 8]
            .chunks_exact(8)
            .map(|chunk| {
                let mut word = [0u8; 8];
                word.copy_from_slice(chunk);
                f64::from_le_bytes(word)
            })
            .collect::<Vec<_>>();
        let floats = bytes[header + features as usize * 8..body]
            .chunks_exact(4)
            .map(|chunk| {
                let mut word = [0u8; 4];
                word.copy_from_slice(chunk);
                f32::from_le_bytes(word)
            })
            .collect::<Vec<_>>();
        if base.iter().any(|value| !value.is_finite())
            || floats.iter().any(|value| !value.is_finite())
        {
            return Err(ArtifactError::NonFinite);
        }
        let (query, card) = floats.split_at(table);
        Ok(Self {
            model_version,
            shape,
            base,
            query: query.to_vec(),
            card: card.to_vec(),
        })
    }
}
