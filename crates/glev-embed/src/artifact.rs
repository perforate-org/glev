//! The embedding artifact: a fixed header, the tokenizer vocabulary, the INT8 table and a SHA-256
//! of everything before it. Reading fails closed on any mismatch and never panics.
//!
//! Layout (little-endian):
//!
//! ```text
//! magic        b"GLEVEMB1"
//! u32          model version
//! u32          tokenizer spec version (WORDPIECE_SPEC_VERSION)
//! u32          vocabulary entries
//! u32          special tokens
//! u32          table rows
//! u32          dim
//! u32          max_input_chars_per_word
//! u32          [UNK] id
//! f32          scale (value = int8 * scale)
//! f32          weight of the cosine in the routing score
//! [u8; 32]     SHA-256 of the source tokenizer.json
//! entries      u8 kind (0 initial, 1 continuation), u8 length, u32 id, u32 row (u32::MAX: no
//!              row), bytes (continuation pieces without "##"); initial entries first, each kind
//!              strictly increasing by bytes
//! specials     u8 length, u32 id, u32 row, bytes
//! table        rows × dim i8, row-major
//! [u8; 32]     SHA-256 of everything above
//! ```

use std::fmt;

use sha2::{Digest, Sha256};

use crate::embedding::StaticEmbedding;
use crate::wordpiece::{CONTINUATION, Entry, WORDPIECE_SPEC_VERSION, WordPiece};

const MAGIC: &[u8; 8] = b"GLEVEMB1";
const DIGEST_BYTES: usize = 32;
/// Largest table this format accepts (64 Mi values).
const MAX_TABLE: u64 = 1 << 26;
/// Largest vocabulary this format accepts.
const MAX_VOCAB: u32 = 1 << 21;
const NO_ROW: u32 = u32::MAX;

/// Why an embedding artifact was refused (or could not be written).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArtifactError {
    Magic,
    Checksum,
    Truncated,
    TrailingBytes(usize),
    TokenizerSpec(u32),
    Shape { rows: u32, dim: u32 },
    Vocabulary(&'static str),
    NonFinite,
}

impl fmt::Display for ArtifactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Magic => write!(formatter, "not an embedding artifact"),
            Self::Checksum => write!(formatter, "checksum mismatch"),
            Self::Truncated => write!(formatter, "truncated artifact"),
            Self::TrailingBytes(count) => write!(formatter, "{count} bytes after the table"),
            Self::TokenizerSpec(version) => write!(
                formatter,
                "tokenizer spec {version}, this build reads {WORDPIECE_SPEC_VERSION}"
            ),
            Self::Shape { rows, dim } => write!(formatter, "unsupported shape {rows} x {dim}"),
            Self::Vocabulary(reason) => write!(formatter, "invalid vocabulary: {reason}"),
            Self::NonFinite => write!(formatter, "non-finite scale or weight"),
        }
    }
}

impl std::error::Error for ArtifactError {}

/// One vocabulary entry to write: the piece as the tokenizer spells it (with `##`), its id and its
/// table row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabEntry {
    pub piece: String,
    pub id: u32,
    pub row: Option<u32>,
}

/// Everything an artifact holds, for the exporter.
#[derive(Clone, Debug, PartialEq)]
pub struct Parts {
    pub model_version: u32,
    pub vocab: Vec<VocabEntry>,
    /// Special tokens matched in the raw text (each also in `vocab`).
    pub specials: Vec<VocabEntry>,
    pub unk_id: u32,
    pub max_input_chars_per_word: u32,
    pub dim: u32,
    pub scale: f32,
    pub weight: f32,
    pub tokenizer_sha256: [u8; 32],
    /// `rows × dim` values, row-major.
    pub table: Vec<i8>,
}

/// A continuation piece (`##` and at least one more byte) splits into its tail.
fn split(piece: &str) -> (u8, &str) {
    match piece.strip_prefix(CONTINUATION) {
        Some(tail) if !tail.is_empty() => (1, tail),
        _ => (0, piece),
    }
}

impl Parts {
    /// Encodes the artifact with its checksum. Fails on a piece longer than 255 bytes or a table
    /// that is not `rows × dim`.
    pub fn to_bytes(&self) -> Result<Vec<u8>, ArtifactError> {
        let rows = if self.dim == 0 {
            0
        } else {
            self.table.len() / self.dim as usize
        };
        if self.dim == 0 || rows * self.dim as usize != self.table.len() {
            return Err(ArtifactError::Shape {
                rows: rows as u32,
                dim: self.dim,
            });
        }
        let mut entries = self
            .vocab
            .iter()
            .map(|entry| {
                let (kind, bytes) = split(&entry.piece);
                (kind, bytes.as_bytes(), entry)
            })
            .collect::<Vec<_>>();
        entries.sort_by(|left, right| (left.0, left.1).cmp(&(right.0, right.1)));
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        for word in [
            self.model_version,
            WORDPIECE_SPEC_VERSION,
            self.vocab.len() as u32,
            self.specials.len() as u32,
            rows as u32,
            self.dim,
            self.max_input_chars_per_word,
            self.unk_id,
        ] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(&self.scale.to_le_bytes());
        bytes.extend_from_slice(&self.weight.to_le_bytes());
        bytes.extend_from_slice(&self.tokenizer_sha256);
        let mut push = |kind: Option<u8>, piece: &[u8], entry: &VocabEntry| {
            let len = u8::try_from(piece.len())
                .map_err(|_| ArtifactError::Vocabulary("piece longer than 255 bytes"))?;
            if let Some(kind) = kind {
                bytes.push(kind);
            }
            bytes.push(len);
            bytes.extend_from_slice(&entry.id.to_le_bytes());
            bytes.extend_from_slice(&entry.row.unwrap_or(NO_ROW).to_le_bytes());
            bytes.extend_from_slice(piece);
            Ok(())
        };
        for (kind, piece, entry) in &entries {
            push(Some(*kind), piece, entry)?;
        }
        for entry in &self.specials {
            push(None, entry.piece.as_bytes(), entry)?;
        }
        bytes.extend(self.table.iter().map(|value| *value as u8));
        let digest = Sha256::digest(&bytes);
        bytes.extend_from_slice(&digest);
        Ok(bytes)
    }
}

/// A bounds-checked reader over the artifact body.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], ArtifactError> {
        let end = self.at.checked_add(count).ok_or(ArtifactError::Truncated)?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or(ArtifactError::Truncated)?;
        self.at = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, ArtifactError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, ArtifactError> {
        let mut word = [0u8; 4];
        word.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(word))
    }

    fn f32(&mut self) -> Result<f32, ArtifactError> {
        self.u32().map(f32::from_bits)
    }
}

impl StaticEmbedding {
    /// Decodes and verifies an artifact written by [`Parts::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ArtifactError> {
        if bytes.len() < MAGIC.len() + DIGEST_BYTES || bytes.get(..MAGIC.len()) != Some(MAGIC) {
            return Err(ArtifactError::Magic);
        }
        let body = bytes.len() - DIGEST_BYTES;
        if Sha256::digest(&bytes[..body]).as_slice() != &bytes[body..] {
            return Err(ArtifactError::Checksum);
        }
        let mut reader = Reader {
            bytes: &bytes[..body],
            at: MAGIC.len(),
        };
        let model_version = reader.u32()?;
        let spec = reader.u32()?;
        if spec != WORDPIECE_SPEC_VERSION {
            return Err(ArtifactError::TokenizerSpec(spec));
        }
        let (vocab, specials, rows, dim) =
            (reader.u32()?, reader.u32()?, reader.u32()?, reader.u32()?);
        let (max_chars, unk_id) = (reader.u32()?, reader.u32()?);
        let (scale, weight) = (reader.f32()?, reader.f32()?);
        if !scale.is_finite() || !weight.is_finite() || scale <= 0.0 {
            return Err(ArtifactError::NonFinite);
        }
        let mut tokenizer_sha256 = [0u8; 32];
        tokenizer_sha256.copy_from_slice(reader.take(32)?);
        if rows == 0 || dim == 0 || u64::from(rows) * u64::from(dim) > MAX_TABLE {
            return Err(ArtifactError::Shape { rows, dim });
        }
        if vocab == 0 || vocab > MAX_VOCAB || specials > vocab {
            return Err(ArtifactError::Vocabulary("vocabulary size"));
        }

        let mut blob = Vec::new();
        let mut initial = Vec::new();
        let mut continuation = Vec::new();
        let entry = |reader: &mut Reader, blob: &mut Vec<u8>| {
            let len = reader.u8()?;
            let id = reader.u32()?;
            let row = reader.u32()?;
            if row != NO_ROW && row >= rows {
                return Err(ArtifactError::Vocabulary("row out of range"));
            }
            let piece = reader.take(usize::from(len))?;
            if len == 0 || std::str::from_utf8(piece).is_err() {
                return Err(ArtifactError::Vocabulary("empty or invalid piece"));
            }
            let start = u32::try_from(blob.len())
                .map_err(|_| ArtifactError::Vocabulary("vocabulary size"))?;
            blob.extend_from_slice(piece);
            Ok(Entry {
                start,
                len: u32::from(len),
                id,
                row,
            })
        };
        for _ in 0..vocab {
            let kind = reader.u8()?;
            let parsed = entry(&mut reader, &mut blob)?;
            match kind {
                0 if continuation.is_empty() => initial.push(parsed),
                1 => continuation.push(parsed),
                _ => return Err(ArtifactError::Vocabulary("entry kind or order")),
            }
        }
        let mut special = Vec::new();
        for _ in 0..specials {
            let parsed = entry(&mut reader, &mut blob)?;
            let start = parsed.start as usize;
            let literal = std::str::from_utf8(&blob[start..start + parsed.len as usize])
                .map_err(|_| ArtifactError::Vocabulary("empty or invalid piece"))?
                .to_owned();
            special.push((literal, parsed.piece()));
            blob.truncate(start);
        }
        special.sort_by_key(|(literal, _)| std::cmp::Reverse(literal.len()));
        let unk = initial
            .iter()
            .chain(&continuation)
            .find(|entry| entry.id == unk_id)
            .map(Entry::piece)
            .ok_or(ArtifactError::Vocabulary("no [UNK] entry"))?;
        let longest = |entries: &[Entry]| entries.iter().map(|e| e.len as usize).max();
        let tokenizer = WordPiece {
            longest_initial: longest(&initial).unwrap_or(0),
            longest_continuation: longest(&continuation).unwrap_or(0),
            blob,
            initial,
            continuation,
            specials: special,
            unk,
            max_input_chars_per_word: max_chars as usize,
        };
        if !tokenizer.sorted(&tokenizer.initial) || !tokenizer.sorted(&tokenizer.continuation) {
            return Err(ArtifactError::Vocabulary("entries not strictly sorted"));
        }

        let table_len = rows as usize * dim as usize;
        let table = reader
            .take(table_len)?
            .iter()
            .map(|byte| *byte as i8)
            .collect::<Vec<_>>();
        let trailing = body - reader.at;
        if trailing != 0 {
            return Err(ArtifactError::TrailingBytes(trailing));
        }
        Ok(Self::new(
            model_version,
            tokenizer,
            table,
            dim as usize,
            scale,
            weight,
            tokenizer_sha256,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> Parts {
        let entry = |piece: &str, id: u32, row: Option<u32>| VocabEntry {
            piece: piece.to_owned(),
            id,
            row,
        };
        Parts {
            model_version: 1,
            vocab: vec![
                entry("[UNK]", 0, None),
                entry("[CLS]", 1, Some(0)),
                entry("un", 2, Some(1)),
                entry("##able", 3, Some(2)),
                entry("una", 4, None),
                entry("##ble", 5, Some(3)),
                entry("é", 6, Some(0)),
                entry("e", 7, Some(1)),
                entry(".", 8, Some(2)),
                entry("日", 9, Some(3)),
            ],
            specials: vec![entry("[UNK]", 0, None), entry("[CLS]", 1, Some(0))],
            unk_id: 0,
            max_input_chars_per_word: 8,
            dim: 2,
            scale: 0.5,
            weight: 6.0,
            tokenizer_sha256: [7; 32],
            table: vec![1, 0, 0, 1, -1, 2, 3, -4],
        }
    }

    #[test]
    fn round_trips_and_tokenizes() {
        let bytes = parts().to_bytes().expect("encode");
        let embedding = StaticEmbedding::from_bytes(&bytes).expect("decode");
        let tokenizer = embedding.tokenizer();
        // "unable" is "una" + "##ble" by longest match, not "un" + "##able".
        assert_eq!(tokenizer.ids("Unable."), vec![4, 5, 8]);
        assert_eq!(tokenizer.ids("É 日日"), vec![7, 9, 9]);
        assert_eq!(tokenizer.ids("[CLS]un[UNK]x"), vec![1, 2, 0, 0]);
        assert_eq!(tokenizer.ids("unununun"), vec![0]);
        assert_eq!(tokenizer.ids("ununununu"), vec![0]);
        assert_eq!(embedding.dim(), 2);
        assert_eq!(embedding.weight(), 6.0);
        assert_eq!(embedding.tokenizer_sha256(), &[7; 32]);
    }

    #[test]
    fn refuses_damage_without_panicking() {
        let bytes = parts().to_bytes().expect("encode");
        for cut in 0..bytes.len() {
            assert!(StaticEmbedding::from_bytes(&bytes[..cut]).is_err());
        }
        for at in 0..bytes.len() {
            let mut damaged = bytes.clone();
            damaged[at] ^= 0x40;
            assert!(StaticEmbedding::from_bytes(&damaged).is_err(), "{at}");
        }
    }

    #[test]
    fn refuses_bad_contents_behind_a_valid_checksum() {
        let reseal = |mut body: Vec<u8>| {
            body.truncate(body.len() - DIGEST_BYTES);
            let digest = Sha256::digest(&body);
            body.extend_from_slice(&digest);
            body
        };
        let bytes = parts().to_bytes().expect("encode");
        let mut spec = bytes.clone();
        spec[12] = 9;
        assert_eq!(
            StaticEmbedding::from_bytes(&reseal(spec)).err(),
            Some(ArtifactError::TokenizerSpec(9))
        );
        let mut short = bytes.clone();
        short.remove(bytes.len() - DIGEST_BYTES - 1);
        assert_eq!(
            StaticEmbedding::from_bytes(&reseal(short)).err(),
            Some(ArtifactError::Truncated)
        );
        let mut long = bytes.clone();
        long.insert(bytes.len() - DIGEST_BYTES, 0);
        assert_eq!(
            StaticEmbedding::from_bytes(&reseal(long)).err(),
            Some(ArtifactError::TrailingBytes(1))
        );
        let mut unsorted = parts();
        unsorted.vocab[2].piece = "zz".to_owned();
        unsorted.vocab[4].piece = "zz".to_owned();
        assert!(matches!(
            StaticEmbedding::from_bytes(&unsorted.to_bytes().expect("encode")),
            Err(ArtifactError::Vocabulary(_))
        ));
    }
}
