//! The byte image that carries an embedding or a ranking model into a canister: the model's
//! `tokenizer.json` and its pack, which names its kind, behind one header. Canisters keep it in stable memory and load it once at install
//! or upgrade; the canbench and its asset writer use the same image.
//!
//! Layout (little endian): `GLEVEMB1`, u64 tokenizer length, u64 pack length, the tokenizer JSON,
//! the pack.

/// The image's first eight bytes.
pub const MAGIC: &[u8; 8] = b"GLEVEMB1";
/// Bytes before the tokenizer JSON.
pub const HEADER_LEN: u64 = 24;

/// Where the two parts sit in an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    tokenizer_len: u64,
    pack_len: u64,
}

impl Layout {
    /// The layout of an image holding a `tokenizer_len`-byte tokenizer and a `pack_len`-byte
    /// pack; `None` when the total overflows `u64`.
    #[must_use]
    pub fn new(tokenizer_len: u64, pack_len: u64) -> Option<Self> {
        HEADER_LEN
            .checked_add(tokenizer_len)?
            .checked_add(pack_len)?;
        Some(Self {
            tokenizer_len,
            pack_len,
        })
    }

    /// Reads the header at the start of an image.
    ///
    /// # Errors
    ///
    /// The bytes do not start with [`MAGIC`], or the lengths overflow.
    pub fn parse(header: &[u8; HEADER_LEN as usize]) -> Result<Self, String> {
        let (magic, rest) = header.split_at(MAGIC.len());
        if magic != MAGIC {
            return Err("not an embedding asset image".into());
        }
        let (tokenizer, pack) = rest.split_at(8);
        let word = |bytes: &[u8]| {
            bytes
                .try_into()
                .map(u64::from_le_bytes)
                .map_err(|_| "short header".to_string())
        };
        Self::new(word(tokenizer)?, word(pack)?).ok_or_else(|| "image length overflows".into())
    }

    /// The header bytes.
    #[must_use]
    pub fn header(&self) -> [u8; HEADER_LEN as usize] {
        let mut header = [0u8; HEADER_LEN as usize];
        let (magic, rest) = header.split_at_mut(MAGIC.len());
        magic.copy_from_slice(MAGIC);
        let (tokenizer, pack) = rest.split_at_mut(8);
        tokenizer.copy_from_slice(&self.tokenizer_len.to_le_bytes());
        pack.copy_from_slice(&self.pack_len.to_le_bytes());
        header
    }

    /// `(offset, length)` of the tokenizer JSON in the image.
    #[must_use]
    pub fn tokenizer(&self) -> (u64, u64) {
        (HEADER_LEN, self.tokenizer_len)
    }

    /// `(offset, length)` of the pack in the image.
    #[must_use]
    pub fn pack(&self) -> (u64, u64) {
        (HEADER_LEN + self.tokenizer_len, self.pack_len)
    }

    /// Bytes after the header.
    #[must_use]
    pub fn body_len(&self) -> u64 {
        self.tokenizer_len + self.pack_len
    }

    /// The whole image's length.
    #[must_use]
    pub fn image_len(&self) -> u64 {
        HEADER_LEN + self.body_len()
    }
}

/// The image holding `tokenizer_json` and `pack`; `None` when it would be too large to address.
#[must_use]
pub fn image(tokenizer_json: &[u8], pack: &[u8]) -> Option<Vec<u8>> {
    let layout = Layout::new(
        u64::try_from(tokenizer_json.len()).ok()?,
        u64::try_from(pack.len()).ok()?,
    )?;
    let mut image = Vec::with_capacity(usize::try_from(layout.image_len()).ok()?);
    image.extend_from_slice(&layout.header());
    image.extend_from_slice(tokenizer_json);
    image.extend_from_slice(pack);
    Some(image)
}

/// Builds the text embedder an image describes, from its two parts.
///
/// # Errors
///
/// The pack or the tokenizer does not parse, or the pack is not an embedding model.
#[cfg(feature = "tokenizer")]
pub fn load(tokenizer_json: &[u8], pack: &[u8]) -> Result<crate::text::TextEmbedder, String> {
    let model = crate::embedding::EmbeddingModel::from_pack(crate::pack::Pack::parse(pack)?)?;
    crate::text::TextEmbedder::new(tokenizer_json, model)
}

/// Builds the text ranker an image describes, from its two parts.
///
/// # Errors
///
/// The pack or the tokenizer does not parse, or the pack is not a ranking model.
#[cfg(feature = "tokenizer")]
pub fn load_ranker(tokenizer_json: &[u8], pack: &[u8]) -> Result<crate::text::TextRanker, String> {
    let model = crate::ranking::RankingModel::from_pack(crate::pack::Pack::parse(pack)?)?;
    crate::text::TextRanker::new(tokenizer_json, model)
}

#[cfg(test)]
mod tests {
    use super::{HEADER_LEN, Layout, image};

    #[test]
    fn header_round_trips_and_places_the_parts() {
        let layout = Layout::new(34, 107).expect("layout");
        assert_eq!(Layout::parse(&layout.header()), Ok(layout));
        assert_eq!(layout.tokenizer(), (HEADER_LEN, 34));
        assert_eq!(layout.pack(), (HEADER_LEN + 34, 107));
        assert_eq!(layout.image_len(), HEADER_LEN + 141);
    }

    #[test]
    fn an_image_is_its_header_then_the_two_parts() {
        let image = image(b"{}", b"pack").expect("image");
        let header: [u8; HEADER_LEN as usize] =
            image[..HEADER_LEN as usize].try_into().expect("header");
        let layout = Layout::parse(&header).expect("layout");
        assert_eq!(layout.image_len(), image.len() as u64);
        assert_eq!(&image[HEADER_LEN as usize..], b"{}pack");
    }

    #[test]
    fn a_foreign_header_or_an_overflow_is_refused() {
        assert!(Layout::parse(&[0u8; HEADER_LEN as usize]).is_err());
        assert_eq!(Layout::new(u64::MAX, 1), None);
    }
}
