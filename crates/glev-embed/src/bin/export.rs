//! Writes an embedding artifact from a Sentence Transformers `StaticEmbedding` module.
//!
//! ```text
//! glev-embed-export --tokenizer <tokenizer.json> --safetensors <model.safetensors>
//!     --dim <d> --weight <w> [--keep all|scripts] [--version <n>] --out <artifact.bin>
//! ```
//!
//! The table is the first `dim` columns (Matryoshka truncation), quantized to INT8 with one
//! absmax scale over all rows (`round_half_even(x / scale)`, `scale = absmax / 127` in f32, as
//! NumPy computes it). `--keep scripts` keeps only rows whose piece is made of Latin (U+0000–024F),
//! general punctuation (U+2000–206F), CJK symbols and kana (U+3000–30FF), CJK ideographs
//! (U+3400–9FFF), half/full-width forms (U+FF00–FFEF) and U+2581; the tokenizer keeps the whole
//! vocabulary either way. The tokenizer must be the BERT uncased WordPiece pipeline this crate
//! implements; anything else is refused.

use std::collections::BTreeMap;
use std::path::PathBuf;

use glev_embed::{Parts, StaticEmbedding, VocabEntry};
use serde_json::Value;
use sha2::{Digest, Sha256};

struct Arguments {
    tokenizer: PathBuf,
    safetensors: PathBuf,
    dim: usize,
    weight: f32,
    keep_scripts: bool,
    version: u32,
    out: PathBuf,
}

fn arguments() -> Result<Arguments, String> {
    let raw = std::env::args().skip(1).collect::<Vec<_>>();
    let value = |flag: &str| -> Result<Option<String>, String> {
        raw.iter()
            .position(|argument| argument == flag)
            .map(|index| {
                raw.get(index + 1)
                    .cloned()
                    .ok_or_else(|| format!("{flag} needs a value"))
            })
            .transpose()
    };
    let required = |flag: &str| value(flag)?.ok_or_else(|| format!("missing {flag}"));
    Ok(Arguments {
        tokenizer: required("--tokenizer")?.into(),
        safetensors: required("--safetensors")?.into(),
        dim: required("--dim")?
            .parse()
            .map_err(|e| format!("--dim: {e}"))?,
        weight: required("--weight")?
            .parse()
            .map_err(|e| format!("--weight: {e}"))?,
        keep_scripts: match value("--keep")?.as_deref() {
            None | Some("all") => false,
            Some("scripts") => true,
            Some(other) => return Err(format!("--keep {other}: all or scripts")),
        },
        version: value("--version")?
            .map(|text| text.parse().map_err(|e| format!("--version: {e}")))
            .transpose()?
            .unwrap_or(1),
        out: required("--out")?.into(),
    })
}

fn kept_script(piece: &str) -> bool {
    !piece.is_empty()
        && piece.chars().all(|c| {
            matches!(c as u32,
                0x0000..=0x024F
                    | 0x3000..=0x30FF
                    | 0x3400..=0x9FFF
                    | 0xFF00..=0xFFEF
                    | 0x2000..=0x206F
                    | 0x2581)
        })
}

/// Refuses any tokenizer whose pipeline differs from the one `glev_embed::wordpiece` implements.
fn check_pipeline(tokenizer: &Value) -> Result<(), String> {
    let expect = |path: &str, wanted: Value| {
        let actual = tokenizer.pointer(path).cloned().unwrap_or(Value::Null);
        if actual == wanted {
            Ok(())
        } else {
            Err(format!("{path} is {actual}, expected {wanted}"))
        }
    };
    expect("/normalizer/type", "BertNormalizer".into())?;
    expect("/normalizer/clean_text", true.into())?;
    expect("/normalizer/handle_chinese_chars", true.into())?;
    expect("/normalizer/strip_accents", Value::Null)?;
    expect("/normalizer/lowercase", true.into())?;
    expect("/pre_tokenizer/type", "BertPreTokenizer".into())?;
    expect("/model/type", "WordPiece".into())?;
    expect("/model/continuing_subword_prefix", "##".into())?;
    for added in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        for (flag, wanted) in [
            ("single_word", false),
            ("lstrip", false),
            ("rstrip", false),
            ("normalized", false),
        ] {
            if added[flag].as_bool() != Some(wanted) {
                return Err(format!("added token {added} has {flag} != {wanted}"));
            }
        }
    }
    Ok(())
}

/// The F32 `[rows, cols]` tensor of a single-tensor safetensors file.
fn read_safetensors(bytes: &[u8]) -> Result<(usize, usize, Vec<f32>), String> {
    let header_len = bytes
        .get(..8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap_or_default()) as usize)
        .ok_or("safetensors: truncated")?;
    let header: Value = serde_json::from_slice(
        bytes
            .get(8..8 + header_len)
            .ok_or("safetensors: truncated header")?,
    )
    .map_err(|error| format!("safetensors header: {error}"))?;
    let tensors = header
        .as_object()
        .ok_or("safetensors: header is not an object")?
        .iter()
        .filter(|(name, _)| *name != "__metadata__")
        .collect::<Vec<_>>();
    let [(name, tensor)] = tensors.as_slice() else {
        return Err(format!(
            "safetensors: expected one tensor, got {}",
            tensors.len()
        ));
    };
    if tensor["dtype"] != "F32" {
        return Err(format!("{name}: dtype {}", tensor["dtype"]));
    }
    let shape = tensor["shape"]
        .as_array()
        .map(|dims| dims.iter().filter_map(Value::as_u64).collect::<Vec<_>>())
        .unwrap_or_default();
    let [rows, cols] = shape[..] else {
        return Err(format!("{name}: shape {shape:?}"));
    };
    let offsets = tensor["data_offsets"]
        .as_array()
        .map(|pair| pair.iter().filter_map(Value::as_u64).collect::<Vec<_>>())
        .unwrap_or_default();
    let [start, end] = offsets[..] else {
        return Err(format!("{name}: data_offsets {offsets:?}"));
    };
    let data = bytes
        .get(8 + header_len + start as usize..8 + header_len + end as usize)
        .ok_or("safetensors: truncated data")?;
    if data.len() as u64 != rows * cols * 4 {
        return Err(format!("{name}: {} bytes for {rows} x {cols}", data.len()));
    }
    let values = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    Ok((rows as usize, cols as usize, values))
}

fn main() -> Result<(), String> {
    let arguments = arguments()?;
    let tokenizer_bytes = std::fs::read(&arguments.tokenizer)
        .map_err(|error| format!("{}: {error}", arguments.tokenizer.display()))?;
    let tokenizer_sha256: [u8; 32] = Sha256::digest(&tokenizer_bytes).into();
    let tokenizer: Value = serde_json::from_slice(&tokenizer_bytes)
        .map_err(|error| format!("tokenizer.json: {error}"))?;
    check_pipeline(&tokenizer)?;
    let model = &tokenizer["model"];
    let unk_piece = model["unk_token"].as_str().ok_or("model.unk_token")?;
    let max_chars = model["max_input_chars_per_word"]
        .as_u64()
        .ok_or("model.max_input_chars_per_word")? as u32;
    let vocab = model["vocab"]
        .as_object()
        .ok_or("model.vocab")?
        .iter()
        .map(|(piece, id)| {
            id.as_u64()
                .map(|id| (id as u32, piece.clone()))
                .ok_or_else(|| format!("vocab id of {piece}"))
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    let unk_id = *vocab
        .iter()
        .find(|(_, piece)| *piece == unk_piece)
        .ok_or("unk token not in vocab")?
        .0;

    let model_bytes = std::fs::read(&arguments.safetensors)
        .map_err(|error| format!("{}: {error}", arguments.safetensors.display()))?;
    let (rows, cols, values) = read_safetensors(&model_bytes)?;
    if rows != vocab.len() || vocab.keys().copied().ne(0..rows as u32) {
        return Err(format!(
            "table has {rows} rows, vocabulary {} ids",
            vocab.len()
        ));
    }
    let dim = arguments.dim;
    if dim == 0 || dim > cols {
        return Err(format!("--dim {dim} with {cols} columns"));
    }
    let truncated = |row: usize| &values[row * cols..row * cols + dim];
    let absmax = (0..rows)
        .flat_map(truncated)
        .fold(0.0f32, |max, value| max.max(value.abs()));
    let scale = absmax / 127.0;

    let mut entries = Vec::with_capacity(rows);
    let mut table = Vec::new();
    let mut next_row = 0u32;
    for (id, piece) in &vocab {
        let keep = !arguments.keep_scripts || kept_script(piece);
        let row = keep.then(|| {
            for value in truncated(*id as usize) {
                table.push((value / scale).round_ties_even().clamp(-127.0, 127.0) as i8);
            }
            next_row += 1;
            next_row - 1
        });
        entries.push(VocabEntry {
            piece: piece.clone(),
            id: *id,
            row,
        });
    }
    let specials = tokenizer["added_tokens"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|added| {
            let id = added["id"].as_u64().ok_or("added token id")? as u32;
            let entry = entries
                .get(id as usize)
                .filter(|entry| Some(entry.piece.as_str()) == added["content"].as_str())
                .ok_or("added token not in vocab")?;
            Ok(entry.clone())
        })
        .collect::<Result<Vec<_>, String>>()?;
    let parts = Parts {
        model_version: arguments.version,
        vocab: entries,
        specials,
        unk_id,
        max_input_chars_per_word: max_chars,
        dim: dim as u32,
        scale,
        weight: arguments.weight,
        tokenizer_sha256,
        table,
    };
    let bytes = parts.to_bytes().map_err(|error| error.to_string())?;
    let check = StaticEmbedding::from_bytes(&bytes).map_err(|error| error.to_string())?;
    std::fs::write(&arguments.out, &bytes)
        .map_err(|error| format!("{}: {error}", arguments.out.display()))?;
    let hex = |digest: &[u8]| {
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    println!(
        "{}",
        serde_json::json!({
            "out": arguments.out.display().to_string(),
            "bytes": bytes.len(),
            "sha256": hex(&Sha256::digest(&bytes)),
            "vocab": check.tokenizer().vocab_len(),
            "rows": check.rows(),
            "dim": check.dim(),
            "scale": scale,
            "weight": arguments.weight,
            "tokenizer_sha256": hex(&tokenizer_sha256),
            "safetensors_sha256": hex(&Sha256::digest(&model_bytes)),
        })
    );
    Ok(())
}
