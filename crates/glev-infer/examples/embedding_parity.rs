//! Parity of the Rust embedding path against a sentence-transformers reference.
//!
//! ```text
//! cargo run --release -p glev-infer --features tokenizer --example embedding_parity -- \
//!     TOKENIZER.json REFERENCE.jsonl PACK...
//! ```
//!
//! `REFERENCE.jsonl` lines carry `text`, `ids` (the reference tokenizer's output) and `embedding`
//! (L2-normalized FP32). Token ids must match exactly; for each pack the cosine to the reference
//! is reported (min / mean / worst text). The exit status is non-zero when ids differ or when an
//! INT8-layer pack's minimum cosine falls under `MIN_COSINE` (default 0.99).

use glev_infer::embedding::EmbeddingModel;
use glev_infer::pack::Pack;
use glev_infer::text::TextEmbedder;
use serde_json::Value;

struct Reference {
    text: String,
    ids: Vec<u32>,
    embedding: Vec<f32>,
}

fn load_references(path: &str) -> Result<Vec<Reference>, String> {
    let body = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    body.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let value: Value = serde_json::from_str(line).map_err(|error| error.to_string())?;
            let numbers = |key: &str| -> Result<Vec<f64>, String> {
                value[key]
                    .as_array()
                    .ok_or(format!("reference line without {key}"))?
                    .iter()
                    .map(|number| number.as_f64().ok_or(format!("bad {key}")))
                    .collect()
            };
            Ok(Reference {
                text: value["text"].as_str().ok_or("no text")?.to_string(),
                ids: numbers("ids")?.into_iter().map(|id| id as u32).collect(),
                embedding: numbers("embedding")?
                    .into_iter()
                    .map(|value| value as f32)
                    .collect(),
            })
        })
        .collect()
}

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let dot: f32 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    let norms = left.iter().map(|a| a * a).sum::<f32>().sqrt()
        * right.iter().map(|b| b * b).sum::<f32>().sqrt();
    dot / norms
}

fn preview(text: &str) -> String {
    let short: String = text.chars().take(24).collect();
    short.replace('\n', "\\n")
}

fn run() -> Result<bool, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [tokenizer_path, reference_path, packs @ ..] = &args[..] else {
        return Err("usage: embedding_parity TOKENIZER.json REFERENCE.jsonl PACK...".into());
    };
    let min_cosine: f32 = std::env::var("MIN_COSINE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0.99);
    let tokenizer_json =
        std::fs::read(tokenizer_path).map_err(|error| format!("{tokenizer_path}: {error}"))?;
    let references = load_references(reference_path)?;
    let mut passed = true;
    for (index, pack_path) in packs.iter().enumerate() {
        let bytes = std::fs::read(pack_path).map_err(|error| format!("{pack_path}: {error}"))?;
        let pack = Pack::parse(&bytes)?;
        let int8_layers = pack
            .tensors
            .get("encoder.layers.0.attn.Wqkv.weight")
            .is_some_and(|tensor| tensor.dtype == 1);
        drop(bytes);
        let embedder = TextEmbedder::new(&tokenizer_json, EmbeddingModel::from_pack(pack)?)?;
        if index == 0 {
            let mut mismatched = 0;
            for reference in &references {
                let ids = embedder.tokenize(&reference.text)?;
                if ids != reference.ids {
                    mismatched += 1;
                    eprintln!(
                        "ids differ for {:?}: got {ids:?}, want {:?}",
                        preview(&reference.text),
                        reference.ids
                    );
                }
            }
            println!(
                "token ids: {}/{} texts match exactly",
                references.len() - mismatched,
                references.len()
            );
            passed &= mismatched == 0;
        }
        let mut cosines = Vec::with_capacity(references.len());
        for reference in &references {
            let embedding = embedder.model().embed_ids(&reference.ids)?;
            cosines.push((cosine(&embedding, &reference.embedding), reference));
        }
        let (worst, worst_reference) = cosines
            .iter()
            .min_by(|left, right| left.0.total_cmp(&right.0))
            .ok_or("no references")?;
        let mean = cosines.iter().map(|(value, _)| value).sum::<f32>() / cosines.len() as f32;
        println!(
            "{pack_path}: table {} bytes; cosine min {worst:.6} mean {mean:.6} (worst: {:?}, {} tokens)",
            embedder.model().table_bytes(),
            preview(&worst_reference.text),
            worst_reference.ids.len()
        );
        if int8_layers && *worst < min_cosine {
            passed = false;
        }
    }
    Ok(passed)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(2);
        }
    }
}
