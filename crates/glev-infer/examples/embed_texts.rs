//! Embed a file of texts with the Rust embedding path and write the vectors as a `.npy` matrix.
//!
//! ```text
//! cargo run --release -p glev-infer --features tokenizer --example embed_texts -- \
//!     TOKENIZER.json PACK TEXTS.jsonl OUT.npy
//! ```
//!
//! `TEXTS.jsonl` holds one JSON string per line; row `i` of `OUT.npy` (float32, `[n, dims]`,
//! L2-normalized) is the embedding of line `i`. Texts are spread over all cores
//! (`EMBED_THREADS` overrides the count). Used by `tools/embedding_retrieval_eval.py`.

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use glev_infer::embedding::EmbeddingModel;
use glev_infer::pack::Pack;
use glev_infer::text::TextEmbedder;

fn write_npy(path: &str, rows: usize, dims: usize, values: &[f32]) -> Result<(), String> {
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {dims}), }}");
    // Magic (6) + version (2) + header length (2) + header + '\n' must be a multiple of 64.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut file = std::io::BufWriter::new(
        std::fs::File::create(path).map_err(|error| format!("{path}: {error}"))?,
    );
    let mut prefix = b"\x93NUMPY\x01\x00".to_vec();
    prefix.extend_from_slice(&(header.len() as u16).to_le_bytes());
    prefix.extend_from_slice(header.as_bytes());
    file.write_all(&prefix).map_err(|error| error.to_string())?;
    for value in values {
        file.write_all(&value.to_le_bytes())
            .map_err(|error| error.to_string())?;
    }
    file.flush().map_err(|error| error.to_string())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [tokenizer_path, pack_path, texts_path, out_path] = &args[..] else {
        return Err("usage: embed_texts TOKENIZER.json PACK TEXTS.jsonl OUT.npy".into());
    };
    let tokenizer_json =
        std::fs::read(tokenizer_path).map_err(|error| format!("{tokenizer_path}: {error}"))?;
    let pack = Pack::parse(&std::fs::read(pack_path).map_err(|error| error.to_string())?)?;
    let embedder = TextEmbedder::new(&tokenizer_json, EmbeddingModel::from_pack(pack)?)?;
    let texts: Vec<String> = std::fs::read_to_string(texts_path)
        .map_err(|error| format!("{texts_path}: {error}"))?
        .lines()
        .map(|line| serde_json::from_str(line).map_err(|error| error.to_string()))
        .collect::<Result<_, _>>()?;
    let dims = embedder.model().dims();
    let threads = std::env::var("EMBED_THREADS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let next = AtomicUsize::new(0);
    let tokens = AtomicUsize::new(0);
    let start = Instant::now();
    let mut results: Vec<(usize, Vec<f32>)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| -> Result<Vec<(usize, Vec<f32>)>, String> {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(text) = texts.get(index) else {
                            return Ok(done);
                        };
                        let ids = embedder.tokenize(text)?;
                        tokens.fetch_add(ids.len(), Ordering::Relaxed);
                        done.push((index, embedder.model().embed_ids(&ids)?));
                        if index.is_multiple_of(5000) && index > 0 {
                            eprintln!(
                                "{index}/{} {:.0}s",
                                texts.len(),
                                start.elapsed().as_secs_f64()
                            );
                        }
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().map_err(|_| "worker panicked".to_string())?)
            .collect::<Result<Vec<_>, String>>()
            .map(|parts| parts.into_iter().flatten().collect())
    })?;
    results.sort_by_key(|(index, _)| *index);
    let values: Vec<f32> = results.into_iter().flat_map(|(_, vector)| vector).collect();
    write_npy(out_path, texts.len(), dims, &values)?;
    let seconds = start.elapsed().as_secs_f64();
    eprintln!(
        "{} texts, {} tokens in {seconds:.1}s ({:.0} texts/s, {threads} threads) -> {out_path}",
        texts.len(),
        tokens.load(Ordering::Relaxed),
        texts.len() as f64 / seconds
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
