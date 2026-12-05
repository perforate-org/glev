//! Prints, for each line of stdin (a JSON string), the table rows its tokens read, as a JSON
//! array: the input of `experiments/static_embed/tune_table.py`. `[UNK]` and pruned pieces are
//! skipped, as in `StaticEmbedding::vector`.
//!
//! ```text
//! cargo run --release -p glev-embed --example table_rows < texts.jsonl
//! ```

use std::io::{BufRead, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let embedding = glev_embed::frozen_embedding()?;
    let tokenizer = embedding.tokenizer();
    let unk = tokenizer.unk_id();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in std::io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&line?)?;
        let rows = tokenizer
            .encode(&text)
            .into_iter()
            .filter(|piece| piece.id != unk)
            .filter_map(|piece| piece.row)
            .collect::<Vec<_>>();
        writeln!(out, "{}", serde_json::to_string(&rows)?)?;
    }
    Ok(())
}
