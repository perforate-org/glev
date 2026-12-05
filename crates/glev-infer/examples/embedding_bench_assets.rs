//! Write the stable-memory image the embedding canbench reads (see `src/bench_embedding.rs`):
//! the layout of `glev_infer::assets`.
//!
//! ```text
//! cargo run -p glev-infer --example embedding_bench_assets -- TOKENIZER.json PACK OUT.bin
//! ```

use glev_infer::assets::Layout;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [tokenizer, pack, out] = &args[..] else {
        eprintln!("usage: embedding_bench_assets TOKENIZER.json PACK OUT.bin");
        std::process::exit(2);
    };
    let read = |path: &String| {
        std::fs::read(path).unwrap_or_else(|error| {
            eprintln!("{path}: {error}");
            std::process::exit(1);
        })
    };
    let (tokenizer, pack) = (read(tokenizer), read(pack));
    let Some(layout) = Layout::new(tokenizer.len() as u64, pack.len() as u64) else {
        eprintln!("image too large");
        std::process::exit(1);
    };
    let mut image = layout.header().to_vec();
    image.extend_from_slice(&tokenizer);
    image.extend_from_slice(&pack);
    if let Err(error) = std::fs::write(out, &image) {
        eprintln!("{out}: {error}");
        std::process::exit(1);
    }
    println!("{} bytes -> {out}", image.len());
}
